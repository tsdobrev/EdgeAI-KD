import os
import re
import pandas as pd

def process_edge_csv(input_path, idle_edge_energy_per_second, save_path):
    """
      Process an edge metrics CSV by:
      1. Computing model inference energy: energy_consumed is the total energy for the entire run including background processes that keep the device running. To get just the energy used for inference, we subtract the idle energy:
         model_inference_energy = energy_consumed - total_time * idle_edge_energy_per_second
      2. Computing energy per image:
         energy_per_image = model_inference_energy / total_images
      3. Parsing model names to extract:
         - student architecture
         - teacher architecture
         - temperature (T)
         - alpha (A)
         - seed (S)
      4. Reordering columns and saving to a new CSV.
    """
    df = pd.read_csv(input_path)

    # --------- step 1: adjust energy ---------
    df['model_inference_energy'] = df['energy_consumed'] - df['total_time'] * idle_edge_energy_per_second

    # --------- NEW: energy per image ---------
    df['energy_per_image'] = df['model_inference_energy'] / df['total_images']

    # --------- extraction helpers ---------
    def extract_student(model):
        students = [
            'efficientnet_b0', 'efficientnet_b3',
            'mobilenet_v3_large', 'mobilenet_v3_small',
            'resnet18'
        ]
        for s in students:
            if model.startswith(s):
                return s
        return None

    def extract_teacher(model):
        match = re.search(r'distilled_from_([a-zA-Z0-9\-]+)', model)
        return match.group(1) if match else None

    def extract_temp(model):
        match = re.search(r'_T(\d)_', model)
        return int(match.group(1)) if match else None

    def extract_alpha(model):
        match = re.search(r'_A0\.(\d+)_', model)
        if match:
            return float(f"0.{match.group(1)}")
        return None

    def extract_seed(model):
        match = re.search(r'_S(\d{2})_', model)
        return int(match.group(1)) if match else None

    # --------- apply extraction ---------
    df['student'] = df['model'].apply(extract_student)
    df['teacher'] = df['model'].apply(extract_teacher)
    df['temp'] = df['model'].apply(extract_temp)
    df['alpha'] = df['model'].apply(extract_alpha)
    df['seed'] = df['model'].apply(extract_seed)

    # --------- enforce column order ---------
    column_order = [
        'model',
        'student',
        'teacher',
        'temp',
        'alpha',
        'seed',
        'repetition_num',
        'total_images',
        'correct',
        'accuracy',
        'precision',
        'recall',
        'f1_score',
        'top3',
        'total_time',
        'ms_per_image',
        'model_inference_energy',
        'energy_per_image',
    ]

    # keep only columns that actually exist, in the desired order
    existing_cols = [c for c in column_order if c in df.columns]
    df = df[existing_cols]

    # --------- ensure directory exists and save ---------
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    df.to_csv(save_path, index=False)


if __name__ == "__main__":
    # 2.0536 J per second (measured on edge device when idle)
    idle_edge_energy_per_second = 2.0536
    dataset="cifar10"
    process_edge_csv(f"../experiments/{dataset}/results/edge_metrics_{dataset}.csv", idle_edge_energy_per_second, f"./data/edge_{dataset}_distilled.csv")
