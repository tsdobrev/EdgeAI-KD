import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.nn import Linear
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import time
import random
import numpy as np
import os
import csv
from datetime import datetime

def set_seed(seed):
    """Ensure reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Seed set to: {seed}")


def get_model_arch(model_name, output_classes):
    """Returns the model architecture based on the provided model_name."""
    model = None

    # ------ Teacher models ------ 
    if model_name.startswith('resnet101'):
        model = torchvision.models.resnet101() 
        model.fc = Linear(model.fc.in_features, output_classes)   

    elif model_name.startswith("vitb16"):
        model = torchvision.models.vit_b_16()
        in_features = model.heads.head.in_features
        model.heads.head = Linear(in_features=in_features, out_features=output_classes)

    # ------ Student models ------ 
    elif model_name.startswith('mobilenet_v3_small'):
        model = torchvision.models.mobilenet_v3_small(weights = None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = Linear(in_features, output_classes)

    elif model_name.startswith('mobilenet_v3_large'):
        model = torchvision.models.mobilenet_v3_large(weights = None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = Linear(in_features, output_classes)

    elif model_name.startswith('efficientnet_b0'):
        model = torchvision.models.efficientnet_b0(weights = None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = Linear(in_features, output_classes)

    elif model_name.startswith('efficientnet_b3'):
        model = torchvision.models.efficientnet_b3(weights = None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = Linear(in_features, output_classes)   

    elif model_name.startswith('resnet18'):
        model = torchvision.models.resnet18()
        model.fc = Linear(model.fc.in_features, output_classes)
    
    if model is None:
        raise ValueError(f"Unsupported model architecture: {model_name}")

    return model


def load_model_weights(model, model_path, device):
    """Loads model weights."""
    try:
        state_dict = torch.load(model_path, map_location=torch.device(device))
        if isinstance(state_dict, dict):
            if 'state_dict' in state_dict:
                model.load_state_dict(state_dict['state_dict'])
            elif 'model' in state_dict:
                model.load_state_dict(state_dict['model'])
            else:
                model.load_state_dict(state_dict)
        else:
            model = state_dict
        print("Model weights loaded successfully.")
    except Exception as e:
        raise RuntimeError(f"Error loading model: {e}")
    
    return model
    

def run_inference_only(loaded_model, model_name, pre_processed_batches, results_file, repetitions=3):
    """Classifies images and logs inference time to CSV without calculating accuracy."""
    
    # Open the file before evaluation starts
    file_exists = os.path.isfile(results_file)
    with open(results_file, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                'model',
                'total_images',
                'correct', 
                'accuracy',
                'precision',
                'recall',
                'f1_score',
                'top3',
                'total_time', 
                'ms_per_image', 
                'repetition_num', 
                'eval_start', 
                'eval_end'])

        for r in range(repetitions):
            total = 200

            print(f"Starting inference round {r+1}...")
            start_perf = time.perf_counter()
            
            eval_start = datetime.now().strftime("%Y%m%dT%H%M%SZ")
            with torch.inference_mode():
                for images, labels in pre_processed_batches:
                    outputs = loaded_model(images)
            eval_end = datetime.now().strftime("%Y%m%dT%H%M%SZ")
            end_perf = time.perf_counter()

            # 3. Print timestamp when evaluation stops
            total_time = end_perf - start_perf
            print(f"[{eval_end}] Finished inference round {r+1} in {total_time:.4f} seconds.")

            # Calculations
            ms_per_image = (total_time / total) * 1000

            writer.writerow([
                model_name,
                total, 
                0,   # number of correctly classified images is not calculated in this mode 
                0.0, # accuracy is not calculated in this mode
                0.0, # precision is not calculated in this mode
                0.0, # recall is not calculated in this mode
                0.0, # f1_score is not calculated in this mode
                0.0, # top3 is not calculated in this mode
                f"{total_time:.4f}", 
                f"{ms_per_image:.2f}", 
                r+1, 
                eval_start, 
                eval_end
            ])
            f.flush() # Ensure data is written to disk
            
            print(f"Result: {ms_per_image:.2f}ms per image.")


def run_benchmark(loaded_model, model_name, pre_processed_batches, results_file):
    """Runs the benchmark and logs results to CSV."""
    
    # Open the file before evaluation starts
    file_exists = os.path.isfile(results_file)
    with open(results_file, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                'model',
                'total_images',
                'correct', 
                'accuracy',
                'precision',
                'recall',
                'f1_score',
                'top3',
                'total_time', 
                'ms_per_image', 
                'repetition_num', 
                'eval_start', 
                'eval_end'])

        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        all_top3_correct = 0

        print(f"Starting benchmarking accuracy...")
        start_perf = time.perf_counter()
        
        eval_start = datetime.now().strftime("%Y%m%dT%H%M%SZ")
        with torch.inference_mode():
            for images, labels in pre_processed_batches:
                outputs = loaded_model(images)
                
                # Top-1 prediction
                _, predicted = torch.max(outputs.data, 1)
                
                # dim=1 -> over classes; topk returns (values, indices)
                _, top3_indices = torch.topk(outputs, k=3, dim=1)
                # Check if the true label is among the top-3 predictions
                top3_correct = top3_indices.eq(labels.view(-1, 1)).any(dim=1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                all_top3_correct += top3_correct.sum().item()
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        eval_end = datetime.now().strftime("%Y%m%dT%H%M%SZ")
        end_perf = time.perf_counter()

        # 3. Print timestamp when evaluation stops
        print(f"[{eval_end}] Finished benchmarking in {end_perf - start_perf:.4f} seconds.")

        # Calculations
        total_time = end_perf - start_perf
        accuracy = (correct / total) * 100
        ms_per_image = (total_time / total) * 1000

        # Metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )

        top3_acc = all_top3_correct / total if total > 0 else 0.0

        writer.writerow([
            model_name,
            total, 
            correct, 
            f"{accuracy:.2f}", 
            f"{precision:.2f}", 
            f"{recall:.2f}", 
            f"{f1:.2f}", 
            f"{top3_acc:.2f}", 
            f"{total_time:.4f}", 
            f"{ms_per_image:.2f}", 
            0, 
            eval_start, 
            eval_end
        ])
        f.flush() # Ensure data is written to disk
        
        print(f"Result: {accuracy:.2f}% accuracy, {ms_per_image:.2f}ms per image.")


def warmup(warmup_model_path, pre_processed_batches, repetitions, device):
    """Performs a warm-up run to mitigate initial overhead."""
    warmup_model = get_model_arch(model_name = os.path.basename(warmup_model_path), output_classes=10)
    warmup_model = load_model_weights(warmup_model, os.path.expanduser(warmup_model_path), device)
    warmup_model = warmup_model.to(device)
    warmup_model.eval()

    for r in range(repetitions):
            correct = 0
            total = 0

            print(f"Starting warmup run {r+1}...")
            
            start_perf = time.perf_counter()
            with torch.inference_mode():
                for images, labels in pre_processed_batches:
                    outputs = warmup_model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            end_perf = time.perf_counter()

            print(f"[Finished warmup run {r+1} in {end_perf - start_perf:.4f} seconds.]")