import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import time
import random
import numpy as np
import os
import csv
from datetime import datetime
import utils_cifar100 as utils

# Hardware settings
torch.set_num_threads(4)
DEVICE = torch.device('cpu')

def get_stratified_cifar100_batches(images_per_class=40, batch_size=64):
    """
    Loads CIFAR100 and ensures exactly 'images_per_class' are picked for each of the 100 classes.
    Total images = 100 * images_per_class.
    """

    mean = (0.5071, 0.4866, 0.4409)
    std = (0.2673, 0.2564, 0.2762)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    dataset = torchvision.datasets.CIFAR100(root='~/todor/rbp/datasets/cifar100/', train=False, download=True)
    
    # Organize indices by class
    indices_by_class = {i: [] for i in range(100)}
    for idx in range(len(dataset)):
        _, label = dataset[idx]
        if len(indices_by_class[label]) < images_per_class:
            indices_by_class[label].append(idx)
            
    # Flatten the selected indices
    selected_indices = []
    for label in range(100):
        selected_indices.extend(indices_by_class[label])
    
    # shuffle the selected indices so batches contain mixed classes
    random.shuffle(selected_indices)

    batches = []
    curr_imgs, curr_lbls = [], []

    print(f"Pre-processing {len(selected_indices)} images (2 per class)...")
    for count, idx in enumerate(selected_indices):
        img, lbl = dataset[idx]
        curr_imgs.append(transform(img))
        curr_lbls.append(lbl)

        if len(curr_imgs) == batch_size or count == len(selected_indices) - 1:
            batches.append((torch.stack(curr_imgs).to(DEVICE), 
                            torch.tensor(curr_lbls).to(DEVICE)))
            curr_imgs, curr_lbls = [], []
            
    return batches


if __name__ == "__main__":
    utils.set_seed(86) # Ensure the selection of images is always the same
    
    # Configuration
    MODELS_DIR = '~/todor/rbp/models/cifar100/run/'
    MODELS_DIR = os.path.expanduser(MODELS_DIR)
    OUTPUT_CLASSES = 100
    IMAGES_PER_CLASS = 2 
    BATCH_SIZE = 32
    timestamp = datetime.now().strftime("%Y%m%d-T%H%M%S")
    
    # get Data once (Stratified: IMAGES_PER_CLASS images per class)
    data_batches = get_stratified_cifar100_batches(images_per_class=IMAGES_PER_CLASS, batch_size=BATCH_SIZE)

    print("Performing warm-up run to mitigate initial overhead...")
    utils.warmup(warmup_model_path = "~/todor/rbp/models/cifar100/warmup_models/mobilenet_v3_small_distilled_from_resnet101_T3_A0.75_S55_cifar100.pt", pre_processed_batches = data_batches, repetitions=4, device=DEVICE)
    print("Warm-up completed. Starting benchmarks...\n")

    # get list of all model files in the directory and sort them alphabetically
    model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith('.pt')]
    model_files.sort()
    
    print(f"Found {len(model_files)} models in {MODELS_DIR}.")

    # iterate through each model and benchmark it
    for model_file in model_files:
        print(f"\nProcessing: {model_file}")
        
        results_csv = f'./results/benchmark_cifar100_{timestamp}.csv'
        
        try:
            model = utils.get_model_arch(model_name = model_file, output_classes=OUTPUT_CLASSES)
            model = utils.load_model_weights(model, os.path.join(MODELS_DIR, model_file), DEVICE)
            model = model.to(DEVICE)
            model.eval()
            
            # Run benchmark on the test subset
            utils.run_benchmark(model, model_file, pre_processed_batches = data_batches, results_file = results_csv)
            
            # Run to measure inference time without accuracy calculation overhead
            utils.run_inference_only(model, model_file, pre_processed_batches = data_batches, results_file = results_csv, repetitions = 3)
            print(f"Successfully benchmarked {model_file}")
            
            
        except Exception as e:
            print(f"Error processing {model_file}: {e}")

    print("All model benchmarks completed.")