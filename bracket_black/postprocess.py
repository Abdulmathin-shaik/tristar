import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
import os
from skimage.filters import gaussian
from sklearn.metrics import roc_auc_score, precision_recall_curve

def generate_error_maps(model, dataloader, device):
    model.eval()
    error_maps = []
    labels = []

    with torch.no_grad():
        for images, lbls in dataloader:
            images = images.to(device)
            outputs = model(images)
            errors = (outputs - images).pow(2).mean(1).cpu().numpy()  # Shape: (B, H, W)
            error_maps.extend(errors)
            labels.extend(lbls.numpy())

    return np.array(error_maps), np.array(labels)

def apply_gaussian_smoothing(recon_errors, sigma=1.0):
    smoothed = []
    for err_map in recon_errors:
        smoothed.append(gaussian(err_map, sigma=sigma))
    return np.array(smoothed)

def save_error_map_images(error_maps, labels, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    for i, (err, lbl) in enumerate(zip(error_maps, labels)):
        vis = (err * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
        cv2.imwrite(os.path.join(save_dir, f"{i}_label{lbl}.png"), heatmap)

def compute_image_scores(error_maps):
    scores = []
    for err_map in error_maps:
        # Simple average of all pixel errors
        score = np.mean(err_map)
        scores.append(score)
    return np.array(scores)

def find_threshold(scores, labels):
    """Find threshold using precision-recall curve"""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    
    best_idx = np.argmax(f1_scores)
    if best_idx < len(thresholds):
        threshold = thresholds[best_idx]
    else:
        threshold = np.mean(scores)
    
    return threshold

def evaluate_postprocessed(model, test_loader, device, exp_path):
    """Simple post-processing pipeline"""
    print("Generating error maps...")
    error_maps, labels = generate_error_maps(model, test_loader, device)
    
    print("Applying Gaussian smoothing...")
    smooth_maps = apply_gaussian_smoothing(error_maps, sigma=1.0)
    
    print("Computing image-level scores...")
    scores = compute_image_scores(smooth_maps)
    
    print("Finding optimal threshold...")
    threshold = find_threshold(scores, labels)
    
    # Make predictions
    predictions = (scores > threshold).astype(int)
    
    # Calculate metrics
    auroc = roc_auc_score(labels, scores)
    
    # Count errors
    fp_count = np.sum((predictions == 1) & (labels == 0))  # False positives
    fn_count = np.sum((predictions == 0) & (labels == 1))  # False negatives
    
    print(f"Threshold: {threshold:.4f}")
    print(f"AUROC: {auroc:.4f}")
    print(f"False Positives: {fp_count}")
    print(f"False Negatives: {fn_count}")
    
    # Save error map visualizations
    save_error_map_images(smooth_maps, labels, os.path.join(exp_path, "error_maps"))
    
    return auroc, threshold, predictions