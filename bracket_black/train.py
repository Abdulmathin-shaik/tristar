import numpy as np
import pandas as pd
import torch 
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import cv2
import os
from PIL import Image
import json
from sklearn.metrics import roc_auc_score, roc_curve
import wandb


def train(model, train_loader, optimizer, loss_fn, epochs, device, exp_path, use_wandb=False):
    model.train()
    train_losses = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        for images, _ in train_loader:
            images = images.to(device)
            output = model(images)
            loss = loss_fn(output, images)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"[Epoch {epoch+1}] Loss: {avg_loss:.4f}")

        if use_wandb:
            wandb.log({"train_loss": avg_loss, "epoch": epoch+1})

    # Save loss plot
    plt.plot(train_losses)
    plt.title("Training Loss")
    plt.savefig(os.path.join(exp_path, "train_loss.png"))
    plt.close()

    return train_losses

def evaluate(model, test_loader, loss_fn, device,exp_path,threshold=None,save_dir=None):
    model.eval()
    test_loss = 0.0
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, images)
            test_loss += loss.item()

            scores = torch.mean((outputs - images) ** 2, dim=[1, 2, 3]).cpu().numpy()
            all_scores.extend(scores)
            all_labels.extend(labels.numpy())

    avg_loss = test_loss / len(test_loader)
    auroc = roc_auc_score(all_labels, all_scores)
    print(f"Test Loss: {avg_loss:.4f} | AUROC: {auroc:.4f}")
    if threshold is None:
        good_scores = np.array(all_scores)[np.array(all_labels) == 0]
        threshold = np.percentile(good_scores, 95)

    preds = (np.array(all_scores) > threshold).astype(int)
    report = classification_report(all_labels, preds, output_dict=False)
    print(f"\nClassification Report:\n{report}")
        
    fpr, tpr, _ = roc_curve(all_labels, all_scores)
    plt.plot(fpr, tpr, label=f'AUROC = {auroc:.4f}')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(exp_path, "roc_curve.png"))
    plt.close()

    return avg_loss, auroc,report

def save_results(exp_path, train_losses, test_loss, auroc, report,args):
    results = {
        "train_loss": train_losses,
        "test_loss": test_loss,
        "auroc": auroc,
        "classification_report": report,
        "args": vars(args)
    }
    with open(os.path.join(exp_path, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    if args.wandb:
        wandb.log({"test_loss": test_loss, "auroc": auroc})
        wandb.finish()



# import numpy as np
# import pandas as pd
# import torch 
# import torch.nn as nn
# import torchvision.transforms as transforms
# from torch.utils.data import DataLoader, Dataset
# import matplotlib.pyplot as plt
# from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# import cv2
# import os
# from PIL import Image
# import json
# from sklearn.metrics import roc_auc_score
# import wandb


# def train(model, train_loader, optimizer, loss_fn, epochs, device, exp_path, use_wandb=False):
#     model.train()
#     train_losses = []

#     for epoch in range(epochs):
#         epoch_loss = 0.0
#         for images, _ in train_loader:
#             images = images.to(device)
#             output = model(images)
#             loss = loss_fn(output, images)
#             loss.backward()
#             optimizer.step()
#             optimizer.zero_grad()
#             epoch_loss += loss.item()

#         avg_loss = epoch_loss / len(train_loader)
#         train_losses.append(avg_loss)
#         print(f"[Epoch {epoch+1}] Loss: {avg_loss:.4f}")

#         if use_wandb:
#             wandb.log({"train_loss": avg_loss, "epoch": epoch+1})

#     # Save loss plot
#     plt.plot(train_losses)
#     plt.title("Training Loss")
#     plt.savefig(os.path.join(exp_path, "train_loss.png"))
#     plt.close()

#     return train_losses

# def evaluate(model, test_loader, loss_fn, device,threshold=None):
#     model.eval()
#     test_loss = 0.0
#     all_scores = []
#     all_labels = []

#     with torch.no_grad():
#         for images, labels in test_loader:
#             images = images.to(device)
#             outputs = model(images)
#             loss = loss_fn(outputs, images)
#             test_loss += loss.item()

#             scores = torch.mean((outputs - images) ** 2, dim=[1, 2, 3]).cpu().numpy()
#             all_scores.extend(scores)
#             all_labels.extend(labels.numpy())

#     avg_loss = test_loss / len(test_loader)
#     auroc = roc_auc_score(all_labels, all_scores)
#     print(f"Test Loss: {avg_loss:.4f} | AUROC: {auroc:.4f}")
#     if threshold is None:
#         good_scores = np.array(all_scores)[np.array(all_labels) == 0]
#         threshold = np.percentile(good_scores, 95)

#     preds = (np.array(all_scores) > threshold).astype(int)
#     report = classification_report(all_labels, preds, output_dict=False)
#     print(f"\nClassification Report:\n{report}")

#     return avg_loss, auroc,report

# def save_results(exp_path, train_losses, test_loss, auroc, report,args):
#     results = {
#         "train_loss": train_losses,
#         "test_loss": test_loss,
#         "auroc": auroc,
#         "classification_report": report,
#         "args": vars(args)
#     }
#     with open(os.path.join(exp_path, "results.json"), "w") as f:
#         json.dump(results, f, indent=2)

#     if args.wandb:
#         wandb.log({"test_loss": test_loss, "auroc": auroc})
#         wandb.finish()


































