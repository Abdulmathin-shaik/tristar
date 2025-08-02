
import os
import argparse
from datetime import datetime
import torch
import wandb
from datasets.loader import AnomalyDetectionDataset
from torchvision import transforms
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
# from models.models import Autoencoder, Autoencoder_v2, ResNetAutoencoder
from train import train, evaluate, save_results
import models.models as models_module
from sklearn.metrics import roc_auc_score, roc_curve,classification_report
from postprocess import evaluate_postprocessed


# from models.patchcore import PatchCoreLike


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='baseline_autoencoder')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--wandb', action='store_true', help='Use Weights & Biases logging')
    parser.add_argument('--save_dir', type=str, default='experiments')
    parser.add_argument('--patchcore_good_dir', type=str, default='datasets/train/good')
    parser.add_argument('--patchcore_test_dir', type=str, default='datasets/test')
    parser.add_argument('--threshold', type=float, default=0.9)
    
    return parser.parse_args()

def setup_experiment(args):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = f"{args.model_name}_{timestamp}"
    exp_path = os.path.join(args.save_dir, exp_name)
    os.makedirs(exp_path, exist_ok=True)

    if args.wandb:
        wandb.init(project='anomaly_detection', name=exp_name, config=vars(args))

    return exp_path

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) 
    ])

    train_dataset = AnomalyDetectionDataset('train', transform=transform, mode='train')
    test_dataset = AnomalyDetectionDataset('test', transform=transform, mode='test')

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    try:
        model_class = getattr(models_module, args.model_name)
        model = model_class().to(device)
    except AttributeError:
        raise ValueError(f"Model '{args.model_name}' not found in models.models module")
    # model = Autoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    train_losses = train(model, train_loader, optimizer, loss_fn, args.epochs, device, exp_path, use_wandb=args.wandb)
    test_loss, auroc, report = evaluate(model, test_loader, loss_fn, device,exp_path)
    save_results(exp_path, train_losses, test_loss, auroc, report,args)
    print("Generating reconstruction error maps...")
    print('Post-processing evaluation...')
    auroc, threshold, predictions = evaluate_postprocessed(model, test_loader, device, exp_path)
    print(f"Post-processing AUROC: {auroc:.4f} | Threshold: {threshold:.4f}")
   


if __name__ == "__main__":
    args = get_args()
    exp_path = setup_experiment(args)
    main()
    print(f"Experiment saved at: {exp_path}")