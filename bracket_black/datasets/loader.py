import os
from torch.utils.data import Dataset
from PIL import Image

class AnomalyDetectionDataset(Dataset):
    def __init__(self, root_dir, transform=None, mode='train'):
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.mode = mode

        if mode == 'train':
            good_dir = os.path.join(root_dir, 'good')
            for f in os.listdir(good_dir):
                path = os.path.join(good_dir, f)
                if os.path.isfile(path):
                    self.image_paths.append(path)
                    self.labels.append(0)
        else:
            for defect_type in os.listdir(root_dir):
                defect_path = os.path.join(root_dir, defect_type)
                if not os.path.isdir(defect_path):
                    continue
                for f in os.listdir(defect_path):
                    path = os.path.join(defect_path, f)
                    if os.path.isfile(path):
                        self.image_paths.append(path)
                        self.labels.append(0 if defect_type == 'good' else 1)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label