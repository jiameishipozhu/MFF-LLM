import os
from PIL import Image
import torch
from torch.utils.data import Dataset


class COPEDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        """
        Args:
            image_paths (list): 图片的绝对路径列表
            labels (list): 对应的标签列表 (0: nonpain, 1: pain)
            transform: 图像增强/预处理
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.label_names = ['nonpain', 'pain']

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # 确保图片转为 RGB 格式
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)