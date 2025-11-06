import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import numpy as np

# Sample dataset class
class FaceDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label

# Simple backbone
class SimpleNet(nn.Module):
    def __init__(self, embedding_size=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(64, embedding_size)
    def forward(self, x):
        f = self.backbone(x)
        f = f.view(f.size(0), -1)
        emb = self.fc(f)
        emb = nn.functional.normalize(emb, dim=1)
        return emb

# Example training loop with triplet loss
def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    criterion = nn.TripletMarginLoss(margin=1.0)
    for data in dataloader:
        imgs, labels = data
        imgs = imgs.to(device)
        labels = labels.to(device)
        # For simplicity, we randomly pick triplets (anchor, positive, negative)
        # In practice, use smart mining
        # placeholder: anchor = imgs[0], pos = imgs[1], neg = imgs[2]
        # Suppose batch structured to have triplet in each 3 items
        anchor = imgs[0::3]
        positive = imgs[1::3]
        negative = imgs[2::3]
        emb_a = model(anchor)
        emb_p = model(positive)
        emb_n = model(negative)
        loss = criterion(emb_a, emb_p, emb_n)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Matching function
def match_embedding(query_emb, db_embeddings, threshold=0.5):
    # db_embeddings: dict {id: embedding tensor}
    best_id = None
    best_score = -1
    for cid, emb in db_embeddings.items():
        score = torch.dot(query_emb, emb)  # cosine since normalized
        if score > best_score:
            best_score = score
            best_id = cid
    if best_score > threshold:
        return best_id, best_score
    else:
        return None, best_score

