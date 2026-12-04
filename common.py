
import re

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms as T

GRID = 3
CELL = 224
N_SQ = GRID * GRID
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def parse_instruction(text):
    obj = re.search(r"click the (.+?) in the 3x3 grid", text, re.S | re.I)
    pos = re.search(r"\[([\d,\s]*)\]", text)
    if not obj or not pos:
        return None
    positions = [int(x) for x in pos.group(1).split(",") if x.strip()]
    return obj.group(1).strip().lower(), positions


def split_grid(img):
    img = img.convert("RGB")
    if img.size != (GRID * CELL, GRID * CELL):
        img = img.resize((GRID * CELL, GRID * CELL), Image.BILINEAR)
    return [img.crop((c * CELL, r * CELL, (c + 1) * CELL, (r + 1) * CELL))
            for r in range(GRID) for c in range(GRID)]


def noise_score(arr):
    a = arr.astype(np.float32)
    return float(np.abs(np.diff(a, axis=1)).mean())


class GridDataset(Dataset):

    def __init__(self, df, classes, train=False, denoise_fn=None):
        self.rows = df.reset_index(drop=True)
        self.cls_to_idx = {c: i for i, c in enumerate(classes)}
        self.train = train
        self.denoise_fn = denoise_fn
        self.jitter = T.ColorJitter(0.2, 0.2, 0.2, 0.02)
        self.norm = T.Normalize(MEAN, STD)

    def __len__(self):
        return len(self.rows)

    def _prep(self, arr):
        img = Image.fromarray(arr)
        if self.train:
            img = self.jitter(img)
            if np.random.rand() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
        x = T.functional.to_tensor(img)
        if self.train and np.random.rand() < 0.3:  # zgomot sintetic, ca modelul sa tolereze si zgomotul
            x = (x + torch.randn_like(x) * np.random.uniform(0.02, 0.15)).clamp(0, 1)
        return self.norm(x)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        raw = [np.asarray(s) for s in split_grid(Image.open(row["path"]))]
        noise = torch.tensor([noise_score(a) for a in raw])
        arrs = [self.denoise_fn(a) for a in raw] if self.denoise_fn else raw
        x = torch.stack([self._prep(np.ascontiguousarray(a)) for a in arrs])  # 9x3x224x224
        y = torch.zeros(N_SQ)
        for p in str(row["positives"]).split():
            y[int(p)] = 1.0
        return x, y, self.cls_to_idx[row["obiect"]], noise


def build_model(n_classes, pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    m = models.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def grid_logits(model, x, cls):
    b = x.shape[0]
    out = model(x.flatten(0, 1)).view(b, N_SQ, -1)
    idx = cls.view(b, 1, 1).expand(b, N_SQ, 1)
    return out.gather(2, idx).squeeze(2)


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    L, Y, C, N = [], [], [], []
    for x, y, cls, noise in loader:
        x, cls = x.to(device), cls.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = grid_logits(model, x, cls)
        L.append(logits.float().cpu()); Y.append(y); C.append(cls.cpu()); N.append(noise)
    return torch.cat(L), torch.cat(Y), torch.cat(C), torch.cat(N)


def topk_predictions(logits, k=3):
    pred = torch.zeros_like(logits)
    pred.scatter_(1, logits.topk(k, dim=1).indices, 1.0)
    return pred
