
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import GridDataset, build_model, predict_loader, topk_predictions

p = argparse.ArgumentParser()
p.add_argument("--csv", default="splits.csv")
p.add_argument("--ckpt", default="models/grid_model.pt")
p.add_argument("--split", default="test")
p.add_argument("--bs", type=int, default=16)
p.add_argument("--workers", type=int, default=2)
p.add_argument("--topk", type=int, default=None, help="implicit: cel din checkpoint (3)")
args = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
classes = ck["classes"]
k = args.topk or ck.get("topk", 3)
model = build_model(len(classes), pretrained=False, arch=ck.get("arch", "resnet18"))
model.load_state_dict(ck["state_dict"])
model.to(device)

df = pd.read_csv(args.csv)
df = df[df.split == args.split].reset_index(drop=True)
print(f"{len(df)} grile in '{args.split}', top-{k}")

try:
    from denoise import denoise
except Exception as e:  # lipseste sau da eroare
    denoise = None
    print(f"(denoise indisponibil: {e}) -> rulez doar fara denoise")


def run(name, denoise_fn, noise_thr=None):
    ds = GridDataset(df, classes, train=False, denoise_fn=denoise_fn)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=args.workers)
    logits, y, cls, noise = predict_loader(model, dl, device)
    pred = topk_predictions(logits, k)
    ok = pred == y
    grid_ok = ok.all(dim=1)
    if noise_thr is None:
        noise_thr = float(np.percentile(noise.numpy(), 75))
    noisy = noise > noise_thr

    print(f"\n=== {name} ===")
    print(f"acuratete patrat:     {ok.float().mean():.3f}")
    print(f"grila rezolvata exact: {grid_ok.float().mean():.3f}   <- metrica principala")
    print(f"patrate zgomotoase (top 25%): {ok[noisy].float().mean():.3f}   "
          f"restul: {ok[~noisy].float().mean():.3f}")
    print("per obiect (grila exacta):")
    for i, c in enumerate(classes):
        m = cls == i
        if m.any():
            print(f"  {c:16s} {grid_ok[m].float().mean():.3f}  (n={int(m.sum())})")
    return grid_ok.float().mean().item(), noise_thr


base, thr = run("FARA denoise", None)
if denoise is not None:
    den, _ = run("CU denoise", denoise, thr)
    print(f"\nDiferenta grila-exacta cu denoise: {den - base:+.3f}")
