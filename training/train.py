
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import GridDataset, build_model, grid_logits, predict_loader, topk_predictions, CELL

p = argparse.ArgumentParser()
p.add_argument("--csv", default="splits.csv")
p.add_argument("--classes", default="classes.json")
p.add_argument("--out", default="models/grid_model.pt")
p.add_argument("--epochs", type=int, default=8)
p.add_argument("--bs", type=int, default=16, help="grile per batch (x9 patrate)")
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--workers", type=int, default=2)
p.add_argument("--topk", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--arch", default="resnet18", choices=["resnet18", "convnext_tiny", "efficientnet_b0"])
p.add_argument("--real_aug", action="store_true", help="augmentari care imita pozele reale de pe site")
args = p.parse_args()

torch.manual_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

df = pd.read_csv(args.csv)
classes = json.load(open(args.classes, encoding="utf-8"))
tr = GridDataset(df[df.split == "train"], classes, train=True, real_aug=args.real_aug)
va = GridDataset(df[df.split == "val"], classes, train=False)
tr_dl = DataLoader(tr, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True)
va_dl = DataLoader(va, batch_size=args.bs, shuffle=False, num_workers=args.workers)

model = build_model(len(classes), arch=args.arch).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tr_dl))
scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
loss_fn = nn.BCEWithLogitsLoss()

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
best = -1.0
history = []  # o linie pe epoca; din ea se fac curbele de invatare
for ep in range(1, args.epochs + 1):
    model.train()
    t0, run = time.time(), 0.0
    for x, y, cls, _ in tr_dl:
        x, y, cls = x.to(device), y.to(device), cls.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = grid_logits(model, x, cls)
        loss = loss_fn(logits.float(), y)  # loss doar pe iesirea obiectului cerut
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        run += loss.item()

    logits, y, _, _ = predict_loader(model, va_dl, device)
    pred = topk_predictions(logits, args.topk)
    val_loss = loss_fn(logits, y).item()
    sq_acc = (pred == y).float().mean().item()
    grid_acc = (pred == y).all(dim=1).float().mean().item()
    history.append({"epoch": ep, "train_loss": run / len(tr_dl), "val_loss": val_loss,
                    "val_square_acc": sq_acc, "val_grid_acc": grid_acc, "seconds": time.time() - t0})
    print(f"epoca {ep}/{args.epochs}  loss {run / len(tr_dl):.4f}  val_loss {val_loss:.4f}  "
          f"val patrat {sq_acc:.3f}  val grila-exacta {grid_acc:.3f}  ({time.time() - t0:.0f}s)")

    if grid_acc > best:
        best = grid_acc
        torch.save({"state_dict": model.state_dict(), "classes": classes,
                    "cell": CELL, "topk": args.topk, "arch": args.arch}, args.out)
        print(f"  -> salvat {args.out}")

print(f"Gata. Cel mai bun val grila-exacta: {best:.3f}")

# --- curbele de invatare: CSV + grafic, langa checkpoint ---
out = Path(args.out)
pd.DataFrame(history).to_csv(out.with_suffix(".history.csv"), index=False)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], marker="o", label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], marker="o", label="validare")
    ax[0].set(title="Loss (BCE)", xlabel="epoca"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, [h["val_square_acc"] for h in history], marker="o", label="pe patrat")
    ax[1].plot(ep, [h["val_grid_acc"] for h in history], marker="o", label="grila exacta")
    ax[1].set(title="Acuratete pe validare", xlabel="epoca", ylim=(0, 1.02)); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.suptitle(f"{args.arch}  lr={args.lr}  real_aug={args.real_aug}")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".curves.png"), dpi=150)
    print("curbe salvate:", out.with_suffix(".curves.png"))
except ImportError:
    print("matplotlib lipseste: curbele sunt doar in", out.with_suffix(".history.csv"))
