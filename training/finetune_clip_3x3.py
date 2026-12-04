"""Fine-tuning CLIP pe grilele 3x3. Ramane cu vocabular deschis: textul ramane inghetat, se adapteaza doar
ultimele straturi vizuale + 2 scalari (a, b) care calibreaza scorul. Poti exclude obiecte din antrenare
(--holdout) ca sa masori daca modelul generalizeaza la obiecte pe care nu le-a vazut.

Rulare (Kaggle, dupa prepare_data.py):
  python finetune_clip_3x3.py --csv splits.csv --epochs 5 --holdout "bus,chimney"
Rezultat: clip_ft_3x3.pt  (folosit cu solve_grid(..., weights="clip_ft_3x3.pt"))
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import solver_clip as sc
from common import split_grid

p = argparse.ArgumentParser()
p.add_argument("--csv", default="splits.csv")
p.add_argument("--out", default="clip_ft_3x3.pt")
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--bs", type=int, default=16, help="grile per batch (x9 patrate)")
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--unfreeze", type=int, default=2, help="cate straturi vizuale de la capat se antreneaza")
p.add_argument("--holdout", default="", help="obiecte excluse din antrenare, separate prin virgula")
p.add_argument("--workers", type=int, default=2)
args = p.parse_args()

c = sc.load(None)
model, dev = c.model, c.dev

df = pd.read_csv(args.csv)
holdout = [h.strip().lower() for h in args.holdout.split(",") if h.strip()]
seen = ~df.obiect.isin(holdout)
tr_df, va_df, te_df = (df[seen & (df.split == s)] for s in ("train", "val", "test"))
unseen_df = df[~seen]
print(f"train {len(tr_df)}  val {len(va_df)}  test {len(te_df)}  obiecte nevazute: {len(unseen_df)} {holdout}")


class G(Dataset):
    def __init__(self, d, train):
        self.d, self.train = d.reset_index(drop=True), train

    def __len__(self):
        return len(self.d)

    def __getitem__(self, i):
        r = self.d.iloc[i]
        tiles = split_grid(Image.open(r["path"]))
        if self.train and np.random.rand() < 0.5:
            tiles = [t.transpose(Image.FLIP_LEFT_RIGHT) for t in tiles]
        x = sc.prep(tiles)
        if self.train and np.random.rand() < 0.3:  # zgomot sintetic
            x = x + torch.randn_like(x) * np.random.uniform(0.05, 0.4)
        y = torch.zeros(9)
        for q in str(r["positives"]).split():
            y[int(q)] = 1.0
        return x, y, r["obiect"]


def loader(d, train):
    return DataLoader(G(d, train), batch_size=args.bs, shuffle=train, num_workers=args.workers)


# --- ce se antreneaza ---
for q in model.parameters():
    q.requires_grad = False
trainable = list(model.vision_model.encoder.layers[-args.unfreeze:].parameters()) \
    + list(model.vision_model.post_layernorm.parameters()) + list(model.visual_projection.parameters())
for q in trainable:
    q.requires_grad = True
log_a = nn.Parameter(torch.tensor(float(np.log(c.a))), requires_grad=True)
bias = nn.Parameter(torch.tensor(0.0), requires_grad=True)

text_cache = {}


def txt(objs):
    for o in set(objs):
        if o not in text_cache:
            text_cache[o] = sc.text_emb(c, o)
    return torch.stack([text_cache[o] for o in objs])


def logits_for(x, objs):
    b = x.shape[0]
    emb = sc.img_emb(c, x.flatten(0, 1).to(dev)).view(b, 9, -1)
    sim = (emb * txt(objs)[:, None, :]).sum(-1)
    return log_a.exp() * sim + bias, sim


@torch.no_grad()
def evaluate(d):
    if len(d) == 0:
        return float("nan"), float("nan")
    top3 = thr0 = tot = 0
    for x, y, objs in loader(d, False):
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            lg, _ = logits_for(x, objs)
        lg, y = lg.float().cpu(), y
        pred3 = torch.zeros_like(lg).scatter_(1, lg.topk(3, dim=1).indices, 1.0)
        top3 += (pred3 == y).all(1).sum().item()
        thr0 += ((lg > 0).float() == y).all(1).sum().item()
        tot += len(y)
    return top3 / tot, thr0 / tot


# bias initial: centreaza scorurile, ca sa nu pornim de la un prag aiurea (din date, nu scris de mana)
with torch.no_grad():
    x0, _, o0 = next(iter(loader(tr_df, False)))
    _, sim0 = logits_for(x0, o0)
    bias.copy_(-(log_a.exp() * sim0.mean()))

print("inainte de antrenare (zero-shot calibrat): val top3 %.3f | test top3 %.3f | nevazute top3 %.3f" %
      (evaluate(va_df)[0], evaluate(te_df)[0], evaluate(unseen_df)[0]))

opt = torch.optim.AdamW([{"params": trainable, "lr": args.lr},
                         {"params": [log_a], "lr": 1e-3}, {"params": [bias], "lr": 2e-2}], weight_decay=1e-4)
scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
tr_dl = loader(tr_df, True)
best = -1.0
for ep in range(1, args.epochs + 1):
    model.train()
    t0, run = time.time(), 0.0
    for x, y, objs in tr_dl:
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            lg, _ = logits_for(x, objs)
        loss = F.binary_cross_entropy_with_logits(lg.float(), y.to(dev))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        run += loss.item()
    model.eval()
    v3, v0 = evaluate(va_df)
    u3, u0 = evaluate(unseen_df)
    print(f"epoca {ep}/{args.epochs} loss {run / len(tr_dl):.4f} | val top3 {v3:.3f} prag0 {v0:.3f} | "
          f"nevazute top3 {u3:.3f} prag0 {u0:.3f} | {time.time() - t0:.0f}s")
    if v3 >= best:
        best = v3
        names = {n for n, q in model.named_parameters() if q.requires_grad}
        torch.save({"vision": {k: v.cpu() for k, v in model.state_dict().items() if k in names},
                    "a": float(log_a.exp()), "b": float(bias)}, args.out)
        print(f"  -> salvat {args.out}")

t3, t0_ = evaluate(te_df)
print(f"TEST (obiecte vazute): top3 {t3:.3f} | prag0 {t0_:.3f}")
