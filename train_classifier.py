# Antrenarea modelului pentru grilele 3x3: pentru fiecare patrat spune daca apare obiectul cerut
#
# Folosire:
#     python train_classifier.py data/labels.csv
#     python train_classifier.py data/labels.csv convnext_tiny
#
# Fisierul csv are cate o linie pentru fiecare grila, cu coloanele:
#     path        - drumul catre poza grilei
#     obiect      - obiectul cerut (de exemplu "car")
#     positives   - patratele corecte, de la 0 la 8, despartite prin spatiu (de exemplu "0 4 7")
# In loc de obiect si positives poate avea coloana "instruction", cu textul intreg al cerintei
# ("click the car in the 3x3 grid ... [0, 4, 7]"), din care le scoatem noi

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from common import CELL, GridDataset, build_model, grid_logits, parse_instruction, predict_loader, topk_predictions

EPOCHS = 10
BATCH = 8
LR = 0.0003
TOPK = 3
VAL_PART = 0.15
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def read_labels(csv_path):
    df = pd.read_csv(csv_path)
    if "instruction" in df.columns:
        # Scoatem obiectul si pozitiile din textul cerintei
        obiecte = []
        pozitive = []
        bune = []
        for text in df["instruction"]:
            parsed = parse_instruction(str(text))
            if parsed is None:
                bune.append(False)
                continue
            bune.append(True)
            obiecte.append(parsed[0])
            pozitive.append(" ".join(str(p) for p in parsed[1]))
        df = df[bune].copy()
        df["obiect"] = obiecte
        df["positives"] = pozitive
    return df


def make_model(arch, n_classes):
    if arch == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, n_classes)
        return model
    # resnet18, construit cu functia din common.py
    return build_model(n_classes, pretrained=True)


def evaluate(model, loader, device):
    # Loss-ul la validare si in cate grile am nimerit exact patratele corecte, alegand cele mai bune TOPK
    logits, y, cls, noise = predict_loader(model, loader, device)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
    pred = topk_predictions(logits, TOPK)
    correct = (pred == y).all(dim=1).float().mean()
    return float(loss), float(correct)


def save_curves(history, arch):
    # Curbele de invatare: loss-ul la antrenare si validare si acuratetea, pe epoci
    history = pd.DataFrame(history)
    history.to_csv(os.path.join(MODEL_DIR, "curbe_" + arch + ".csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["epoca"], history["loss_antrenare"], label="antrenare")
    axes[0].plot(history["epoca"], history["loss_validare"], label="validare")
    axes[0].set_xlabel("epoca")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(history["epoca"], history["grile_corecte"])
    axes[1].set_xlabel("epoca")
    axes[1].set_ylabel("grile corecte la validare")
    axes[1].set_title("Acuratete (" + arch + ")")
    fig.tight_layout()
    fig.savefig(os.path.join(MODEL_DIR, "curbe_" + arch + ".png"), dpi=150)
    plt.close(fig)


def main():
    if len(sys.argv) < 2:
        print("Folosire: python train_classifier.py data/labels.csv [resnet18|convnext_tiny]")
        return
    arch = "resnet18"
    if len(sys.argv) > 2:
        arch = sys.argv[2]

    df = read_labels(sys.argv[1])
    classes = sorted(df["obiect"].unique())
    print(f"{len(df)} grile, clase: {classes}")

    # Amestecam grilele si pastram o parte pentru validare
    df = df.sample(frac=1, random_state=0)
    n_val = max(1, int(len(df) * VAL_PART))
    val_df = df[:n_val]
    train_df = df[n_val:]

    train_loader = DataLoader(GridDataset(train_df, classes, train=True),
                              batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(GridDataset(val_df, classes), batch_size=BATCH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(arch, len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()

    best = -1
    history = []
    os.makedirs(MODEL_DIR, exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0
        for x, y, cls, noise in train_loader:
            x = x.to(device)
            y = y.to(device)
            cls = cls.to(device)
            # Din iesirile modelului luam doar scorul pentru obiectul cerut in grila
            logits = grid_logits(model, x, cls)
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total = total + loss.item() * len(x)

        val_loss, acc = evaluate(model, val_loader, device)
        print(f"Epoca {epoch}: loss {total / len(train_df):.4f}, loss validare {val_loss:.4f}, "
              f"grile corecte la validare {acc:.3f}")
        history.append({"epoca": epoch, "loss_antrenare": total / len(train_df),
                        "loss_validare": val_loss, "grile_corecte": acc})
        # Salvam curbele dupa fiecare epoca, sa ramana si daca oprim antrenarea
        save_curves(history, arch)

        # Pastram modelul cu cele mai multe grile corecte
        if acc > best:
            best = acc
            saved = {"state_dict": model.state_dict(), "classes": classes,
                     "cell": CELL, "topk": TOPK, "arch": arch}
            if arch == "convnext_tiny":
                path = os.path.join(MODEL_DIR, "grid_convnext.pt")
            else:
                path = os.path.join(MODEL_DIR, "grid_model.pt")
            torch.save(saved, path)
            print("Salvat:", path)


if __name__ == "__main__":
    main()
