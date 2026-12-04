# Alege cele 3 patrate din grila pe care trebuie dat click

import os
import sys

import cv2
import ddddocr
import torch
import torch.nn as nn
from torchvision import models

# Ordinea trebuie sa fie aceeasi cu cea din modelul antrenat
CLASSES = ["bicycle", "bridge", "bus", "car", "chimney", "fire hydrant",
           "motorcycle", "traffic light", "zebra crossing"]

TILE = 224
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "grid_model.pt")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

model = None


def split_grid(grid):
    tiles = []
    for row in range(3):
        for col in range(3):
            y = row * TILE
            x = col * TILE
            tile = grid[y:y + TILE, x:x + TILE]
            tiles.append(tile)
    return tiles


def read_text(image_path):
    ocr = ddddocr.DdddOcr(show_ad=False)
    f = open(image_path, "rb")
    data = f.read()
    f.close()
    text = ocr.classification(data)
    return text.upper()


def find_object(text):
    text = text.lower()
    if "crosswalk" in text:
        return "zebra crossing"
    for name in CLASSES:
        if name in text:
            return name
    return None


def load_model():
    global model
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()


def predict(tile):
    if model is None:
        load_model()

    rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).float() / 255
    x = x.permute(2, 0, 1)
    for c in range(3):
        x[c] = (x[c] - MEAN[c]) / STD[c]

    with torch.no_grad():
        out = model(x.unsqueeze(0))
    scores = torch.softmax(out[0], 0)
    return scores.tolist()


def solve_grid(grid_img, obiect):
    name = find_object(obiect)
    if name is None:
        print("Nu cunosc obiectul:", obiect)
        return []
    target = CLASSES.index(name)

    if grid_img.shape[0] != 672 or grid_img.shape[1] != 672:
        grid_img = cv2.resize(grid_img, (672, 672), interpolation=cv2.INTER_AREA)

    scores = []
    for tile in split_grid(grid_img):
        tile_scores = predict(tile)
        scores.append(tile_scores[target])

    positions = []
    for k in range(3):
        best = -1
        for i in range(9):
            if i in positions:
                continue
            if best == -1 or scores[i] > scores[best]:
                best = i
        if scores[best] > 0.5:
            positions.append(best)

    positions.sort()
    return positions


def main():
    if len(sys.argv) < 3:
        print('Folosire: python solver.py grila.jpg "car"')
        return

    grid = cv2.imread(sys.argv[1])
    if grid is None:
        print("Nu pot citi poza:", sys.argv[1])
        return

    # Luam toate cuvintele de dupa poza, ca sa mearga si fara ghilimele
    obiect = " ".join(sys.argv[2:])
    print(solve_grid(grid, obiect))


if __name__ == "__main__":
    main()
