# Modelele care rezolva captcha-urile: grile, text si rotire

import os
import sys

import cv2
import ddddocr
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision.models import detection
from transformers import CLIPModel, CLIPProcessor

# Ordinea trebuie sa fie aceeasi cu cea din modelul antrenat
CLASSES = ["bicycle", "bridge", "bus", "car", "chimney", "fire hydrant",
           "motorcycle", "traffic light", "zebra crossing"]

TILE = 224
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "grid_model.pt")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

model = None

DETECTOR_OBJECTS = ["bicycle", "boat", "bus", "car", "fire hydrant", "motorcycle",
                    "parking meter", "traffic light"]
detector = None
detector_names = None
device = "cuda" if torch.cuda.is_available() else "cpu"

CLIP_NAME = "openai/clip-vit-base-patch32"
ROTATE_TEXTS = ["a photo of an animal standing upright",
                "a photo of an animal upside down",
                "a photo of an animal rotated sideways"]
clip_model = None
clip_processor = None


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
    saved = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(saved["state_dict"])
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
    scores = torch.sigmoid(out[0])
    return scores.tolist()


def solve_grid(grid_img, obiect):
    name = find_object(obiect)
    if name is None:
        print("Nu cunosc obiectul:", obiect)
        return []
    target = CLASSES.index(name)

    if grid_img.shape[0] != 672 or grid_img.shape[1] != 672:
        grid_img = cv2.resize(grid_img, (672, 672), interpolation=cv2.INTER_LINEAR)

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
        positions.append(best)

    positions.sort()
    return positions


def load_detector():
    global detector, detector_names
    weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    detector = detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
    detector.eval()
    detector.to(device)
    detector_names = weights.meta["categories"]


def detect(img, name, zoom):
    if detector is None:
        load_detector()

    big = cv2.resize(img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(big, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).float() / 255
    x = x.permute(2, 0, 1).to(device)

    with torch.no_grad():
        out = detector([x])[0]

    boxes = []
    for i in range(len(out["boxes"])):
        label = detector_names[int(out["labels"][i])]
        score = float(out["scores"][i])
        if label == name and score > 0.35:
            box = out["boxes"][i].tolist()
            boxes.append([box[0] / zoom, box[1] / zoom, box[2] / zoom, box[3] / zoom])
    return boxes


def find_detector_object(text):
    text = text.lower()
    for name in DETECTOR_OBJECTS:
        if name in text:
            return name
    return None


def solve_site_grid(grid_img, obiect, size):
    name = find_detector_object(obiect)
    if name is None:
        return None

    tile_h = grid_img.shape[0] / size
    tile_w = grid_img.shape[1] / size
    positions = []

    if size == 3:
        for i in range(9):
            row = i // 3
            col = i % 3
            tile = grid_img[int(row * tile_h):int((row + 1) * tile_h),
                            int(col * tile_w):int((col + 1) * tile_w)]
            if len(detect(tile, name, 3)) > 0:
                positions.append(i)
        return positions

    boxes = detect(grid_img, name, 2)
    for i in range(size * size):
        row = i // size
        col = i % size
        for box in boxes:
            overlap_w = min(box[2], (col + 1) * tile_w) - max(box[0], col * tile_w)
            overlap_h = min(box[3], (row + 1) * tile_h) - max(box[1], row * tile_h)
            if overlap_w > 0 and overlap_h > 0 and overlap_w * overlap_h > 0.15 * tile_w * tile_h:
                if i not in positions:
                    positions.append(i)
    return positions


def load_clip():
    global clip_model, clip_processor
    clip_model = CLIPModel.from_pretrained(CLIP_NAME)
    clip_model.eval()
    clip_processor = CLIPProcessor.from_pretrained(CLIP_NAME)


def upright_score(image_path):
    if clip_model is None:
        load_clip()

    image = Image.open(image_path).convert("RGB")
    inputs = clip_processor(text=ROTATE_TEXTS, images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = clip_model(**inputs)

    # Cat de sigur e modelul ca poza sta drept, intre 0 si 1
    scores = torch.softmax(out.logits_per_image[0], 0)
    return float(scores[0])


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
