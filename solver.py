# Modelele care rezolva captcha-urile: grile, text si rotire

import json
import os
import sys

import cv2
import ddddocr
import requests
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision.models import detection
from transformers import CLIPModel, CLIPProcessor

from common import MEAN, STD, build_model

# Ordinea trebuie sa fie aceeasi cu cea din modelul antrenat
CLASSES = ["bicycle", "bridge", "bus", "car", "chimney", "fire hydrant",
           "motorcycle", "traffic light", "zebra crossing"]

TILE = 224
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "grid_model.pt")

model = None

DETECTOR_OBJECTS = ["bicycle", "boat", "bus", "car", "fire hydrant", "motorcycle",
                    "parking meter", "traffic light"]
detector = None
detector_names = None
device = "cuda" if torch.cuda.is_available() else "cpu"

# Model de limbaj open source, rulat local cu Ollama, pentru intrebarile de la Text Captcha
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_NAME = "phi4-mini"

CLIP_NAME = "openai/clip-vit-base-patch32"
ROTATE_TEXTS = ["a photo of an animal standing upright",
                "a photo of an animal upside down",
                "a photo of an animal rotated sideways"]
ICON_NAMES = ["a bicycle", "a key", "an axe", "a hammer", "a car", "a star", "a heart",
              "a house", "a tree", "scissors", "an umbrella", "a cup", "a bell", "a flag",
              "a fish", "a bird", "a boat", "a plane", "a lock", "a clock"]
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


def answer_question(question):
    # Raspunde la orice intrebare de tip text captcha cu un model de limbaj local (Ollama)
    messages = [
        {"role": "system", "content": "You solve text captcha questions. Think step by step "
                                      "in one or two short sentences, then write the last line "
                                      "exactly as: Answer: <the answer only, as short as possible>"},
        {"role": "user", "content": question},
    ]
    reply = requests.post(OLLAMA_URL, timeout=120, json={
        "model": LLM_NAME,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0},
    })
    reply.raise_for_status()
    text = reply.json()["message"]["content"].strip()

    # Pastram doar ce vine dupa ultimul "Answer:"
    if "Answer:" in text:
        text = text.split("Answer:")[-1]
    lines = text.strip().splitlines()
    if len(lines) == 0:
        return ""
    return lines[0].strip().strip(".\"'*")


def choose_tool(page_name, description, tools):
    # Orchestratorul: modelul de limbaj citeste pagina si alege unealta care o rezolva
    text = "Page: " + page_name + "\n" + description + "\n\nTools:\n"
    for name in tools:
        text = text + "- " + name + ": " + tools[name] + "\n"

    messages = [
        {"role": "system", "content": "You are the orchestrator of a CAPTCHA solving agent. "
                                      "Pick the one tool that solves the captcha on the page."},
        {"role": "user", "content": text},
    ]
    reply = requests.post(OLLAMA_URL, timeout=120, json={
        "model": LLM_NAME,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0},
        "format": {"type": "object",
                   "properties": {"tool": {"type": "string", "enum": list(tools)}},
                   "required": ["tool"]},
    })
    reply.raise_for_status()
    answer = json.loads(reply.json()["message"]["content"])
    return answer["tool"]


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
    saved = torch.load(MODEL_PATH, map_location="cpu")
    # In fisier scrie ce fel de retea a fost antrenata
    if saved.get("arch") == "convnext_tiny":
        model = models.convnext_tiny()
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(CLASSES))
    else:
        # Aceeasi retea ca la antrenare, construita cu functia din common.py
        model = build_model(len(CLASSES), pretrained=False)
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


def clip_scores(image, texts):
    if clip_model is None:
        load_clip()

    inputs = clip_processor(text=texts, images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = clip_model(**inputs)
    scores = torch.softmax(out.logits_per_image[0], 0)
    return scores.tolist()


def upright_score(image_path):
    image = Image.open(image_path).convert("RGB")
    # Cat de sigur e modelul ca poza sta drept, intre 0 si 1
    scores = clip_scores(image, ROTATE_TEXTS)
    return scores[0]


def solve_click(image_path):
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    height = gray.shape[0]
    width = gray.shape[1]

    # Iconitele din banda de sus, in ordinea in care trebuie apasate
    icons = []
    start = -1
    for x in range(110, width):
        dark = gray[0:29, x].min() < 200
        if dark and start == -1:
            start = x
        if not dark and start != -1:
            if x - start >= 6:
                icon = gray[2:27, start - 2:x + 2]
                icon = cv2.normalize(icon, None, 0, 255, cv2.NORM_MINMAX)
                icon = cv2.copyMakeBorder(icon, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
                icon = cv2.resize(icon, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
                icons.append(icon)
            start = -1

    # Iconitele din poza au margini clare, iar fundalul e neclar
    picture = gray[32:height - 2, 2:width - 2]
    edges = cv2.Canny(picture, 250, 500)
    density = cv2.blur((edges > 0).astype("float32"), (25, 25))
    mask = (density > 0.12).astype("uint8")
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)

    places = []
    names = []
    for i in range(1, count):
        if stats[i][4] < 200 or stats[i][4] > 1000:
            continue
        x = int(centers[i][0]) + 2
        y = int(centers[i][1]) + 32
        crop = gray[max(30, y - 20):y + 20, max(0, x - 20):x + 20]
        scores = clip_scores(Image.fromarray(crop).convert("RGB"), ICON_NAMES)
        places.append([x, y])
        names.append(ICON_NAMES[scores.index(max(scores))])

    if len(icons) == 0 or len(places) < len(icons):
        print("Nu am gasit iconitele:", len(icons), "sus,", len(places), "in poza")
        return []

    scores = []
    for icon in icons:
        scores.append(clip_scores(Image.fromarray(icon).convert("RGB"), names))

    # Imperechem de fiecare data iconita si locul cu cel mai mare scor ramas
    chosen = []
    for icon in icons:
        chosen.append(-1)
    for k in range(len(icons)):
        best_i = -1
        best_j = -1
        for i in range(len(icons)):
            if chosen[i] != -1:
                continue
            for j in range(len(places)):
                if j in chosen:
                    continue
                if best_i == -1 or scores[i][j] > scores[best_i][best_j]:
                    best_i = i
                    best_j = j
        chosen[best_i] = best_j

    points = []
    for j in chosen:
        points.append(places[j])
    return points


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
