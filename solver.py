# Modelele care rezolva captcha-urile: grile, text si rotire

import os
import subprocess
import sys
import time

import cv2
import ddddocr
import requests
import torch
import torch.nn as nn
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from PIL import Image
from torchvision import models
from torchvision.models import detection
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, CLIPModel, CLIPProcessor

from common import MEAN, STD, build_model

# Clasele modelului antrenat. La incarcare se iau din fisierul modelului, daca sunt acolo
CLASSES = ["bicycle", "bridge", "bus", "car", "chimney", "fire hydrant",
           "motorcycle", "traffic light", "zebra crossing"]

TILE = 224
# Peste acest scor spunem ca obiectul apare in patrat
GRID_THRESHOLD = 0.45
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "grid_convnext.pt")

model = None
ocr = None

DETECTOR_OBJECTS = ["bicycle", "boat", "bus", "car", "fire hydrant", "motorcycle",
                    "parking meter", "traffic light"]
detector = None
# Scorul minim al detectorului pe grilele 4x4 (pe patratele 3x3 ramane 0.35)
BIG_GRID_SCORE = 0.3
# Cat din patrat trebuie acoperit de obiect, respectiv cat din obiect trebuie sa cada in patrat
TILE_PART = 0.15
BOX_PART = 0.3
detector_names = None
device = "cuda" if torch.cuda.is_available() else "cpu"

# Model de limbaj open source, rulat local cu Ollama, pentru intrebarile de la Text Captcha
OLLAMA_SERVER = "http://localhost:11434"
LLM_NAME = "phi4-mini"
llm = None

# Model de visual grounding: primeste o poza si un text si gaseste in poza lucrul din text
GROUNDING_NAME = "IDEA-Research/grounding-dino-tiny"
grounding_model = None
grounding_processor = None
# La grile cerem mai multa siguranta decat la butoane, ca sa nu bifam patrate gresite.
# Pe un patrat fara obiect modelul da scoruri pana pe la 0.6, iar cu obiect peste 0.7
GROUNDING_TILE_THRESHOLD = 0.65
# La 4x4 obiectul e mai mic in poza mare, deci scorurile sunt mai mici
GROUNDING_BIG_THRESHOLD = 0.4

CLIP_NAME = "openai/clip-vit-base-patch32"
# Cu cate grade se roteste poza la o apasare de buton
ROTATE_STEP = 15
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
    # Cititorul de text se incarca o singura data, nu la fiecare poza
    global ocr
    if ocr is None:
        ocr = ddddocr.DdddOcr(show_ad=False)
    with open(image_path, "rb") as f:
        data = f.read()
    text = ocr.classification(data)
    return text.upper()


def ollama_running():
    try:
        requests.get(OLLAMA_SERVER, timeout=2)
        return True
    except requests.RequestException:
        return False


def start_ollama():
    # Pornim serverul Ollama daca nu ruleaza deja si verificam ca modelul e descarcat
    if not ollama_running():
        print("Ollama nu e pornit, îl pornesc...")
        try:
            subprocess.Popen(["ollama", "serve"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            raise RuntimeError("Ollama nu e instalat (https://ollama.com)")

        # Asteptam pana raspunde serverul
        for i in range(30):
            if ollama_running():
                break
            time.sleep(1)
        if not ollama_running():
            raise RuntimeError("Ollama nu a pornit in 30 de secunde")

    reply = requests.get(OLLAMA_SERVER + "/api/tags", timeout=10)
    reply.raise_for_status()
    names = []
    for m in reply.json()["models"]:
        names.append(m["name"])
    found = False
    for name in names:
        if name == LLM_NAME or name.startswith(LLM_NAME + ":"):
            found = True
    if not found:
        raise RuntimeError("Modelul lipseste, ruleaza: ollama pull " + LLM_NAME)


def get_llm():
    # Modelul de limbaj din Ollama, folosit prin LangChain. Se creeaza o singura data
    global llm
    if llm is None:
        llm = ChatOllama(model=LLM_NAME, base_url=OLLAMA_SERVER, temperature=0)
    return llm


def answer_question(question):
    # Raspunde la orice intrebare de tip text captcha cu un model de limbaj local (Ollama)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You solve text captcha questions. Think step by step "
                   "in one or two short sentences, then write the last line "
                   "exactly as: Answer: <the answer only, as short as possible>"),
        ("human", "{question}"),
    ])
    # Lantul LangChain: prompt -> model -> textul raspunsului
    chain = prompt | get_llm() | StrOutputParser()
    text = chain.invoke({"question": question}).strip()

    # Pastram doar ce vine dupa ultimul "Answer:"
    if "Answer:" in text:
        text = text.split("Answer:")[-1]
    lines = text.strip().splitlines()
    if len(lines) == 0:
        return ""
    return lines[0].strip().strip(".\"'*")


def choose_tool(page_name, description, tools):
    # Orchestratorul: modelul de limbaj citeste pagina si alege unealta care o rezolva.
    # tools este lista de unelte LangChain, fiecare cu nume si descriere
    names = []
    listing = ""
    for t in tools:
        names.append(t.name)
        listing = listing + "- " + t.name + ": " + t.description + "\n"

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are the orchestrator of a CAPTCHA solving agent. "
                   "Pick the one tool that solves the captcha on the page."),
        ("human", "Page: {page}\n{description}\n\nTools:\n{tools}"),
    ])
    # Raspunsul e obligat sa fie numele uneia dintre unelte, nimic altceva
    schema = {"title": "ToolChoice", "description": "The tool that solves the captcha",
              "type": "object",
              "properties": {"tool": {"type": "string", "enum": names}},
              "required": ["tool"]}
    chain = prompt | get_llm().with_structured_output(schema, method="json_schema")
    answer = chain.invoke({"page": page_name, "description": description, "tools": listing})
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
    global CLASSES
    saved = torch.load(MODEL_PATH, map_location="cpu")
    # Lista de clase salvata la antrenare, ca ordinea sa fie sigur cea buna
    if "classes" in saved:
        CLASSES = saved["classes"]
    # In fisier scrie ce fel de retea a fost antrenata
    if saved.get("arch") == "convnext_tiny":
        model = models.convnext_tiny()
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(CLASSES))
    else:
        # Aceeasi retea ca la antrenare, construita cu functia din common.py
        model = build_model(len(CLASSES), pretrained=False)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    model.to(device)


def predict(tile):
    if model is None:
        load_model()

    rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).float() / 255
    x = x.permute(2, 0, 1)
    for c in range(3):
        x[c] = (x[c] - MEAN[c]) / STD[c]

    with torch.no_grad():
        out = model(x.unsqueeze(0).to(device))
    scores = torch.sigmoid(out[0])
    return scores.tolist()


def solve_grid(grid_img, obiect):
    if model is None:
        load_model()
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

    # Alegem toate patratele in care modelul e destul de sigur ca apare obiectul
    positions = []
    for i in range(9):
        if scores[i] > GRID_THRESHOLD:
            positions.append(i)

    # Daca niciunul nu trece pragul, luam cele mai bune 3, cum a fost antrenat modelul
    if len(positions) == 0:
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


def complete_positions(grid_img, obiect, positions):
    # Adauga la pozitiile date patratele cu cel mai mare scor la modelul antrenat, pana sunt 3
    if model is None:
        load_model()
    target = CLASSES.index(find_object(obiect))

    if grid_img.shape[0] != 672 or grid_img.shape[1] != 672:
        grid_img = cv2.resize(grid_img, (672, 672), interpolation=cv2.INTER_LINEAR)

    scores = []
    for tile in split_grid(grid_img):
        scores.append(predict(tile)[target])

    result = []
    for i in positions:
        result.append(i)
    while len(result) < 3:
        best = -1
        for i in range(9):
            if i in result:
                continue
            if best == -1 or scores[i] > scores[best]:
                best = i
        result.append(best)

    result.sort()
    return result


def load_detector():
    global detector, detector_names
    weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    detector = detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
    detector.eval()
    detector.to(device)
    detector_names = weights.meta["categories"]


def detect(img, name, zoom, min_score=0.35):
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
        if label == name and score > min_score:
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

    # La 4x4 obiectele sunt mici in poza mare, deci acceptam si detectii mai putin sigure
    boxes = detect(grid_img, name, 2, BIG_GRID_SCORE)
    for i in range(size * size):
        row = i // size
        col = i % size
        for box in boxes:
            overlap_w = min(box[2], (col + 1) * tile_w) - max(box[0], col * tile_w)
            overlap_h = min(box[3], (row + 1) * tile_h) - max(box[1], row * tile_h)
            if overlap_w <= 0 or overlap_h <= 0:
                continue
            overlap = overlap_w * overlap_h
            box_area = (box[2] - box[0]) * (box[3] - box[1])
            # Luam patratul daca obiectul ocupa o parte din el sau daca o bucata buna
            # din obiect cade in el (un semafor e subtire si acopera putin din patrat)
            if overlap > TILE_PART * tile_w * tile_h or overlap > BOX_PART * box_area:
                if i not in positions:
                    positions.append(i)
    return positions


def load_grounding():
    global grounding_model, grounding_processor
    grounding_processor = AutoProcessor.from_pretrained(GROUNDING_NAME)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(GROUNDING_NAME)
    grounding_model.eval()
    grounding_model.to(device)


def ground(image, text, threshold=0.25):
    # Intoarce cutiile [x1, y1, x2, y2] din poza care se potrivesc cu textul
    if grounding_model is None:
        load_grounding()

    inputs = grounding_processor(images=image, text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = grounding_model(**inputs)
    result = grounding_processor.post_process_grounded_object_detection(
        out, inputs.input_ids, threshold=threshold, text_threshold=0.2,
        target_sizes=[[image.height, image.width]])[0]

    boxes = []
    for box in result["boxes"]:
        boxes.append(box.tolist())
    return boxes


def solve_grounding_grid(grid_img, obiect, size):
    # Pentru obiectele pe care nu le stie detectorul (crosswalks, stairs, bridges, tractors...)
    # Modelul de grounding primeste direct textul cerut de Google
    text = obiect.lower().strip() + "."
    tile_h = grid_img.shape[0] / size
    tile_w = grid_img.shape[1] / size
    positions = []

    if size == 3:
        # La 3x3 fiecare patrat e alta poza, le luam pe rand
        for i in range(9):
            row = i // 3
            col = i % 3
            tile = grid_img[int(row * tile_h):int((row + 1) * tile_h),
                            int(col * tile_w):int((col + 1) * tile_w)]
            image = Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            if len(ground(image, text, GROUNDING_TILE_THRESHOLD)) > 0:
                positions.append(i)
        return positions

    # La 4x4 e o singura poza mare: luam patratele peste care cad cutiile gasite
    image = Image.fromarray(cv2.cvtColor(grid_img, cv2.COLOR_BGR2RGB))
    for box in ground(image, text, GROUNDING_BIG_THRESHOLD):
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        if box_area > 0.8 * grid_img.shape[0] * grid_img.shape[1]:
            # Cutie cat toata poza: modelul nu a gasit de fapt obiectul
            continue
        for i in range(size * size):
            row = i // size
            col = i % size
            overlap_w = min(box[2], (col + 1) * tile_w) - max(box[0], col * tile_w)
            overlap_h = min(box[3], (row + 1) * tile_h) - max(box[1], row * tile_h)
            if overlap_w > 0 and overlap_h > 0 and overlap_w * overlap_h > 0.15 * tile_w * tile_h:
                if i not in positions:
                    positions.append(i)
    positions.sort()
    return positions


def find_button(screenshot_path, word):
    # Cauta in captura paginii butonul pe care scrie cuvantul dat si intoarce centrul lui
    image = Image.open(screenshot_path).convert("RGB")
    for box in ground(image, "the " + word + " button."):
        # Modelul gaseste toate butoanele, asa ca citim ce scrie pe fiecare
        image.crop(box).save("poze/button_crop.png")
        if read_text("poze/button_crop.png") == word.upper():
            return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
    return None


def load_clip():
    global clip_model, clip_processor
    clip_model = CLIPModel.from_pretrained(CLIP_NAME)
    clip_model.eval()
    clip_model.to(device)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_NAME)


def clip_scores(image, texts):
    if clip_model is None:
        load_clip()

    inputs = clip_processor(text=texts, images=image, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out = clip_model(**inputs)
    scores = torch.softmax(out.logits_per_image[0], 0)
    return scores.tolist()


def upright_score(image):
    # Cat de sigur e modelul ca poza sta drept, intre 0 si 1
    scores = clip_scores(image, ROTATE_TEXTS)
    return scores[0]


def best_rotation(image_path):
    # Rotim poza la noi in memorie, nu pe site, si intoarcem de cate ori
    # trebuie apasat butonul de rotire la stanga ca sa stea drept
    image = Image.open(image_path).convert("RGB")
    best_step = 0
    best_score = 0
    for step in range(360 // ROTATE_STEP):
        # O apasare la stanga inseamna ROTATE_STEP grade in sens invers acelor de ceas
        rotated = image.rotate(step * ROTATE_STEP, resample=Image.BICUBIC,
                               fillcolor=(255, 255, 255))
        score = upright_score(rotated)
        if score > best_score:
            best_score = score
            best_step = step
    return best_step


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
