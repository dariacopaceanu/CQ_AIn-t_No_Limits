"""Solver pe CLIP, vocabular deschis: obiectul vine din textul cerintei, nu dintr-o lista fixa.

  from solver_clip import solve_grid
  solve_grid("grila.png", "fire extinguisher")                 # 3x3, zero-shot
  solve_grid("grila.png", "car", n=4)                          # 4x4
  solve_grid("grila.png", "bus", n=3, top_k=3)                 # daca se stie cate sunt corecte
  solve_grid("grila.png", "bus", weights="clip_ft_3x3.pt")     # model fine-tuned (finetune_clip_3x3.py)

Scoruri pe patrat:
  - zero-shot: asemanarea imagine-text, standardizata in interiorul grilei (z-score); prag implicit 0.5
  - fine-tuned: logit calibrat la antrenare (a*sim + b); prag implicit 0
Pragurile se aleg pe screenshot-uri reale cu eval_real.py, nu se ghicesc.

Instalare: pip install torch transformers pillow numpy
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPTokenizer

NAME = "openai/clip-vit-base-patch32"
MEAN = [0.4815, 0.4578, 0.4082]
STD = [0.2686, 0.2613, 0.2758]
TEMPLATES = ["a photo of a {}.", "a blurry photo of a {}.", "a photo of the {}."]
_cache = {}


class Clip:
    pass


def load(weights=None):
    if weights in _cache:
        return _cache[weights]
    c = Clip()
    c.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c.model = CLIPModel.from_pretrained(NAME).to(c.dev).eval()
    c.tok = CLIPTokenizer.from_pretrained(NAME)
    c.a, c.b, c.tuned = float(c.model.logit_scale.exp()), 0.0, False
    if weights:
        ck = torch.load(weights, map_location="cpu")
        c.model.load_state_dict(ck["vision"], strict=False)
        c.a, c.b, c.tuned = ck["a"], ck["b"], True
    _cache[weights] = c
    return c


def to_pil(img):
    if isinstance(img, np.ndarray):
        return Image.fromarray(img).convert("RGB")  # numpy trebuie sa fie RGB, nu BGR
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    return Image.open(img).convert("RGB")


def split_n(img, n):
    w, h = img.size
    return [img.crop((c * w // n, r * h // n, (c + 1) * w // n, (r + 1) * h // n))
            for r in range(n) for c in range(n)]


def prep(tiles):
    m, s = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]
    xs = []
    for t in tiles:
        a = torch.from_numpy(np.asarray(t.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0)
        xs.append((a.permute(2, 0, 1) - m) / s)
    return torch.stack(xs)


def img_emb(c, x):
    """x: (N,3,224,224) -> embeddings normalizate (N,D). Cu gradient (apelantul pune no_grad la inferenta)."""
    out = c.model.vision_model(pixel_values=x)
    return F.normalize(c.model.visual_projection(out.pooler_output), dim=-1)


@torch.no_grad()
def text_emb(c, obiect):
    embs = []
    for t in TEMPLATES:
        inp = c.tok([t.format(obiect)], padding=True, return_tensors="pt").to(c.dev)
        out = c.model.text_model(**inp)
        embs.append(F.normalize(c.model.text_projection(out.pooler_output), dim=-1))
    return F.normalize(torch.cat(embs).mean(0, keepdim=True), dim=-1)[0]


@torch.no_grad()
def tile_scores(grid_img, obiect, n=3, weights=None):
    """Scor per patrat (mai mare = mai probabil sa contina obiectul)."""
    c = load(weights)
    tiles = split_n(to_pil(grid_img), n)
    x = prep(tiles).to(c.dev)
    sim = (img_emb(c, x) @ text_emb(c, obiect)).float().cpu()
    if c.tuned:
        return (c.a * sim + c.b).tolist()
    return ((sim - sim.mean()) / (sim.std() + 1e-6)).tolist()


def solve_grid(grid_img, obiect, n=3, top_k=None, threshold=None, weights=None):
    s = np.array(tile_scores(grid_img, obiect, n, weights))
    if top_k:
        return sorted(np.argsort(-s)[:top_k].tolist())
    if threshold is None:
        threshold = 0.0 if weights else 0.5
    pos = np.where(s > threshold)[0].tolist()
    return pos or [int(s.argmax())]  # macar un patrat
