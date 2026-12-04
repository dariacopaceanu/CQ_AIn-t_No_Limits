"""Strange grile REALE pentru evaluare si construieste labels.json.

1) Salveaza o grila (din codul de screenshot al fetelor) cu:
       from collect_real import save_grid
       save_grid(grid_path_sau_array_bgr, "motorcycle", n=3)      # -> real/motorcycle_001.png
   sau din terminal:  python collect_real.py add poze/grid_crop.png motorcycle

2) Eticheteaza: python collect_real.py label
   Pentru fiecare grila nelabelata afiseaza imaginea (se deschide in viewer-ul sistemului) si cere pozitiile
   corecte, pe randuri 0..8 (ex: 1 2 7). Enter gol = sari peste.

3) Rezultat: real/labels.json, folosit de:  python ../eval_real.py --labels real/labels.json --solver ensemble
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
REAL = HERE / "real"
LABELS = REAL / "labels.json"


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def save_grid(img, obiect, n=3):
    REAL.mkdir(exist_ok=True)
    k = len(list(REAL.glob(f"{_slug(obiect)}_*.png"))) + 1
    dst = REAL / f"{_slug(obiect)}_{k:03d}__n{n}.png"
    if isinstance(img, np.ndarray):  # BGR (cv2) -> RGB
        Image.fromarray(np.ascontiguousarray(img[:, :, ::-1])).save(dst)
    elif isinstance(img, Image.Image):
        img.convert("RGB").save(dst)
    else:
        shutil.copy(img, dst)
    print("salvat", dst)
    return dst


def _load():
    return json.loads(LABELS.read_text(encoding="utf-8")) if LABELS.exists() else []


def label():
    import os
    items = _load()
    done = {it["image"] for it in items}
    for f in sorted(REAL.glob("*.png")):
        rel = f"real/{f.name}"
        if rel in done:
            continue
        m = re.match(r"(.+)_\d+__n(\d)\.png", f.name)
        if not m:
            continue
        obiect, n = m.group(1).replace("-", " "), int(m.group(2))
        try:
            os.startfile(f)  # Windows
        except Exception:
            pass
        ans = input(f"{f.name}  ({obiect}, {n}x{n}) pozitii corecte [0..{n*n-1}], ex '1 2 7' (Enter=sari, q=iesi): ").strip()
        if ans.lower() == "q":
            break
        if not ans:
            continue
        pos = sorted({int(x) for x in re.split(r"[,\s]+", ans) if x != ""})
        items.append({"image": rel, "obiect": obiect, "n": n, "positions": pos})
        LABELS.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} grile etichetate in {LABELS}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "label":
        label()
    elif len(sys.argv) >= 4 and sys.argv[1] == "add":
        save_grid(sys.argv[2], " ".join(sys.argv[3:]))
    else:
        print(__doc__)
