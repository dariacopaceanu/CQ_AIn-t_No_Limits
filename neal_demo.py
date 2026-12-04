"""
Demo de robustete (5 cazuri consecutive) pentru https://neal.fun/not-a-robot/
Reutilizeaza modelele open-source locale din solver.py (CLIP, FasterRCNN, ddddocr)
fara API-uri comerciale.

Rulare: python neal_demo.py
"""

import os
import time
import cv2
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

import solver

URL = "https://neal.fun/not-a-robot/"
IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poze_neal")
os.makedirs(IMG_DIR, exist_ok=True)

# Cat asteptam, in secunde, sa treaca verificarea Cloudflare de la intrarea pe site
CLOUDFLARE_WAIT = 120


def wait_for_game(page):
    """
    neal.fun e protejat de verificarea anti-bot Cloudflare. Nu incercam sa o ocolim:
    asteptam sa treaca singura sau sa o treaca omul din fata calculatorului.
    """
    anuntat = False
    for _ in range(CLOUDFLARE_WAIT):
        body = get_visible_text(page)
        blocat = "security verification" in body or "verify you are human" in body or "just a moment" in body
        if body.strip() != "" and not blocat:
            return True
        if not anuntat:
            print("  -> Site-ul cere verificarea Cloudflare. Daca apare o casuta in fereastra, bifeaz-o tu.")
            anuntat = True
        time.sleep(1.0)
    return False


def click_verify(page):
    """Apasa butonul Verify / Submit / Next vizibil in fereastra curenta."""
    for label in ["Verify", "VERIFY", "Submit", "Check", "Continue", "Next"]:
        btn = page.locator(f"button:has-text('{label}')").first
        try:
            if btn.is_visible(timeout=800):
                btn.click()
                time.sleep(1.2)
                return True
        except Exception:
            continue
    return False


def get_visible_text(page):
    """Extrage textul vizibil din pagina pentru a identifica tipul provocarii curente."""
    try:
        return page.inner_text("body").lower()
    except Exception:
        return ""


def solve_level_1_checkbox(page):
    """Nivelul 1: Bifeaza casuta 'I'm not a robot'."""
    print("[Nivel 1/5] Checkbox - 'I'm not a robot'")
    selectors = [
        "input[type='checkbox']",
        "[role='checkbox']",
        ".checkbox",
        "text=I'm not a robot",
    ]
    for sel in selectors:
        loc = page.locator(sel).first
        try:
            if loc.is_visible(timeout=2000):
                loc.click()
                time.sleep(1.5)
                print("  -> Checkbox bifat.")
                return True
        except Exception:
            continue
    print("  -> Nu am gasit checkbox-ul.")
    return False


def find_grid_tiles(page):
    """
    Cauta celulele unei grile de imagini (9 sau 16 elemente de dimensiuni similare).
    Returneaza lista de locatori pentru celule.
    """
    candidate_selectors = [
        ".grid img",
        "[class*='grid'] img",
        "[class*='tile']",
        "[class*='cell'] img",
        "img",
    ]
    for sel in candidate_selectors:
        locs = page.locator(sel)
        count = locs.count()
        visible_tiles = []
        for i in range(count):
            el = locs.nth(i)
            try:
                if not el.is_visible():
                    continue
                box = el.bounding_box()
                if box and 45 <= box["width"] <= 220 and 45 <= box["height"] <= 220:
                    ratio = box["width"] / max(box["height"], 1)
                    if 0.7 <= ratio <= 1.35:
                        visible_tiles.append(el)
            except Exception:
                continue
        if len(visible_tiles) in (9, 16):
            return visible_tiles
    return []


def solve_grid_challenge(page, level_name, pos_prompt, neg_prompt,
                         detector_class=None, clip_threshold=0.55):
    """
    Rezolva o provocare de tip grila (ex. Stop Signs, Vegetables).
    Combina detectorul FasterRCNN (daca exista clasa in COCO) cu CLIP pentru generalizare.
    """
    print(f"[{level_name}] Caut celulele grilei...")
    tiles = find_grid_tiles(page)
    if not tiles:
        print("  -> Nu am gasit o grila 3x3 sau 4x4 vizibila.")
        return False

    print(f"  -> Am gasit {len(tiles)} celule. Analizez vizual...")
    selected = []
    clip_vals = []

    for idx, tile in enumerate(tiles):
        tile_path = os.path.join(IMG_DIR, f"tile_{idx}.png")
        try:
            tile.screenshot(path=tile_path)
        except Exception:
            continue

        matched = False

        # 1. Verificare cu FasterRCNN (daca obiectul e in clasele COCO, ex. 'stop sign')
        if detector_class is not None:
            img_bgr = cv2.imread(tile_path)
            if img_bgr is not None:
                boxes = solver.detect(img_bgr, detector_class, zoom=2)
                if len(boxes) > 0:
                    matched = True

        # 2. Verificare cu CLIP (functioneaza pentru orice categorie: legume, semne etc.)
        pil_img = Image.open(tile_path).convert("RGB")
        scores = solver.clip_scores(pil_img, [pos_prompt, neg_prompt])
        pos_score = scores[0]
        clip_vals.append((idx, pos_score))

        if pos_score >= clip_threshold:
            matched = True

        if matched:
            selected.append(idx)

    # Daca niciun tile nu a trecut pragul, luam top 3 dupa scorul CLIP
    if not selected and clip_vals:
        clip_vals.sort(key=lambda x: x[1], reverse=True)
        selected = [idx for idx, _ in clip_vals[:3]]

    print(f"  -> Pozitii selectate: {selected}")
    for idx in selected:
        try:
            tiles[idx].click()
            time.sleep(0.25)
        except Exception:
            continue

    click_verify(page)
    return True


def solve_level_3_wiggles(page, max_attempts=4):
    """
    Nivelul 3: Wiggles (text distorsionat care se misca).
    Face screenshot la canvas/imagine si foloseste ddddocr din solver.py.
    """
    print("[Nivel 3/5] Wiggles - OCR pe text distorsionat")

    for attempt in range(1, max_attempts + 1):
        img_path = os.path.join(IMG_DIR, f"wiggles_{attempt}.png")
        captured = False

        # Cautam canvas-ul sau imaginea cu textul
        for sel in ["canvas", "[class*='captcha'] img", "[class*='wiggle'] img", "img"]:
            loc = page.locator(sel).first
            try:
                if loc.is_visible(timeout=1000):
                    box = loc.bounding_box()
                    if box and box["width"] >= 80 and box["height"] >= 30:
                        loc.screenshot(path=img_path)
                        captured = True
                        break
            except Exception:
                continue

        if not captured:
            print("  -> Nu am gasit imaginea/canvas-ul pentru OCR.")
            return False

        # Preprocesare usoara (marire + contrast) pentru textul distorsionat
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
            cv2.imwrite(img_path, gray)

        text = solver.read_text(img_path).strip()
        print(f"  -> Incercarea {attempt}: text citit = '{text}'")

        inp = page.locator("input[type='text'], input:not([type='checkbox']):not([type='hidden'])").first
        try:
            inp.wait_for(state="visible", timeout=2000)
            inp.fill("")
            inp.fill(text)
            time.sleep(0.3)
            click_verify(page)
        except Exception as e:
            print(f"  -> Eroare la completarea input-ului: {e}")
            return False

        # Verificam daca am trecut la nivelul urmator (input-ul dispare sau textul paginii se schimba)
        time.sleep(1.0)
        body = get_visible_text(page)
        if "vegetable" in body or "rotate" in body or "select all" in body:
            print("  -> Nivelul 3 trecut!")
            return True

    # Nicio incercare nu ne-a dus la nivelul urmator
    print("  -> Nivelul 3 nu a fost trecut.")
    return False


def solve_level_5_rotation(page, steps=12):
    """
    Nivelul 5: Rotation.
    Roteste imaginea pas cu pas, evalueaza fiecare pozitie cu CLIP,
    apoi revine la orientarea cu scorul maxim si apasa Verify.
    """
    print("[Nivel 5/5] Rotation - orientare imagine cu CLIP")

    # Identificam imaginea de rotit (cea mai mare imagine/canvas din centrul ferestrei)
    target_el = None
    best_area = 0
    for sel in ["canvas", "img"]:
        locs = page.locator(sel)
        for i in range(locs.count()):
            el = locs.nth(i)
            try:
                if not el.is_visible():
                    continue
                box = el.bounding_box()
                if box:
                    area = box["width"] * box["height"]
                    if area > best_area and box["width"] >= 80:
                        best_area = area
                        target_el = el
            except Exception:
                continue

    if target_el is None:
        print("  -> Nu am gasit imaginea de rotit.")
        return False

    # Identificam butonul de rotire (dreapta / inainte)
    rotate_btn = None
    for sel in [
        "button[aria-label*='rotate' i]",
        "button[aria-label*='right' i]",
        "button:has-text('↻')",
        "button:has-text('→')",
        "[class*='rotate'] button",
    ]:
        cand = page.locator(sel).last
        try:
            if cand.is_visible(timeout=800):
                rotate_btn = cand
                break
        except Exception:
            continue

    if rotate_btn is None:
        print("  -> Nu am gasit butonul de rotire.")
        return False

    rotate_prompts = [
        "a photo oriented upright in the correct normal position",
        "a photo rotated sideways or upside down",
    ]

    scores = []
    for step in range(steps):
        path = os.path.join(IMG_DIR, f"rot_{step}.png")
        target_el.screenshot(path=path)
        pil_img = Image.open(path).convert("RGB")
        sc = solver.clip_scores(pil_img, rotate_prompts)[0]
        scores.append(sc)
        rotate_btn.click()
        time.sleep(0.25)

    best_step = int(np.argmax(scores))
    print(f"  -> Cel mai bun pas de rotire: {best_step}/{steps} (scor={scores[best_step]:.3f})")

    # Dupa un ciclu complet de steps click-uri suntem inapoi la 0; mergem la best_step
    for _ in range(best_step):
        rotate_btn.click()
        time.sleep(0.2)

    click_verify(page)
    return True


def run_demo():
    passed = 0
    total = 5

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context(viewport={"width": 1280, "height": 860})
        page = context.new_page()

        print(f"Deschid {URL} ...")
        # Pagina nu ajunge niciodata la "networkidle", asa ca asteptam doar continutul
        page.goto(URL, wait_until="domcontentloaded", timeout=30000)
        time.sleep(2.0)

        if not wait_for_game(page):
            print("Verificarea Cloudflare nu a trecut, nu pot ajunge la joc.")
            browser.close()
            return
        time.sleep(2.0)

        # Nivel 1: Checkbox
        if solve_level_1_checkbox(page):
            passed += 1
        time.sleep(1.5)

        # Nivel 2: Stop Signs (grila)
        if solve_grid_challenge(
            page,
            level_name="Nivel 2/5 - Stop Signs",
            pos_prompt="a photo containing a red stop sign",
            neg_prompt="a photo without any stop sign",
            detector_class="stop sign",
            clip_threshold=0.58,
        ):
            passed += 1
        time.sleep(1.5)

        # Nivel 3: Wiggles (OCR)
        if solve_level_3_wiggles(page):
            passed += 1
        time.sleep(1.5)

        # Nivel 4: Vegetables (grila)
        if solve_grid_challenge(
            page,
            level_name="Nivel 4/5 - Vegetables",
            pos_prompt="a photo of a vegetable",
            neg_prompt="a photo of a fruit, object, or person",
            detector_class=None,
            clip_threshold=0.55,
        ):
            passed += 1
        time.sleep(1.5)

        # Nivel 5: Rotation
        if solve_level_5_rotation(page):
            passed += 1
        time.sleep(2.0)

        print("=" * 45)
        print(f"REZULTAT DEMO ROBUSTETE (neal.fun): {passed}/{total} etape executate")
        print("=" * 45)

        # Lasam browserul deschis 5 secunde pentru a vedea rezultatul la demo
        time.sleep(5)
        browser.close()


if __name__ == "__main__":
    run_demo()
