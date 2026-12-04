"""
Demo de robustete (5 cazuri consecutive) pentru https://neal.fun/not-a-robot/
Reutilizeaza modelele open-source locale din solver.py (CLIP, Grounding, ddddocr)
fara API-uri comerciale.

Rulare: python3 neal_demo.py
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

CLOUDFLARE_WAIT = 120


def wait_for_game(page):
    """Asteapta sa treaca eventuala verificare Cloudflare de la intrarea pe site."""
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
                time.sleep(1.5)
                return True
        except Exception:
            continue
    return False


def get_visible_text(page):
    """Extrage textul vizibil din pagina."""
    try:
        return page.inner_text("body").lower()
    except Exception:
        return ""


def solve_level_1_checkbox(page):
    """Nivelul 1: Bifeaza casuta 'I'm not a robot' si asteapta animatia."""
    print("[Nivel 1/5] Checkbox - 'I'm not a robot'")
    selectors = [
        "input[type='checkbox']",
        "[role='checkbox']",
        "[class*='checkbox']",
        "[class*='check-box']",
    ]
    for sel in selectors:
        loc = page.locator(sel).first
        try:
            if loc.is_visible(timeout=2000):
                loc.click()
                time.sleep(3.0)
                print("  -> Checkbox bifat.")
                return True
        except Exception:
            continue
    print("  -> Nu am gasit checkbox-ul.")
    return False


def find_grid_tiles(page):
    """Cauta celulele unei grile de imagini (9 sau 16 elemente)."""
    candidate_selectors = [
        ".grid img",
        "[class*='grid'] img",
        "[class*='grid'] > div",
        "[class*='tile']",
        "[class*='cell']",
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
    Rezolva o provocare de tip grila (ex. Stop Signs 4x4, Vegetables 3x3).
    Pe grile 4x4 (o singura imagine taiata), ruleaza Visual Grounding pe toata grila.
    Pe grile 3x3 (imagini separate), ruleaza CLIP pe fiecare celula.
    """
    print(f"[{level_name}] Caut celulele grilei...")
    tiles = find_grid_tiles(page)
    if not tiles:
        print("  -> Nu am gasit o grila 3x3 sau 4x4 vizibila.")
        return False

    n = len(tiles)
    size = 4 if n == 16 else 3
    print(f"  -> Am gasit {n} celule ({size}x{size}). Analizez vizual...")

    selected = []

    if size == 4 and detector_class is not None:
        first_box = tiles[0].bounding_box()
        last_box = tiles[-1].bounding_box()
        grid_clip = {
            "x": first_box["x"],
            "y": first_box["y"],
            "width": (last_box["x"] + last_box["width"]) - first_box["x"],
            "height": (last_box["y"] + last_box["height"]) - first_box["y"],
        }
        grid_path = os.path.join(IMG_DIR, "neal_grid_4x4.png")
        page.screenshot(path=grid_path, clip=grid_clip)
        grid_img = cv2.imread(grid_path)
        selected = solver.solve_grounding_grid(grid_img, detector_class, 4)
    else:
        clip_vals = []
        for idx, tile in enumerate(tiles):
            tile_path = os.path.join(IMG_DIR, f"tile_{idx}.png")
            try:
                tile.screenshot(path=tile_path)
            except Exception:
                continue
            pil_img = Image.open(tile_path).convert("RGB")
            pos_score = solver.clip_scores(pil_img, [pos_prompt, neg_prompt])[0]
            clip_vals.append((idx, pos_score))
            if pos_score >= clip_threshold:
                selected.append(idx)

        if not selected and clip_vals:
            clip_vals.sort(key=lambda x: x[1], reverse=True)
            selected = [idx for idx, _ in clip_vals[:2]]

    print(f"  -> Pozitii selectate: {selected}")
    for idx in selected:
        try:
            tiles[idx].click()
            time.sleep(0.25)
        except Exception:
            continue

    click_verify(page)
    return True


def solve_level_3_wiggles(page, max_attempts=6):
    """Nivelul 3: Wiggles (eliminare linii rosii + OCR cu ddddocr)."""
    print("[Nivel 3/5] Wiggles - OCR pe text distorsionat")

    for attempt in range(1, max_attempts + 1):
        img_path = os.path.join(IMG_DIR, f"wiggles_{attempt}.png")
        captured = False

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

        bgr = cv2.imread(img_path)
        if bgr is not None:
            b, g, r = cv2.split(bgr)
            red_lines = (r.astype(np.int16) - b.astype(np.int16)) > 20
            clean = r.copy()
            clean[red_lines] = 255
            clean = cv2.resize(clean, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            clean = cv2.normalize(clean, None, 0, 255, cv2.NORM_MINMAX)
            _, clean = cv2.threshold(clean, 210, 255, cv2.THRESH_BINARY)
            kernel = np.ones((2, 2), np.uint8)
            clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)
            cv2.imwrite(img_path, clean)

        text = solver.read_text(img_path).strip().upper()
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

        time.sleep(1.5)
        body = get_visible_text(page)
        if "wiggles" not in body and "level 3" not in body:
            print("  -> Nivelul 3 trecut!")
            return True

    print("  -> Nivelul 3 nu a fost trecut.")
    return False


def solve_level_5_rotation(page):
    """
    Nivelul 5: Rotation (Reassemble the Intersection).
    Identifica cele 9 piese patrate din DOM indiferent de tag/clasa CSS,
    apoi gaseste orientarea optima globala prin potrivirea marginilor (edge matching + DP).
    """
    print("[Nivel 5/5] Rotation - reasamblare grila 3x3 prin potrivire de margini")

    found_count = 0
    for _ in range(8):
        found_count = page.evaluate("""() => {
            document.querySelectorAll('[data-neal-rot]').forEach(e => e.removeAttribute('data-neal-rot'));
            const els = Array.from(document.querySelectorAll('img, canvas, button, div'));
            const groups = {};
            for (const el of els) {
                const r = el.getBoundingClientRect();
                if (r.width < 60 || r.width > 180 || r.height < 60 || r.height > 180) continue;
                if (Math.abs(r.width - r.height) > 10) continue;
                const st = window.getComputedStyle(el);
                if (st.visibility === 'hidden' || st.display === 'none' || parseFloat(st.opacity) === 0) continue;
                const hasVisual = el.tagName === 'IMG' || el.tagName === 'CANVAS'
                    || (st.backgroundImage && st.backgroundImage !== 'none')
                    || st.cursor === 'pointer';
                if (!hasVisual) continue;
                const key = `${el.tagName}_${Math.round(r.width/5)*5}_${Math.round(r.height/5)*5}`;
                if (!groups[key]) groups[key] = [];
                groups[key].push({ el, x: r.left, y: r.top });
            }
            for (const key of Object.keys(groups)) {
                if (groups[key].length === 9) {
                    const arr = groups[key];
                    arr.sort((a, b) => (Math.abs(a.y - b.y) > 20 ? a.y - b.y : a.x - b.x));
                    arr.forEach((item, idx) => item.el.setAttribute('data-neal-rot', String(idx)));
                    return 9;
                }
            }
            return 0;
        }""")
        if found_count == 9:
            break
        time.sleep(0.5)

    if found_count != 9:
        print(f"  -> Nu am gasit grila 3x3 pentru rotire (gasite: {found_count}).")
        return False

    tiles = [page.locator(f"[data-neal-rot='{i}']") for i in range(9)]

    rots = []
    for idx, tile in enumerate(tiles):
        path = os.path.join(IMG_DIR, f"rot_tile_{idx}.png")
        tile.screenshot(path=path)
        img = cv2.imread(path)
        img = cv2.resize(img, (100, 100))
        img = img[2:-2, 2:-2].astype(np.float32)
        r0 = img
        r1 = cv2.rotate(r0, cv2.ROTATE_90_CLOCKWISE)
        r2 = cv2.rotate(r1, cv2.ROTATE_90_CLOCKWISE)
        r3 = cv2.rotate(r2, cv2.ROTATE_90_CLOCKWISE)
        rots.append([r0, r1, r2, r3])

    def cost_h(i, ri, j, rj):
        return float(np.mean(np.abs(rots[i][ri][:, -1, :] - rots[j][rj][:, 0, :])))

    def cost_v(i, ri, j, rj):
        return float(np.mean(np.abs(rots[i][ri][-1, :, :] - rots[j][rj][0, :, :])))

    states = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)]

    dp0 = {
        (a, b, c): cost_h(0, a, 1, b) + cost_h(1, b, 2, c)
        for a, b, c in states
    }

    dp1 = {}
    parent1 = {}
    for s1 in states:
        d, e, f = s1
        row_cost = cost_h(3, d, 4, e) + cost_h(4, e, 5, f)
        best_c, best_p = 1e18, None
        for s0 in states:
            a, b, c = s0
            tot = dp0[s0] + cost_v(0, a, 3, d) + cost_v(1, b, 4, e) + cost_v(2, c, 5, f) + row_cost
            if tot < best_c:
                best_c, best_p = tot, s0
        dp1[s1] = best_c
        parent1[s1] = best_p

    best_total, best_s2, best_s1 = 1e18, None, None
    for s2 in states:
        g, h, k = s2
        row_cost = cost_h(6, g, 7, h) + cost_h(7, h, 8, k)
        for s1 in states:
            d, e, f = s1
            tot = dp1[s1] + cost_v(3, d, 6, g) + cost_v(4, e, 7, h) + cost_v(5, f, 8, k) + row_cost
            if tot < best_total:
                best_total, best_s2, best_s1 = tot, s2, s1

    best_s0 = parent1[best_s1]
    best_clicks = list(best_s0) + list(best_s1) + list(best_s2)
    print(f"  -> Click-uri de rotire calculate per piesa: {best_clicks}")

    for idx, clicks in enumerate(best_clicks):
        for _ in range(clicks):
            tiles[idx].click()
            time.sleep(0.25)

    time.sleep(0.5)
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

        # Nivel 2: Stop Signs (grila 4x4 cu Visual Grounding)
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

        # Nivel 3: Wiggles (OCR cu eliminare linii rosii)
        if solve_level_3_wiggles(page):
            passed += 1
        time.sleep(1.5)

        # Nivel 4: Vegetables (grila 3x3 - definitia botanica)
        if solve_grid_challenge(
            page,
            level_name="Nivel 4/5 - Vegetables",
            pos_prompt="a photo of a root, bulb, or leafy vegetable without seeds",
            neg_prompt="a photo of a fruit with seeds, tomatoes, eggplant, corn, grapes, bananas, avocado, or a toy",
            detector_class=None,
            clip_threshold=0.60,
        ):
            passed += 1
        time.sleep(1.5)

        # Nivel 5: Rotation (grila 3x3 - edge matching)
        if solve_level_5_rotation(page):
            passed += 1
        time.sleep(2.0)

        print("=" * 45)
        print(f"REZULTAT DEMO ROBUSTETE (neal.fun): {passed}/{total} etape executate")
        print("=" * 45)

        time.sleep(5)
        browser.close()


if __name__ == "__main__":
    run_demo()