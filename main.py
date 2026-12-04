import sys
import time

import cv2
from langchain_core.tools import StructuredTool

from browser import BrowserAgent
from solver import (answer_question, choose_tool, solve_grid, solve_site_grid, solve_grounding_grid,
                    find_object, complete_positions, solve_click, read_text, best_rotation, start_ollama,
                    ROTATE_STEP)

# Uneltele dintre care alege orchestratorul, fiecare cu descrierea pe care o citeste modelul
TOOLS = {
    "answer_question": "the captcha is a question written as text, the answer must be typed in",
    "read_text_image": "normal captcha, one image with distorted letters that must be typed in",
    "image_grid": "reCAPTCHA v2, a grid of images where the squares with an object must be selected",
    "mt_text": "MTCaptcha widget with distorted letters",
    "rotate_image": "an image must be rotated until it stands upright",
    "click_icons": "icons on an image must be clicked in the given order",
    "checkbox": "Cloudflare Turnstile, a checkbox widget must be clicked",
    "press_check": "reCAPTCHA v3, there is no puzzle, only the Check button",
}


# De cate ori incercam fiecare captcha inainte sa renuntam
MAX_TRIES = 3

# Folosit doar daca orchestratorul nu raspunde
FALLBACK_TOOLS = {
    "Text Captcha": "answer_question",
    "Normal Captcha": "read_text_image",
    "ReCaptcha V2": "image_grid",
    "MT Captcha": "mt_text",
    "Rotate Captcha": "rotate_image",
    "Click Captcha": "click_icons",
    "CloudFlare Turnstile": "checkbox",
    "ReCaptcha V3": "press_check",
}


def solve_text_captcha(agent):
    q = agent.extract_text_question()
    ans = answer_question(q)
    print(f"Intrebare: {q} -> Raspuns: {ans}")
    agent.submit_answer(ans)


def solve_normal_captcha(agent):
    path = agent.extract_normal_captcha("poze/normal_crop.png")
    text = read_text(path)
    print(f"Text citit: {text}")
    agent.submit_answer(text)


def solve_recaptcha_v2(agent):
    agent.open_recaptcha_grid()

    incercare = 0
    sarite = 0
    poze_noi = False
    while incercare < 12 and sarite < 5:
        if agent.recaptcha_solved():
            break
        if not agent.recaptcha_grid_visible():
            print("Nu a apărut grila, mă opresc.")
            break

        size = 3
        if agent.recaptcha_tile_count() == 16:
            size = 4

        grid_path, obiect = agent.extract_recaptcha_grid("poze/grid_crop.png")
        print(f"Grilă {size}x{size}, obiect cerut '{obiect}'")

        grid_img = cv2.imread(grid_path)
        model_antrenat = False
        positions = solve_site_grid(grid_img, obiect, size)
        if size == 3 and find_object(obiect) is not None:
            if positions is None:
                # Detectorul nu stie obiectul (crosswalks, bridge, chimney): alege modelul antrenat de noi
                positions = complete_positions(grid_img, obiect, [])
                model_antrenat = True
                print(f"Modelul antrenat pe grile a ales: {positions}")
            elif len(positions) < 3 and not poze_noi:
                # O grila noua are de obicei cel putin 3 patrate corecte:
                # pe cele ratate de detector le alege modelul antrenat de noi
                positions = complete_positions(grid_img, obiect, positions)
                print(f"Detectorul plus modelul antrenat: {positions}")
        if positions is None:
            # Obiect pe care nu il stie niciunul: il cautam dupa text, cu modelul de grounding
            positions = solve_grounding_grid(grid_img, obiect, size)
            print(f"Modelul de grounding a ales: {positions}")
        poze_noi = False
        if positions is None or (size == 3 and len(positions) == 0):
            # Nu avem ce alege: cerem alta grila, fara sa pierdem o incercare
            print("Nu am ce alege aici, cer altă grilă.")
            sarite = sarite + 1
            agent.reload_recaptcha()
            continue
        incercare = incercare + 1
        print(f"Încercarea {incercare}, poziții alese: {positions}")

        agent.click_recaptcha_tiles(positions)

        # La grilele "click verify once there are none left", in locul patratelor apasate apar
        # poze noi. Le asteptam si alegem si din ele, pana nu mai apare obiectul. Abia apoi VERIFY
        if size == 3 and agent.recaptcha_new_images():
            noi = positions
            for runda in range(6):
                agent.wait_recaptcha_new_tiles()
                grid_path, obiect = agent.extract_recaptcha_grid("poze/grid_crop.png")
                grid_img = cv2.imread(grid_path)
                gasite = solve_site_grid(grid_img, obiect, 3)
                if gasite is None:
                    gasite = solve_grounding_grid(grid_img, obiect, 3)
                # Ne uitam doar la patratele in care tocmai a aparut alta poza
                ramase = []
                for i in gasite:
                    if i in noi:
                        ramase.append(i)
                noi = ramase
                if len(noi) == 0:
                    break
                print(f"Poze noi cu obiectul, mai aleg: {noi}")
                agent.click_recaptcha_tiles(noi)

        agent.click_recaptcha_verify()

        if not agent.recaptcha_solved() and agent.recaptcha_grid_visible():
            if model_antrenat or agent.recaptcha_selection_error():
                # Au ramas patrate bifate gresit sau a ales modelul nostru: cerem alta grila
                agent.reload_recaptcha()
            elif agent.recaptcha_check_new_images():
                # Google cere si pozele nou aparute: le lasam sa apara si alegem iar pe aceeasi grila
                agent.page.wait_for_timeout(4000)
                poze_noi = True

    if agent.recaptcha_solved():
        agent.click_check()


def solve_mt_captcha(agent):
    for incercare in range(1, 9):
        path = agent.extract_mt_captcha("poze/mt_crop.png")
        text = read_text(path)
        print(f"Încercarea {incercare}: text citit {text}")
        # Textul are doar litere, cel putin 4. Altfel sigur e citit gresit si cerem alta poza
        if len(text) < 4 or not text.isalpha():
            agent.reload_mt_captcha()
            continue
        agent.type_mt_answer(text)
        if agent.mt_solved():
            break
        agent.reload_mt_captcha()

    if agent.mt_solved():
        agent.click_check()


def solve_rotate_captcha(agent):
    # O singura poza: incercam toate unghiurile la noi, nu pe site
    path = agent.extract_rotate_captcha("poze/rotate_crop.png")
    best_step = best_rotation(path)

    # Mergem pe drumul mai scurt: la stanga sau, daca e peste jumatate de cerc, la dreapta
    total = 360 // ROTATE_STEP
    if best_step <= total // 2:
        print(f"Rotiri la stânga: {best_step}")
        agent.rotate_step("left", best_step)
    else:
        print(f"Rotiri la dreapta: {total - best_step}")
        agent.rotate_step("right", total - best_step)
    agent.click_check()


def solve_click_captcha(agent):
    path = agent.extract_click_captcha("poze/click_crop.png")
    points = solve_click(path)
    print(f"Puncte alese: {points}")
    for point in points:
        agent.click_on_captcha_image(point[0], point[1])
    agent.click_check()


def solve_checkbox(agent):
    agent.click_turnstile()
    agent.click_check()


def solve_press_check(agent):
    agent.click_check()


SOLVERS = {
    "answer_question": solve_text_captcha,
    "read_text_image": solve_normal_captcha,
    "image_grid": solve_recaptcha_v2,
    "mt_text": solve_mt_captcha,
    "rotate_image": solve_rotate_captcha,
    "click_icons": solve_click_captcha,
    "checkbox": solve_checkbox,
    "press_check": solve_press_check,
}


def make_tool(agent, tool_name):
    # Impacheteaza o functie de rezolvare ca unealta LangChain, cu nume si descriere
    def run():
        SOLVERS[tool_name](agent)
        return "done"
    return StructuredTool.from_function(func=run, name=tool_name, description=TOOLS[tool_name])


def make_tools(agent):
    # Toate uneltele agentului, dupa nume
    tools = {}
    for tool_name in TOOLS:
        tools[tool_name] = make_tool(agent, tool_name)
    return tools


def pick_tool(name, description, tools):
    try:
        return choose_tool(name, description, list(tools.values()))
    except Exception as e:
        # Modelul de limbaj nu a raspuns: alegem dupa numele paginii, ca sa nu pice tot
        print(f"[{name}] Orchestratorul nu a răspuns ({e}), aleg după nume.")
        return FALLBACK_TOOLS[name]


def run_all(agent, demo_links):
    # Trece o data prin toate tipurile de captcha si intoarce ce s-a intamplat la fiecare
    results = []
    tools = make_tools(agent)
    for name in demo_links:
        start = time.time()
        passed = False
        tool = None
        incercari = 0
        # Daca nu trecem din prima, reincarcam pagina si mai incercam
        while incercari < MAX_TRIES and not passed:
            incercari = incercari + 1
            try:
                agent.open(demo_links[name], wait_ms=6000)
                if tool is None:
                    tool = pick_tool(name, agent.page_description(), tools)
                    print(f"[{name}] Orchestratorul a ales unealta: {tool}")
                tools[tool].invoke({})
                passed = agent.is_passed()
                print(f"[{name}] Încercarea {incercari}, PASS?: {passed}")
            except Exception as e:
                print(f"[{name}] Încercarea {incercari}, eroare:", e)
        results.append([name, tool, passed, incercari, time.time() - start])
    return results


def main():
    # python main.py      -> o singura rulare
    # python main.py 10   -> 10 rulari la rand, ca sa vedem rata de succes pe fiecare tip
    runs = 1
    if len(sys.argv) > 1:
        runs = int(sys.argv[1])

    start_ollama()
    all_results = []
    agent = BrowserAgent(headless=False)
    try:
        agent.open("https://2captcha.com/demo/", wait_ms=2000)
        demo_links = agent.find_demo_links()
        print(f"Am găsit {len(demo_links)} linkuri.")

        for run in range(1, runs + 1):
            if runs > 1:
                print()
                print(f"===== Rularea {run} din {runs} =====")
            all_results.append(run_all(agent, demo_links))
    finally:
        agent.close()

    if len(all_results) == 0:
        return

    # Tabelul de la final: de cate ori a trecut fiecare tip, din cate incercari si in cat timp
    print()
    print("Rezultate:")
    total_trecute = 0
    total = 0
    for k in range(len(all_results[0])):
        name = all_results[0][k][0]
        tool = all_results[0][k][1]
        trecute = 0
        incercari = 0
        secunde = 0
        for results in all_results:
            if results[k][2]:
                trecute = trecute + 1
            incercari = incercari + results[k][3]
            secunde = secunde + results[k][4]
        n = len(all_results)
        total_trecute = total_trecute + trecute
        total = total + n
        print(f"  {name:22} trecute: {trecute}/{n}  unealta: {str(tool):16} "
              f"încercări în medie: {incercari / n:.1f}  timp mediu: {secunde / n:.0f}s")
    print(f"Total: {total_trecute} din {total}")


if __name__ == "__main__":
    main()
