import cv2
from browser import BrowserAgent
from solver import answer_question, choose_tool, solve_grid, solve_site_grid, solve_click, read_text, upright_score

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
    while incercare < 8 and sarite < 5:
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
        if positions is None and size == 3:
            # Detectorul nu stie obiectul, alege modelul antrenat de noi
            positions = solve_grid(grid_img, obiect)
            model_antrenat = True
            print(f"Modelul antrenat pe grile a ales: {positions}")
        if positions is None or (size == 3 and len(positions) == 0):
            # Nu avem ce alege: cerem alta grila, fara sa pierdem o incercare
            print("Nu am ce alege aici, cer altă grilă.")
            sarite = sarite + 1
            agent.reload_recaptcha()
            continue
        incercare = incercare + 1
        print(f"Încercarea {incercare}, poziții alese: {positions}")

        agent.click_recaptcha_tiles(positions)

        if size == 3 and agent.recaptcha_new_images():
            for runda in range(5):
                # Pozele noi apar treptat, in vreo 6 secunde
                agent.page.wait_for_timeout(7000)
                grid_path, obiect = agent.extract_recaptcha_grid("poze/grid_crop.png")
                positions = solve_site_grid(cv2.imread(grid_path), obiect, 3)
                if not positions:
                    break
                print(f"Poze noi, mai aleg: {positions}")
                agent.click_recaptcha_tiles(positions)

        agent.click_recaptcha_verify()
        # Dupa NEXT sau cand mai apar poze noi mergem mai departe pe aceeasi grila.
        # Cerem alta doar daca au ramas patrate bifate gresit sau a ales modelul nostru,
        # care alege mereu 3 patrate si nu are ce schimba la a doua incercare
        if not agent.recaptcha_solved() and agent.recaptcha_grid_visible():
            if model_antrenat or agent.recaptcha_selection_error():
                agent.reload_recaptcha()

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
    best_step = 0
    best_score = 0
    for step in range(24):
        path = agent.extract_rotate_captcha("poze/rotate_crop.png")
        score = upright_score(path)
        if score > best_score:
            best_score = score
            best_step = step
        agent.rotate_step("left", 1)

    print(f"Rotiri: {best_step}")
    agent.rotate_step("left", best_step)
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


def main():
    agent = BrowserAgent(headless=False)
    try:
        agent.open("https://2captcha.com/demo/", wait_ms=2000)
        demo_links = agent.find_demo_links()
        print(f"Am găsit {len(demo_links)} linkuri.")

        for name in demo_links:
            try:
                agent.open(demo_links[name], wait_ms=6000)
                description = agent.page_description()
                tool = choose_tool(name, description, TOOLS)
                print(f"[{name}] Orchestratorul a ales unealta: {tool}")
                SOLVERS[tool](agent)
                print(f"[{name}] PASS?: {agent.is_passed()}")
            except Exception as e:
                print(f"[{name}] Eroare:", e)

    finally:
        agent.close()


if __name__ == "__main__":
    main()
