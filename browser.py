from playwright.sync_api import sync_playwright

from solver import find_button

# Lista cu cele 8 tipuri de CAPTCHA pe care le cautam pe site
TARGET_CAPTCHAS = [
    "Normal Captcha",
    "Click Captcha",
    "Rotate Captcha",
    "Text Captcha",
    "CloudFlare Turnstile",
    "ReCaptcha V2",
    "ReCaptcha V3",
    "MT Captcha",
]


class BrowserAgent:
    def __init__(self, headless=False):
        # Pornim Playwright (motorul care controleaza browserul in locul nostru)
        self.pw = sync_playwright().start()

        # Deschidem Chrome (headless=False inseamna ca vedem fereastra pe ecran)
        self.browser = self.pw.chromium.launch(
            headless=headless,
            args=["--force-device-scale-factor=1"]
        )

        # Deschidem un tab nou cu dimensiunea 1280x800 pixeli
        self.page = self.browser.new_page(viewport={"width": 1280, "height": 800})

    def open(self, url, wait_ms=3000):
        # Intram pe adresa web si asteptam sa se incarce continutul
        self.page.goto(url, wait_until="domcontentloaded")
        self.page.wait_for_timeout(wait_ms)

    def screenshot(self, path="poze/current.png"):
        # Facem o poza la tot ecranul din browser
        self.page.screenshot(path=path)
        return path

    def click(self, x, y):
        # Dam click cu mouse-ul exact la coordonatele (x, y) si asteptam putin
        self.page.mouse.click(x, y)
        self.page.wait_for_timeout(800)

    def type_text(self, text):
        # Scriem textul litera cu litera, ca un om (50 ms intre taste)
        self.page.keyboard.type(text, delay=50)

    def find_demo_links(self):
        # Cautam toate linkurile (etichetele <a>) din pagina
        found = {}
        all_links = self.page.locator("a[href]").all()

        for link in all_links:
            text = link.inner_text().strip()
            href = link.get_attribute("href")
            if not href:
                continue

            # Scoatem spatiile si facem totul cu litere mici ca sa comparam usor
            clean_text = text.replace(" ", "").lower()

            for name in TARGET_CAPTCHAS:
                clean_name = name.replace(" ", "").lower()
                if clean_name in clean_text and name not in found:
                    # Daca linkul e relativ (incepe cu /), ii punem site-ul in fata
                    if href.startswith("/"):
                        href = "https://2captcha.com" + href
                    found[name] = href

        return found


    def extract_normal_captcha(self, out_path="poze/normal_crop.png"):
        # Gasim prima poza din formular, asteptam sa apara si ii facem screenshot
        img = self.page.locator("form img").first
        img.wait_for(state="visible", timeout=5000)
        img.screenshot(path=out_path)
        return out_path

    def extract_text_question(self):
        # Citim textul intrebarii (ex: "If tomorrow is Saturday...")
        label = self.page.locator("label[for*='captcha' i], form label").first
        label.wait_for(state="visible", timeout=5000)
        return label.inner_text().strip()

    def extract_rotate_captcha(self, out_path="poze/rotate_crop.png"):
        # Facem poza imaginii care trebuie rotita
        img = self.page.locator("form img, [class*='rotate' i] img").first
        img.wait_for(state="visible", timeout=5000)
        img.screenshot(path=out_path)
        return out_path

    def extract_click_captcha(self, out_path="poze/click_crop.png"):
        # Facem poza imaginii pe care trebuie sa dam click
        box = self.page.locator("form img").first
        box.wait_for(state="visible", timeout=5000)
        box.screenshot(path=out_path)
        return out_path


    def open_recaptcha_grid(self):
        # Daca e deja rezolvat sau grila e deja pe ecran, nu mai apasam nimic
        if self.recaptcha_solved() or self.recaptcha_grid_visible():
            return

        # Intram in mini-pagina (iframe) unde sta casuta "I'm not a robot" si dam click
        anchor_frame = self.page.frame_locator("iframe[title='reCAPTCHA']")
        anchor_frame.locator("#recaptcha-anchor").click()
        self.page.wait_for_timeout(3000)

    def recaptcha_solved(self):
        # Verificam daca casuta are bifa verde (aria-checked == "true")
        anchor_frame = self.page.frame_locator("iframe[title='reCAPTCHA']")
        checked = anchor_frame.locator("#recaptcha-anchor").get_attribute("aria-checked")
        return checked == "true"

    def recaptcha_grid_visible(self):
        # Verificam daca fereastra cu patratele 3x3 este vizibila pe ecran
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        try:
            return challenge_frame.locator("td.rc-imageselect-tile").first.is_visible()
        except Exception:
            return False

    def recaptcha_tile_count(self):
        # Numaram cate patrate sunt in grila (9 pentru 3x3, 16 pentru 4x4)
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        return challenge_frame.locator("td.rc-imageselect-tile").count()

    def reload_recaptcha(self):
        # Apasam butonul de refresh (sageata rotunda) ca sa primim alta grila
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        challenge_frame.locator("#recaptcha-reload-button").click()
        self.page.wait_for_timeout(2500)

    def extract_recaptcha_grid(self, out_path="poze/grid_crop.png"):
        # Citim ce obiect ne cere Google (ex: "bus", "car") si salvam poza grilei
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        selector_text = ".rc-imageselect-desc strong, .rc-imageselect-desc-no-canonical strong"
        obiect = challenge_frame.locator(selector_text).first.inner_text().strip()

        grid = challenge_frame.locator("table.rc-imageselect-table-33, table").first
        grid.wait_for(state="visible", timeout=5000)
        grid.screenshot(path=out_path)
        return out_path, obiect

    def click_recaptcha_tiles(self, positions):
        # Dam click pe fiecare patrat ales de AI (ex: [0, 4, 7])
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        tiles = challenge_frame.locator("td.rc-imageselect-tile")

        for pos in positions:
            tiles.nth(pos).click()
            self.page.wait_for_timeout(400)

    def wait_recaptcha_new_tiles(self):
        # Un patrat apasat ramane marcat pana cand poza noua din el s-a incarcat de tot
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        pending = challenge_frame.locator("td.rc-imageselect-dynamic-selected")
        for i in range(30):
            if pending.count() == 0:
                break
            self.page.wait_for_timeout(500)

        # Poza noua apare treptat, din alb. Asteptam pana cand doua capturi la rand
        # ies la fel, altfel modelele ar primi poze pe jumatate sterse
        grid = challenge_frame.locator("table.rc-imageselect-table-33, table").first
        before = grid.screenshot()
        for i in range(20):
            self.page.wait_for_timeout(700)
            now = grid.screenshot()
            if now == before:
                break
            before = now

    def click_recaptcha_verify(self):
        # Apasam butonul de sub grila: VERIFY, NEXT sau SKIP
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        challenge_frame.locator("#recaptcha-verify-button").click()
        self.page.wait_for_timeout(2000)

    def recaptcha_selection_error(self):
        # Mesajul rosu "Please select all matching images": patratele raman bifate gresit
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        more = challenge_frame.locator(".rc-imageselect-error-select-more").first.is_visible()
        nothing = challenge_frame.locator(".rc-imageselect-error-select-something").first.is_visible()
        return more or nothing

    def recaptcha_check_new_images(self):
        # Mesajul rosu "Please also check the new images": mai e de ales din pozele nou aparute
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        return challenge_frame.locator(".rc-imageselect-error-dynamic-more").first.is_visible()

    def recaptcha_new_images(self):
        # La unele grile, in locul patratelor apasate apar poze noi
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        try:
            text = challenge_frame.locator(".rc-imageselect-instructions").first.inner_text(timeout=3000)
            return "none left" in text.lower()
        except Exception:
            # Fereastra cu grila a disparut intre timp
            return False


    def extract_mt_captcha(self, out_path="poze/mt_crop.png"):
        # Facem poza textului din fereastra MTCaptcha
        frame = self.page.frame_locator("iframe[src*='mtcaptcha.com']")
        frame.locator("#mtcap-image-1").screenshot(path=out_path)
        return out_path

    def type_mt_answer(self, text):
        # Scriem textul litera cu litera, altfel MTCaptcha nu il verifica
        frame = self.page.frame_locator("iframe[src*='mtcaptcha.com']")
        frame.locator("#mtcap-inputtext-1").click()
        frame.locator("#mtcap-inputtext-1").fill("")
        self.page.keyboard.type(text, delay=120)
        self.page.wait_for_timeout(4000)

    def mt_solved(self):
        # Cand textul e corect, MTCaptcha pune un cod intr-un camp ascuns din pagina
        try:
            token = self.page.locator("input.mtcaptcha-verifiedtoken").first.input_value(timeout=3000)
            return token != ""
        except Exception:
            # Campul ascuns nu e inca in pagina
            return False

    def reload_mt_captcha(self):
        # Cerem alta poza cu text
        frame = self.page.frame_locator("iframe[src*='mtcaptcha.com']")
        frame.locator("#mtcap-statusbutton-1").click()
        self.page.wait_for_timeout(3000)


    def click_turnstile(self):
        # Dam click pe casuta "Verify you are human" din widgetul Cloudflare
        box = self.page.locator("#cf-turnstile").bounding_box()
        # Daca widgetul nu s-a incarcat, box e None si nu avem pe ce da click
        if box:
            self.click(box["x"] + 30, box["y"] + box["height"] / 2)
            self.page.wait_for_timeout(5000)


    def submit_answer(self, answer_text):
        # Scriem raspunsul in casuta de text si apasam butonul Check
        inp = self.page.locator("input[placeholder*='answer' i], input[type='text']").first
        inp.fill(answer_text)
        self.click_check()

    def click_check(self):
        # Cautam butonul "Check" in captura paginii, cu modelul de visual grounding
        path = self.screenshot("poze/page.png")
        point = find_button(path, "Check")
        if point is not None:
            print(f"Butonul Check gasit in captura la ({point[0]:.0f}, {point[1]:.0f})")
            self.page.mouse.click(point[0], point[1])
        else:
            # Nu se vede in captura (de exemplu e mai jos in pagina): il luam din codul paginii
            print("Butonul Check nu se vede in captura, il caut in pagina")
            self.page.locator("button:has-text('Check')").first.click(timeout=5000)
        self.page.wait_for_timeout(2000)

    def rotate_step(self, direction="right", times=1):
        # Apasam butonul de rotire dreapta (0) sau stanga (1) de cate ori trebuie
        buttons = self.page.locator("form button").all()
        if direction == "right":
            idx = 0
        else:
            idx = 1

        if len(buttons) > idx:
            for _ in range(times):
                buttons[idx].click()
                self.page.wait_for_timeout(400)

    def click_on_captcha_image(self, rel_x, rel_y):
        # Calculam pozitia reala pe ecran pornind de la coltul pozei + (rel_x, rel_y)
        img = self.page.locator("form img").first
        box = img.bounding_box()
        if box:
            real_x = box["x"] + rel_x
            real_y = box["y"] + rel_y
            self.click(real_x, real_y)


    def page_description(self):
        # Citim titlul si primul paragraf, ca orchestratorul sa stie ce fel de pagina e
        title = self.page.locator("h1").first.inner_text()
        text = self.page.locator("h1 ~ p, main p").first.inner_text()
        return title + ". " + text

    def is_passed(self):
        # Verificam daca pe pagina apare mesajul ca am trecut CAPTCHA-ul
        text = self.page.locator("body").inner_text().lower()
        return "captcha is passed successfully" in text

    def close(self):
        # Inchidem browserul si oprim Playwright
        self.browser.close()
        self.pw.stop()