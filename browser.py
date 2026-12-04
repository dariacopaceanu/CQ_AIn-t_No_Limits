from playwright.sync_api import sync_playwright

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

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


class BrowserAgent:
    def __init__(self, headless=False):
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(headless=headless, args=["--force-device-scale-factor=1"])
        self.page = self.browser.new_page(viewport={"width": 1280, "height": 800})

    # ================= NAVIGARE & ACȚIUNI DE BAZĂ =================
    def open(self, url, wait_ms=3000):
        self.page.goto(url, wait_until="domcontentloaded")
        self.page.wait_for_timeout(wait_ms)

    def screenshot(self, path="poze/current.png"):
        self.page.screenshot(path=path)
        return path

    def click(self, x, y):
        self.page.mouse.click(x, y)
        self.page.wait_for_timeout(800)

    def type_text(self, text):
        self.page.keyboard.type(text, delay=50)

    def find_demo_links(self):
        """Caută dinamic toate cele 8 linkuri din pagina 2captcha.com/demo/."""
        links = self.page.eval_on_selector_all(
            "a[href]",
            "els => els.map(e => ({text: (e.innerText || '').trim(), href: e.href}))"
        )
        found = {}
        for item in links:
            clean_text = item["text"].replace(" ", "").lower()
            for name in TARGET_CAPTCHAS:
                if name.replace(" ", "").lower() in clean_text and name not in found:
                    found[name] = item["href"]
        return found

    # ================= EXTRAGERE CAPTCHA =================
    def extract_normal_captcha(self, out_path="poze/normal_crop.png"):
        img = self.page.locator("form img").first
        img.wait_for(state="visible", timeout=5000)
        img.screenshot(path=out_path)
        return out_path

    def extract_text_question(self):
        label = self.page.locator("label[for*='captcha' i], form label").first
        label.wait_for(state="visible", timeout=5000)
        return label.inner_text().strip()

    def extract_rotate_captcha(self, out_path="poze/rotate_crop.png"):
        img = self.page.locator("form img, [class*='rotate' i] img").first
        img.wait_for(state="visible", timeout=5000)
        img.screenshot(path=out_path)
        return out_path

    def extract_click_captcha(self, out_path="poze/click_crop.png"):
        box = self.page.locator("form img").first
        box.wait_for(state="visible", timeout=5000)
        box.screenshot(path=out_path)
        return out_path

    # ================= RECAPTCHA V2 (GRILĂ 3x3) =================
    def open_recaptcha_grid(self):
        """Dă click pe bifa 'I'm not a robot' ca să deschidă grila 3x3."""
        if self.recaptcha_solved() or self.recaptcha_grid_visible():
            return
        anchor_frame = self.page.frame_locator("iframe[title='reCAPTCHA']")
        anchor_frame.locator("#recaptcha-anchor").click()
        self.page.wait_for_timeout(3000)

    def recaptcha_solved(self):
        anchor_frame = self.page.frame_locator("iframe[title='reCAPTCHA']")
        checked = anchor_frame.locator("#recaptcha-anchor").get_attribute("aria-checked")
        return checked == "true"

    def recaptcha_grid_visible(self):
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        try:
            return challenge_frame.locator("td.rc-imageselect-tile").first.is_visible()
        except Exception:
            return False

    def recaptcha_tile_count(self):
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        return challenge_frame.locator("td.rc-imageselect-tile").count()

    def reload_recaptcha(self):
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        challenge_frame.locator("#recaptcha-reload-button").click()
        self.page.wait_for_timeout(2500)

    def extract_recaptcha_grid(self, out_path="poze/grid_crop.png"):
        """
        Extrage numele obiectului cerut (ex. 'car', 'traffic lights')
        și salvează poza grilei 3x3 în out_path.
        """
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        obiect = challenge_frame.locator(".rc-imageselect-desc strong, .rc-imageselect-desc-no-canonical strong").first.inner_text().strip()
        grid = challenge_frame.locator("table.rc-imageselect-table-33, table").first
        grid.wait_for(state="visible", timeout=5000)
        grid.screenshot(path=out_path)
        return out_path, obiect

    def click_recaptcha_tiles(self, positions):
        """
        Primește lista de poziții [0..8] de la solve_grid(),
        dă click pe pătratele respective și apasă Verify.
        """
        challenge_frame = self.page.frame_locator("iframe[src*='bframe']")
        tiles = challenge_frame.locator("td.rc-imageselect-tile")
        for pos in positions:
            tiles.nth(pos).click()
            self.page.wait_for_timeout(400)
        challenge_frame.locator("#recaptcha-verify-button").click()
        self.page.wait_for_timeout(2000)

    # ================= INTERACȚIUNE & REZOLVARE =================
    def submit_answer(self, answer_text):
        inp = self.page.locator("input[placeholder*='answer' i], input[type='text']").first
        inp.fill(answer_text)
        self.click_check()

    def click_check(self):
        self.page.locator("button:has-text('Check')").first.click(timeout=5000)
        self.page.wait_for_timeout(2000)

    def rotate_step(self, direction="right", times=1):
        buttons = self.page.locator("form button").all()
        idx = 0 if direction == "left" else 1
        if len(buttons) > idx:
            for _ in range(times):
                buttons[idx].click()
                self.page.wait_for_timeout(400)

    def click_on_captcha_image(self, rel_x, rel_y):
        img = self.page.locator("form img").first
        box = img.bounding_box()
        if box:
            self.click(box["x"] + rel_x, box["y"] + rel_y)

    # ================= VERIFICARE REZULTAT =================
    def is_passed(self):
        text = self.page.locator("body").inner_text().lower()
        return "captcha is passed successfully" in text

    def close(self):
        self.browser.close()
        self.pw.stop()


def solve_day_question(question):
    q = question.lower()
    for i, day in enumerate(DAYS):
        if day in q:
            if "tomorrow" in q:
                return DAYS[(i - 1) % 7].capitalize()
            if "yesterday" in q:
                return DAYS[(i + 1) % 7].capitalize()
    return "Friday"