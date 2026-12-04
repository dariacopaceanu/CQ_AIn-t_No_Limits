import cv2
from browser import BrowserAgent, solve_day_question
from solver import solve_grid, solve_site_grid, solve_click, read_text, upright_score


def main():
    agent = BrowserAgent(headless=False)
    try:
        agent.open("https://2captcha.com/demo/", wait_ms=2000)
        demo_links = agent.find_demo_links()
        print(f"Am găsit {len(demo_links)} linkuri.")

        # 1. Text Captcha
        if "Text Captcha" in demo_links:
            try:
                agent.open(demo_links["Text Captcha"])
                q = agent.extract_text_question()
                ans = solve_day_question(q)
                agent.submit_answer(ans)
                print(f"[Text Captcha] Intrebare: {q} -> Raspuns: {ans} | PASS?: {agent.is_passed()}")
            except Exception as e:
                print("[Text Captcha] Eroare:", e)

        # 2. Normal Captcha
        if "Normal Captcha" in demo_links:
            try:
                agent.open(demo_links["Normal Captcha"])
                path = agent.extract_normal_captcha("poze/normal_crop.png")
                text = read_text(path)
                agent.submit_answer(text)
                print(f"[Normal Captcha] Text citit: {text} | PASS?: {agent.is_passed()}")
            except Exception as e:
                print("[Normal Captcha] Eroare:", e)

        # 3. ReCaptcha V2 (integrat cu solver.py)
        if "ReCaptcha V2" in demo_links:
            try:
                agent.open(demo_links["ReCaptcha V2"], wait_ms=4000)
                agent.open_recaptcha_grid()

                for incercare in range(1, 7):
                    if agent.recaptcha_solved():
                        break
                    if not agent.recaptcha_grid_visible():
                        print("[ReCaptcha V2] Nu a apărut grila, mă opresc.")
                        break

                    size = 3
                    if agent.recaptcha_tile_count() == 16:
                        size = 4

                    grid_path, obiect = agent.extract_recaptcha_grid("poze/grid_crop.png")
                    print(f"[ReCaptcha V2] Încercarea {incercare}: grilă {size}x{size}, obiect cerut '{obiect}'")

                    grid_img = cv2.imread(grid_path)
                    positions = solve_site_grid(grid_img, obiect, size)
                    if positions is None and size == 3:
                        positions = solve_grid(grid_img, obiect)
                    if positions is None:
                        agent.reload_recaptcha()
                        continue
                    print(f"[ReCaptcha V2] Poziții alese: {positions}")

                    agent.click_recaptcha_tiles(positions)

                    if size == 3 and agent.recaptcha_new_images():
                        for runda in range(5):
                            agent.page.wait_for_timeout(4000)
                            grid_path, obiect = agent.extract_recaptcha_grid("poze/grid_crop.png")
                            positions = solve_site_grid(cv2.imread(grid_path), obiect, 3)
                            if not positions:
                                break
                            print(f"[ReCaptcha V2] Poze noi, mai aleg: {positions}")
                            agent.click_recaptcha_tiles(positions)

                    agent.click_recaptcha_verify()
                    if not agent.recaptcha_solved() and agent.recaptcha_grid_visible():
                        agent.reload_recaptcha()

                if agent.recaptcha_solved():
                    agent.click_check()
                print("[ReCaptcha V2] PASS?:", agent.is_passed())
            except Exception as e:
                print("[ReCaptcha V2] Eroare (posibil bifa a trecut direct fără grilă):", e)

        # 4. MT Captcha
        if "MT Captcha" in demo_links:
            try:
                agent.open(demo_links["MT Captcha"], wait_ms=6000)
                for incercare in range(1, 4):
                    path = agent.extract_mt_captcha("poze/mt_crop.png")
                    text = read_text(path)
                    print(f"[MT Captcha] Încercarea {incercare}: text citit {text}")
                    agent.type_mt_answer(text)
                    if agent.mt_solved():
                        break
                    agent.reload_mt_captcha()

                if agent.mt_solved():
                    agent.click_check()
                print("[MT Captcha] PASS?:", agent.is_passed())
            except Exception as e:
                print("[MT Captcha] Eroare:", e)

        # 5. ReCaptcha V3
        if "ReCaptcha V3" in demo_links:
            try:
                agent.open(demo_links["ReCaptcha V3"], wait_ms=4000)
                agent.click_check()
                print("[ReCaptcha V3] PASS?:", agent.is_passed())
            except Exception as e:
                print("[ReCaptcha V3] Eroare:", e)

        # 6. CloudFlare Turnstile
        if "CloudFlare Turnstile" in demo_links:
            try:
                agent.open(demo_links["CloudFlare Turnstile"], wait_ms=6000)
                agent.click_turnstile()
                agent.click_check()
                print("[CloudFlare Turnstile] PASS?:", agent.is_passed())
            except Exception as e:
                print("[CloudFlare Turnstile] Eroare:", e)

        # 7. Rotate Captcha
        if "Rotate Captcha" in demo_links:
            try:
                agent.open(demo_links["Rotate Captcha"], wait_ms=4000)
                best_step = 0
                best_score = 0
                for step in range(24):
                    path = agent.extract_rotate_captcha("poze/rotate_crop.png")
                    score = upright_score(path)
                    if score > best_score:
                        best_score = score
                        best_step = step
                    agent.rotate_step("left", 1)

                agent.rotate_step("left", best_step)
                agent.click_check()
                print(f"[Rotate Captcha] Rotiri: {best_step} | PASS?: {agent.is_passed()}")
            except Exception as e:
                print("[Rotate Captcha] Eroare:", e)

        # 8. Click Captcha
        if "Click Captcha" in demo_links:
            try:
                agent.open(demo_links["Click Captcha"], wait_ms=4000)
                path = agent.extract_click_captcha("poze/click_crop.png")
                points = solve_click(path)
                print(f"[Click Captcha] Puncte alese: {points}")
                for point in points:
                    agent.click_on_captcha_image(point[0], point[1])
                agent.click_check()
                print("[Click Captcha] PASS?:", agent.is_passed())
            except Exception as e:
                print("[Click Captcha] Eroare:", e)

    finally:
        agent.close()


if __name__ == "__main__":
    main()