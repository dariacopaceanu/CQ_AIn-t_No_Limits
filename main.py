import cv2
from browser import BrowserAgent, solve_day_question
from solver import solve_grid, read_text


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

                for incercare in range(1, 4):
                    if agent.recaptcha_solved():
                        break
                    if not agent.recaptcha_grid_visible():
                        print("[ReCaptcha V2] Nu a apărut grila, mă opresc.")
                        break
                    if agent.recaptcha_tile_count() != 9:
                        print(f"[ReCaptcha V2] Încercarea {incercare}: grila nu e 3x3, cer alta.")
                        agent.reload_recaptcha()
                        continue

                    grid_path, obiect = agent.extract_recaptcha_grid("poze/grid_crop.png")
                    print(f"[ReCaptcha V2] Încercarea {incercare}: obiect cerut '{obiect}'")

                    grid_img = cv2.imread(grid_path)
                    positions = solve_grid(grid_img, obiect)
                    print(f"[ReCaptcha V2] Poziții alese de solve_grid: {positions}")

                    if not positions:
                        agent.reload_recaptcha()
                        continue
                    agent.click_recaptcha_tiles(positions)
                    if not agent.recaptcha_solved() and agent.recaptcha_grid_visible():
                        agent.reload_recaptcha()

                if agent.recaptcha_solved():
                    agent.click_check()
                print("[ReCaptcha V2] PASS?:", agent.is_passed())
            except Exception as e:
                print("[ReCaptcha V2] Eroare (posibil bifa a trecut direct fără grilă):", e)

    finally:
        agent.close()


if __name__ == "__main__":
    main()