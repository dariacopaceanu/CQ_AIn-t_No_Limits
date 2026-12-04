import cv2
from browser import BrowserAgent, solve_day_question
from solve import solve_grid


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

        # 2. ReCaptcha V2 (integrat cu solve.py + denoise.py)
        if "ReCaptcha V2" in demo_links:
            try:
                agent.open(demo_links["ReCaptcha V2"], wait_ms=4000)
                agent.open_recaptcha_grid()
                grid_path, obiect = agent.extract_recaptcha_grid("grid_crop.png")
                print(f"[ReCaptcha V2] Obiect cerut: '{obiect}', grilă salvată în {grid_path}")

                grid_img = cv2.imread(grid_path)
                positions = solve_grid(grid_img, obiect)
                print(f"[ReCaptcha V2] Poziții alese de solve_grid: {positions}")

                if positions:
                    agent.click_recaptcha_tiles(positions)
                    agent.click_check()
                    print("[ReCaptcha V2] PASS?:", agent.is_passed())
            except Exception as e:
                print("[ReCaptcha V2] Eroare (posibil bifa a trecut direct fără grilă):", e)

    finally:
        agent.close()


if __name__ == "__main__":
    main()