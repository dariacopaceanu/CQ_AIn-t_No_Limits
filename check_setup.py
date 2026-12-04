"""Verifica daca totul e pregatit inainte de `python main.py`. Nu descarca si nu instaleaza nimic.

    python check_setup.py
"""
import importlib
import json
import os
import urllib.request

OK, BAD = "[OK]  ", "[LIPSA]"
problems = 0


def report(ok, text, fix=""):
    global problems
    print(f"{OK if ok else BAD} {text}" + ("" if ok else f"\n         -> {fix}"))
    problems += 0 if ok else 1


print("1) Pachete Python")
for mod, pip in [("playwright", "playwright"), ("cv2", "opencv-python"), ("numpy", "numpy"), ("PIL", "pillow"),
                 ("torch", "torch"), ("torchvision", "torchvision"), ("transformers", "transformers"),
                 ("ddddocr", "ddddocr"), ("requests", "requests"),
                 ("langchain_core", "langchain-core"), ("langchain_ollama", "langchain-ollama")]:
    try:
        importlib.import_module(mod)
        report(True, mod)
    except Exception as e:
        report(False, f"{mod} ({type(e).__name__})", f"pip install -r requirements.txt   (pachet: {pip})")

print("\n2) Modelul antrenat pe grile")
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "grid_model.pt")
if not os.path.exists(path):
    report(False, "models/grid_model.pt", "git pull pe branch-ul daria/solution (fisierul e in repo) sau copiaza-l de mana")
else:
    try:
        import torch
        ck = torch.load(path, map_location="cpu")
        report(True, f"models/grid_model.pt (arch={ck.get('arch', 'resnet18')}, {len(ck['classes'])} clase)")
    except Exception as e:
        report(False, f"models/grid_model.pt nu se incarca: {e}", "refa fisierul sau actualizeaza torch")

print("\n3) Ollama (orchestratorul si Text Captcha)")
try:
    with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as r:
        names = [m["name"] for m in json.load(r).get("models", [])]
    report(True, "Ollama raspunde")
    report(any(n.startswith("phi4-mini") for n in names), "modelul phi4-mini", "ollama pull phi4-mini")
except Exception:
    report(False, "Ollama nu raspunde pe localhost:11434", "porneste Ollama (aplicatia sau `ollama serve`)")

print("\n4) Browserul Playwright")
try:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        report(os.path.exists(p.chromium.executable_path), "Chromium pentru Playwright",
               "python -m playwright install chromium")
except Exception as e:
    report(False, f"Playwright ({type(e).__name__})", "pip install playwright && python -m playwright install chromium")

print("\n" + ("Totul e gata: python main.py" if not problems else f"{problems} lucruri de rezolvat inainte de main.py"))
