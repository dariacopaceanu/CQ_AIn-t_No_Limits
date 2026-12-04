# Agent care rezolvă CAPTCHA-urile de pe pagina demo 2captcha

Programul deschide https://2captcha.com/demo/, intră pe rând pe cele 8 pagini demo
și încearcă să treacă fiecare CAPTCHA, cu modele rulate local.

## Instalare

1. Pachetele Python:

       pip install -r requirements.txt

2. Browserul folosit de Playwright:

       python -m playwright install chromium

3. Ollama (https://ollama.com) și modelul de limbaj:

       ollama pull phi4-mini

   Dacă Ollama e instalat dar nu e pornit, `main.py` îl pornește singur.

4. Modelul antrenat pe grile nu e pe git. Se pune de mână în `models/grid_model.pt`
   sau se antrenează din nou (vezi mai jos).

Detectorul de obiecte, CLIP și Grounding DINO se descarcă singure la prima rulare.

## Rulare

    python main.py        o trecere prin toate cele 8 tipuri
    python main.py 10     10 treceri la rând, cu rata de succes pe fiecare tip

La final se afișează un tabel: de câte ori a trecut fiecare tip, din câte încercări și în cât timp.
Fiecare CAPTCHA are până la 3 încercări (`MAX_TRIES` din `main.py`).

## Cum funcționează

| Pas | Ce face | Unde |
|---|---|---|
| Acțiuni în browser | Playwright deschide paginile, face capturi, dă click și scrie | `browser.py` |
| Extragere | decupează din pagină poza captcha-ului (grilă, text, poza de rotit...) | `browser.py`, funcțiile `extract_*` |
| Orchestrator | modelul de limbaj `phi4-mini` (Ollama, prin LangChain) citește pagina și alege una din 8 unelte | `choose_tool` în `solver.py`, `TOOLS` în `main.py` |
| Agenți pe tipuri | câte o funcție pentru fiecare tip de captcha | `solve_*` în `main.py` |
| Visual grounding | Grounding DINO găsește în captură butonul Check și obiectele din grile după text | `ground`, `find_button`, `solve_grounding_grid` în `solver.py` |

Modelele folosite pe fiecare tip:

| Tip | Unealtă | Model |
|---|---|---|
| Text Captcha | `answer_question` | `phi4-mini` (Ollama) |
| Normal Captcha | `read_text_image` | `ddddocr` |
| MT Captcha | `mt_text` | `ddddocr` |
| ReCaptcha V2 | `image_grid` | Faster R-CNN, modelul antrenat de noi, Grounding DINO pentru obiectele necunoscute |
| Rotate Captcha | `rotate_image` | CLIP (poza e rotită local la toate unghiurile) |
| Click Captcha | `click_icons` | OpenCV + CLIP |
| CloudFlare Turnstile | `checkbox` | click pe widget |
| ReCaptcha V3 | `press_check` | doar butonul Check |

## Antrenarea modelului de grile

    python train_classifier.py data/labels.csv
    python train_classifier.py data/labels.csv convnext_tiny

Fișierul csv are câte o linie pentru fiecare grilă 3x3: `path`, `obiect`, `positives`
(pătratele corecte, de la 0 la 8, despărțite prin spațiu). Poate avea în schimb coloana
`instruction`, cu textul întreg al cerinței.

Scriptul salvează în `models/`:

- modelul cu cele mai multe grile corecte la validare (`grid_model.pt` sau `grid_convnext.pt`);
- curbele de învățare: `curbe_<arhitectura>.png` și `curbe_<arhitectura>.csv`
  (loss la antrenare și validare, grile corecte la validare, pe epoci).

Atenție: scriptul suprascrie modelul existent din `models/`.

Un model poate fi încercat pe o singură grilă cu:

    python solver.py grila.jpg "car"

## Fișiere

- `main.py` – orchestratorul, agenții pe tipuri și tabelul cu rezultate
- `browser.py` – tot ce ține de browser (Playwright)
- `solver.py` – modelele: grile, text, rotire, click, visual grounding, modelul de limbaj
- `common.py` – setul de date și funcțiile folosite la antrenare
- `train_classifier.py` – antrenarea modelului de grile și curbele de învățare
