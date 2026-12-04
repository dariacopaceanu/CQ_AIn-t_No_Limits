# Alege cele 3 patrate din grila pe care trebuie dat click

import random
import sys

import cv2

from denoise import denoise, split_grid

# Ordinea trebuie sa fie aceeasi cu cea din modelul antrenat
CLASSES = ["bicycle", "bridge", "bus", "car", "chimney", "fire hydrant",
           "motorcycle", "traffic light", "zebra crossing"]


def find_object(text):
    text = text.lower()
    if "crosswalk" in text:
        return "zebra crossing"
    for name in CLASSES:
        if name in text:
            return name
    return None


def predict(tile):
    # Model fals, pana e gata grid_model.pt: da 9 scoruri la intamplare, cate unul pentru fiecare obiect din CLASSES
    scores = []
    for i in range(len(CLASSES)):
        scores.append(random.random())
    return scores


def solve_grid(grid_img, obiect):
    name = find_object(obiect)
    if name is None:
        print("Nu cunosc obiectul:", obiect)
        return []
    target = CLASSES.index(name)

    if grid_img.shape[0] != 672 or grid_img.shape[1] != 672:
        grid_img = cv2.resize(grid_img, (672, 672), interpolation=cv2.INTER_AREA)

    scores = []
    for tile in split_grid(grid_img):
        clean = denoise(tile)
        tile_scores = predict(clean)
        scores.append(tile_scores[target])

    # In fiecare grila sunt exact 3 patrate corecte, deci luam cele 3 cu scorul
    # cel mai mare, nu toate care trec de un prag
    positions = []
    for k in range(3):
        best = -1
        for i in range(9):
            if i in positions:
                continue
            if best == -1 or scores[i] > scores[best]:
                best = i
        positions.append(best)

    positions.sort()
    return positions


def main():
    if len(sys.argv) < 3:
        print('Folosire: python solver.py grila.jpg "car"')
        return

    grid = cv2.imread(sys.argv[1])
    if grid is None:
        print("Nu pot citi poza:", sys.argv[1])
        return

    # Luam toate cuvintele de dupa poza, ca sa mearga si fara ghilimele
    obiect = " ".join(sys.argv[2:])
    print(solve_grid(grid, obiect))


if __name__ == "__main__":
    main()
