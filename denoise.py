# Scoate zgomotul din grilele CAPTCHA 3x3.

import sys

import cv2
import numpy as np

TILE = 224
THRESHOLD = 1.05


def split_grid(grid):
    tiles = []
    for row in range(3):
        for col in range(3):
            y = row * TILE
            x = col * TILE
            tile = grid[y:y + TILE, x:x + TILE]
            tiles.append(tile)
    return tiles


def join_grid(tiles):
    row1 = np.hstack([tiles[0], tiles[1], tiles[2]])
    row2 = np.hstack([tiles[3], tiles[4], tiles[5]])
    row3 = np.hstack([tiles[6], tiles[7], tiles[8]])
    return np.vstack([row1, row2, row3])


def channel_score(channel):
    # Poza minus varianta ei incetosata = doar detaliile marunte
    blurred = cv2.GaussianBlur(channel, (0, 0), 3)
    detail = channel - blurred

    values = []
    for y in range(0, TILE, 16):
        for x in range(0, TILE, 16):
            block = detail[y:y + 16, x:x + 16]
            values.append(block.std())

    # Mediana, nu media: marginile obiectelor apar doar in cateva blocuri,
    # zgomotul e peste tot
    return np.median(values)


def noise_score(tile):
    # Zgomotul din set e colorat si schimba fiecare pixel. Intr-o poza normala
    # culoarea nu sare de la un pixel la altul, deci masuram cat de mult sare

    # In Lab, canalele a si b tin doar culoarea, fara luminozitate
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB)
    lab = lab.astype(np.float32)

    score_a = channel_score(lab[:, :, 1])
    score_b = channel_score(lab[:, :, 2])
    return float((score_a + score_b) / 2)


def main():
    if len(sys.argv) < 3:
        print("Folosire: python denoise.py intrare.jpg iesire.jpg")
        return

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    grid = cv2.imread(input_path)
    if grid is None:
        print("Nu pot citi poza:", input_path)
        return

    tiles = split_grid(grid)
    for i in range(9):
        score = noise_score(tiles[i])
        if score >= THRESHOLD:
            print("patrat", i, "scor", round(score, 2), "ZGOMOT")
        else:
            print("patrat", i, "scor", round(score, 2), "curat")

    cv2.imwrite(output_path, join_grid(tiles))


if __name__ == "__main__":
    main()
