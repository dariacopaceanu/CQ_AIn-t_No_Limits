# Scoate zgomotul din grilele CAPTCHA 3x3.

import sys

import cv2
import numpy as np

TILE = 224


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
    print("am taiat grila in", len(tiles), "patrate")
    cv2.imwrite(output_path, join_grid(tiles))


if __name__ == "__main__":
    main()
