"""
generate_dataset.py
-------------------
Generates a synthetic pavement distress image dataset for CNN training.
Uses numpy + Pillow only — no external image datasets required.

Real GAPs Dataset (German Asphalt Pavement, Eisenbach et al. 2017):
  URL : https://www.uni-weimar.de/en/media/chairs/computer-vision-group/research/data/gaps/
  To use real GAPs images: organise them into the identical folder structure below
  and re-run the notebook.  No other code changes are needed.

Folder structure produced
─────────────────────────
data/
  train/  healthy/  cracking/  rutting/  potholes/
  val/    healthy/  cracking/  rutting/  potholes/

Author: Sobanen Dhileban — Civil Engineering (Honours), UTS
"""

import os, random
import numpy as np
from PIL import Image, ImageFilter

random.seed(42)
np.random.seed(42)

SIZE    = 128
N_TRAIN = 200
N_VAL   = 50
CLASSES = ['healthy', 'cracking', 'rutting', 'potholes']
ROOT    = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def gen_healthy():
    base = np.full((SIZE, SIZE), random.randint(80, 100), dtype=np.float32)
    base += np.random.normal(0, 8, (SIZE, SIZE)).astype(np.float32)
    return np.clip(base, 0, 255)


def gen_cracking():
    arr = np.full((SIZE, SIZE), random.randint(70, 92), dtype=np.float32)
    arr += np.random.normal(0, 6, (SIZE, SIZE)).astype(np.float32)
    for _ in range(random.randint(3, 7)):
        x0, y0 = random.randint(0, SIZE-1), random.randint(0, SIZE-1)
        angle  = random.uniform(-60, 60)
        length = random.randint(28, 110)
        width  = random.randint(1, 3)
        val    = random.randint(155, 220)
        dx, dy = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        for t in range(length):
            cx, cy = int(x0 + t*dx), int(y0 + t*dy)
            for w in range(-width, width+1):
                for nx, ny in [(cx+w, cy), (cx, cy+w)]:
                    if 0 <= nx < SIZE and 0 <= ny < SIZE:
                        arr[ny, nx] = val
    return np.clip(arr, 0, 255)


def gen_rutting():
    arr = np.full((SIZE, SIZE), random.randint(72, 90), dtype=np.float32)
    arr += np.random.normal(0, 7, (SIZE, SIZE)).astype(np.float32)
    for _ in range(random.randint(4, 6)):
        yc = random.randint(10, SIZE-10)
        bh = random.randint(6, 18)
        bv = random.randint(110, 130)
        y0, y1 = max(0, yc-bh//2), min(SIZE, yc+bh//2)
        arr[y0:y1, :] = bv + np.random.normal(0, 5, (y1-y0, SIZE))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'L')
    return np.array(img.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)


def gen_pothole():
    arr = np.full((SIZE, SIZE), random.randint(82, 105), dtype=np.float32)
    arr += np.random.normal(0, 8, (SIZE, SIZE)).astype(np.float32)
    for _ in range(random.randint(2, 4)):
        cx, cy = random.randint(20, SIZE-20), random.randint(20, SIZE-20)
        rx, ry = random.randint(10, 28), random.randint(8, 22)
        yy, xx = np.ogrid[:SIZE, :SIZE]
        mask   = ((xx-cx)**2/rx**2 + (yy-cy)**2/ry**2) <= 1.0
        arr[mask] = random.randint(38, 60) + np.random.normal(0, 4, arr[mask].shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'L')
    return np.array(img.filter(ImageFilter.GaussianBlur(2.0)), dtype=np.float32)


GEN = {'healthy': gen_healthy, 'cracking': gen_cracking,
       'rutting': gen_rutting, 'potholes': gen_pothole}


def save_img(arr, path):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'L').convert('RGB').save(path, 'JPEG', quality=92)


def make_split(split, n):
    for cls in CLASSES:
        folder = os.path.join(ROOT, split, cls)
        os.makedirs(folder, exist_ok=True)
        for i in range(n):
            save_img(GEN[cls](), os.path.join(folder, f'{cls}_{i:04d}.jpg'))
        print(f'  [{split}] {cls:<12} {n} images saved')


if __name__ == '__main__':
    print('=' * 56)
    print('Synthetic Pavement Distress Dataset Generator')
    print('=' * 56)
    print(f'Output: {ROOT}')
    print(f'Classes: {CLASSES}\n')
    print('Generating TRAIN …'); make_split('train', N_TRAIN)
    print('\nGenerating VAL …');   make_split('val',   N_VAL)
    total = (N_TRAIN + N_VAL) * len(CLASSES)
    print(f'\nDone — {total} images total ({N_TRAIN} train + {N_VAL} val per class)')
    print('\nTo swap in real GAPs images:')
    print('  1. Download: https://www.uni-weimar.de/...gaps/')
    print('  2. Place in data/train/<class>/ and data/val/<class>/')
    print('  3. Re-run notebook — no other changes needed.')
