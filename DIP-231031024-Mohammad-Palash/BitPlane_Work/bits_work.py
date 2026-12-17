import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))


def path(name):
    return os.path.join(BASE, name)


def load_gray(name="input.jpg"):
    return np.asarray(Image.open(path(name)).convert("L"), dtype=float)


def save_img(arr, name):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path(name))


def show_grid(items, rows, cols, fname, size):
    """(title, image) list theke ek figure-e shob chobi dekhay"""
    fig, axes = plt.subplots(rows, cols, figsize=size)
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (title, img) in zip(np.ravel(axes), items):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path(fname), dpi=120)


def rescale(a):
    """je kono range-ke 0-255 e ane"""
    return (a - a.min()) / (a.max() - a.min() + 1e-8) * 255


img = load_gray().astype(np.uint8)
planes = [(img >> b) & 1 for b in range(8)]

panels = [("Original", img)]
panels += [(f"Bit plane {b}", planes[b] * 255) for b in range(7, -1, -1)]
# upor-er koyekta bit diye chobi abar banano
for n in (2, 3, 4):
    mask = (0xFF << (8 - n)) & 0xFF
    panels.append((f"Top {n} bits", img & mask))

show_grid(panels, 3, 4, "bits_overview.png", (16, 10))
save_img(planes[7] * 255, "my_bit7.png")
save_img(planes[0] * 255, "my_bit0.png")

for b in range(7, -1, -1):
    print(f"bit {b}: {int(planes[b].sum())} ta pixel-e 1")

print("Done:", BASE)
plt.show()
