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


photo = np.asarray(Image.open(path("input.jpg")).convert("RGB"))
rows, cols = photo.shape[:2]


def matrix(a=1, b=0, tx=0, c=0, d=1, ty=0):
    return np.array([[a, b, tx], [c, d, ty], [0, 0, 1]], dtype=float)


def about_middle(m):
    mx, my = cols / 2, rows / 2
    return matrix(tx=mx, ty=my) @ m @ matrix(tx=-mx, ty=-my)


def warp(img, m):
    # inverse mapping: output pixel theke source pixel khoja, tai faka dag thake na
    y, x = np.indices((rows, cols))
    sx, sy, _ = np.tensordot(np.linalg.inv(m), np.stack([x, y, np.ones_like(x)]), axes=1)
    sx, sy = np.rint(sx).astype(int), np.rint(sy).astype(int)
    inside = (0 <= sx) & (sx < cols) & (0 <= sy) & (sy < rows)
    result = np.zeros_like(img)
    result[inside] = img[sy[inside], sx[inside]]
    return result


t = np.radians(45)
jobs = {
    "translated": ("Translate (50, 30)", matrix(tx=50, ty=30)),
    "scaled": ("Scale 1.3x", about_middle(matrix(a=1.3, d=1.3))),
    "rotated": ("Rotate 45 deg", about_middle(matrix(a=np.cos(t), b=-np.sin(t), c=np.sin(t), d=np.cos(t)))),
    "sheared": ("Shear 0.3", about_middle(matrix(b=0.3))),
}

panels = [("Original", photo)]
for key, (title, m) in jobs.items():
    out = warp(photo, m)
    save_img(out, f"my_{key}.jpg")
    panels.append((title, out))

show_grid(panels, 1, 5, "affine_overview.png", (18, 4))

print("Done:", BASE)
plt.show()
