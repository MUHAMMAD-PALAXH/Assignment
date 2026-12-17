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


def binary(condition):
    return np.where(condition, 255, 0).astype(np.uint8)


def otsu(a):
    p = np.bincount(a.ravel(), minlength=256) / a.size
    w = p.cumsum()                        # class 0: pixel <= t
    mu = (np.arange(256) * p).cumsum()
    between = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    between[(w <= 0) | (w >= 1 - 1e-12)] = 0
    return int(between.argmax())


def adaptive(a, win=25, c=7):
    padded = np.pad(a.astype(float), win // 2, mode="reflect")
    table = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))   # integral image
    total = table[win:, win:] - table[:-win, win:] - table[win:, :-win] + table[:-win, :-win]
    return binary(a > total / win ** 2 - c)


T, T_otsu = 128, otsu(img)
results = {"fixed": binary(img > T), "otsu": binary(img > T_otsu), "local": adaptive(img)}
for key, out in results.items():
    save_img(out, f"my_{key}.jpg")

show_grid([("Original", img), (f"Fixed T={T}", results["fixed"]),
           (f"Otsu T={T_otsu}", results["otsu"]), ("Adaptive", results["local"])],
          1, 4, "thresh_overview.png", (16, 4.5))
print("Otsu threshold:", T_otsu)

print("Done:", BASE)
plt.show()
