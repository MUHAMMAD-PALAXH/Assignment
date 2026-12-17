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
gammas = (0.4, 0.6, 1.0, 2.0)
r = np.arange(256)

fig, axes = plt.subplots(2, len(gammas), figsize=(15, 7))
for i, gm in enumerate(gammas):
    table = np.round(255 * (r / 255) ** gm).astype(np.uint8)   # s = c * r^gamma
    out = table[img]
    save_img(out, f"my_gamma_{gm}.jpg")
    axes[0, i].imshow(out, cmap="gray", vmin=0, vmax=255)
    axes[0, i].set_title(f"gamma = {gm}")
    axes[0, i].axis("off")
    axes[1, i].plot(r, table, color="navy")
    axes[1, i].plot(r, r, "--", color="gray")
    axes[1, i].set(title="input vs output", xlim=(0, 255), ylim=(0, 255))
    print(f"gamma {gm}: gor brightness = {out.mean():.1f}")

fig.tight_layout()
fig.savefig(path("my_gamma_result.png"), dpi=120)

print("Done:", BASE)
plt.show()
