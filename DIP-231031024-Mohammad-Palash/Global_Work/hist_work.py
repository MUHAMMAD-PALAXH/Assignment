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


img = load_gray("pic_a.jpg").astype(np.uint8)

hist = np.bincount(img.ravel(), minlength=256)
cdf = np.cumsum(hist) / img.size
table = np.round(255 * cdf).astype(np.uint8)
equalized = table[img]

fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for col, (title, a) in enumerate((("Before", img), ("After", equalized))):
    ax[0, col].imshow(a, cmap="gray", vmin=0, vmax=255)
    ax[0, col].set_title(title)
    ax[0, col].axis("off")
    ax[1, col].hist(a.ravel(), bins=256, range=(0, 256), color="teal")
    ax[1, col].set_title(f"{title} histogram")
ax[0, 2].plot(table, color="crimson")
ax[0, 2].set_title("Mapping curve")
ax[1, 2].axis("off")
ax[1, 2].text(0.05, 0.5, f"std before: {img.std():.1f}\nstd after: {equalized.std():.1f}", fontsize=13)
fig.tight_layout()
fig.savefig(path("result_a.png"), dpi=120)

print("Done:", BASE)
plt.show()
