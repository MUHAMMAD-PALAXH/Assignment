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


img = load_gray()
a, b = 1.2, 15
lo, hi = img.min(), img.max()

results = {
    "adjusted": np.clip(a * img + b, 0, 255),
    "negative": 255 - img,
    "stretched": (img - lo) * 255 / max(hi - lo, 1),
}
panels = [("Original", img)] + list(results.items())

fig, ax = plt.subplots(2, 4, figsize=(16, 7))
for i, (title, data) in enumerate(panels):
    ax[0, i].imshow(data, cmap="gray", vmin=0, vmax=255)
    ax[0, i].set_title(title)
    ax[0, i].axis("off")
    ax[1, i].hist(data.ravel(), bins=64, range=(0, 256), color="darkslategray")
    ax[1, i].set_title("histogram")
fig.tight_layout()
fig.savefig(path("linear_overview.png"), dpi=120)

for key, data in results.items():
    save_img(data, f"my_{key}.jpg")
print(f"original range: {lo:.0f} - {hi:.0f}")

print("Done:", BASE)
plt.show()
