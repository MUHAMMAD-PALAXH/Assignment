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
rows, cols = img.shape
U, V = np.meshgrid(np.arange(cols) - cols // 2, np.arange(rows) - rows // 2)
dist = np.hypot(U, V)
F = np.fft.fftshift(np.fft.fft2(img))


def apply_mask(mask):
    return np.fft.ifft2(np.fft.ifftshift(F * mask)).real


D0, n = 30, 3
filters = {
    "ideal": (dist > D0).astype(float),
    "gauss": 1 - np.exp(-dist ** 2 / (2 * D0 ** 2)),
    "butter": 1 - 1 / (1 + (dist / D0) ** (2 * n)),
}

masks = [("Spectrum", rescale(np.log1p(np.abs(F))))]
edges = [("Original", img)]
sharp = [("Original", img)]
for name, H in filters.items():
    detail = apply_mask(H)
    result = np.clip(img + 0.8 * detail, 0, 255)
    save_img(result, f"my_hp_{name}.jpg")
    masks.append((f"{name} mask", H * 255))
    edges.append((f"{name} edges", rescale(detail)))
    sharp.append((f"{name} sharpened", result))

show_grid(masks + edges + sharp, 3, 4, "hp_freq_overview.png", (16, 11))

print("Done:", BASE)
plt.show()
