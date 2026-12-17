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


def gaussian_blur(a, size=7, sigma=1.5):
    x = np.arange(size) - size // 2
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    k /= k.sum()
    padded = np.pad(a, size // 2, mode="reflect")
    step = np.apply_along_axis(np.convolve, 1, padded, k, mode="valid")
    return np.apply_along_axis(np.convolve, 0, step, k, mode="valid")


smooth = gaussian_blur(img)
mask = img - smooth                      # unsharp mask

panels = [("Original", img), ("Blurred", smooth), ("Mask", rescale(mask))]
for k in (0.5, 1.2, 2.5):
    out = np.clip(img + k * mask, 0, 255)
    save_img(out, f"my_sharp_{k}.jpg")
    panels.append((f"k = {k}", out))

show_grid(panels, 2, 3, "highpass_overview.png", (14, 9))

print("Done:", BASE)
plt.show()
