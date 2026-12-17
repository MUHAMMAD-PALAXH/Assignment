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


rgb = np.asarray(Image.open(path("input.jpg")).convert("RGB"), dtype=float) / 255
r, g, b = np.moveaxis(rgb, -1, 0)
eps = 1e-8

gray = 0.299 * r + 0.587 * g + 0.114 * b

# HSI model
intensity = rgb.mean(axis=2)
saturation = 1 - rgb.min(axis=2) / (intensity + eps)
num = 0.5 * ((r - g) + (r - b))
den = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + eps
angle = np.degrees(np.arccos(np.clip(num / den, -1, 1)))
hue = np.where(b > g, 360 - angle, angle)

result = {"gray": gray * 255, "hue": hue / 360 * 255,
          "sat": np.clip(saturation, 0, 1) * 255, "int": intensity * 255}
for key, img in result.items():
    save_img(img, f"my_{key}.jpg")

show_grid([("RGB", rgb), ("Grayscale", result["gray"]), ("Hue", result["hue"]),
           ("Saturation", result["sat"]), ("Intensity", result["int"])],
          1, 5, "color_overview.png", (18, 4))

print("Done:", BASE)
plt.show()
