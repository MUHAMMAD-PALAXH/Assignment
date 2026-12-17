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


OUT = path("my_output")
os.makedirs(OUT, exist_ok=True)

img = load_gray().astype(np.uint8)
levels = np.arange(256)
p = np.bincount(img.ravel(), minlength=256) / img.size
c = p.cumsum()

mean = np.sum(levels * p)
std = np.sqrt(np.sum((levels - mean) ** 2 * p))
entropy = -np.sum(p[p > 0] * np.log2(p[p > 0]))

fig, ax = plt.subplots(2, 2, figsize=(13, 8))
ax[0, 0].imshow(img, cmap="gray")
ax[0, 0].axis("off")
ax[0, 0].set_title("Image")
ax[0, 1].bar(levels, p, width=1, color="teal")
ax[0, 1].axvline(mean, color="red", label=f"mean = {mean:.1f}")
ax[0, 1].legend()
ax[0, 1].set_title("PDF")
ax[1, 0].plot(levels, c, color="purple")
ax[1, 0].set_title("CDF")
ax[1, 1].bar(np.arange(16) * 16 + 8, p.reshape(16, 16).sum(axis=1), width=14, color="coral")
ax[1, 1].set_title("16-bin PDF")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "pdf_overview.png"), dpi=120)
np.savetxt(os.path.join(OUT, "my_pdf.txt"), p, fmt="%.8f")

print(f"sum of PDF = {p.sum():.6f}")
print(f"mean = {mean:.2f}, std = {std:.2f}, entropy = {entropy:.3f} bits")
print("mode intensity:", p.argmax())

print("Done:", BASE)
plt.show()
