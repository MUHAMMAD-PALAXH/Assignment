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


photo = Image.open(path("input.jpg")).convert("RGB")
photo.thumbnail((720, 720))
F = 3
big = np.asarray(photo, dtype=float)
H, W = (big.shape[0] // F) * F, (big.shape[1] // F) * F
big = big[:H, :W]
low = big[::F, ::F]


def nearest(t):
    return ((t >= -0.5) & (t < 0.5)).astype(float)


def linear(t):
    return np.maximum(1 - np.abs(t), 0)


def cubic(t, a=-0.5):
    t = np.abs(t)
    inner = (a + 2) * t ** 3 - (a + 3) * t ** 2 + 1
    outer = a * (t ** 3 - 5 * t ** 2 + 8 * t - 4)
    return np.where(t <= 1, inner, np.where(t < 2, outer, 0))


def weights(n_out, n_in, kernel):
    """1D interpolation matrix (n_out x n_in)"""
    pos = (np.arange(n_out) + 0.5) * n_in / n_out - 0.5
    base = np.floor(pos).astype(int)
    M = np.zeros((n_out, n_in))
    for k in range(-1, 3):
        idx = base + k
        np.add.at(M, (np.arange(n_out), np.clip(idx, 0, n_in - 1)), kernel(pos - idx))
    return M


def upscale(a, kernel):
    My = weights(H, a.shape[0], kernel)
    Mx = weights(W, a.shape[1], kernel)
    out = np.einsum("ij,jkc->ikc", My, a)
    out = np.einsum("lk,ikc->ilc", Mx, out)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def psnr(x, y):
    mse = np.mean((x.astype(float) - y) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


orig = big.astype(np.uint8)
full, zoom = [("Original", orig)], []
cy, cx = H // 2, W // 2
for name, kernel in (("nearest", nearest), ("bilinear", linear), ("bicubic", cubic)):
    out = upscale(low, kernel)
    save_img(out, f"my_{name}.jpg")
    score = psnr(orig, out)
    print(f"{name}: PSNR = {score:.2f} dB")
    full.append((f"{name} {score:.1f} dB", out))
for title, img in full:
    zoom.append(("zoom", img[cy - 40:cy + 40, cx - 40:cx + 40]))

show_grid(full + zoom, 2, 4, "interp_overview.png", (16, 8))

print("Done:", BASE)
plt.show()
