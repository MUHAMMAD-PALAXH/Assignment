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


first = Image.open(path("input_a.jpg")).convert("L")
second = Image.open(path("input_b.jpg")).convert("L").resize(first.size)
a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
Fa, Fb = np.fft.fft2(a), np.fft.fft2(b)


def rebuild(magnitude, phase):
    return np.fft.ifft2(magnitude * np.exp(1j * phase)).real


mix_ab = rescale(rebuild(np.abs(Fa), np.angle(Fb)))
mix_ba = rescale(rebuild(np.abs(Fb), np.angle(Fa)))
raw = rebuild(1, np.angle(Fa))
phase_only = rescale(np.clip(raw, *np.percentile(raw, (1, 99))))   # contrast barano
mag_only = rescale(np.abs(rebuild(np.abs(Fa), 0)) ** 0.25)

show_grid([("Image A", a), ("Image B", b), ("|A| + phase B", mix_ab), ("|B| + phase A", mix_ba),
           ("Phase of A only", phase_only), ("Magnitude of A only", mag_only)],
          2, 3, "magphase_overview.png", (14, 9))
save_img(mix_ab, "my_a_mag_b_phase.jpg")
save_img(mix_ba, "my_b_mag_a_phase.jpg")
save_img(phase_only, "my_only_phase_a.jpg")

print("Done:", BASE)
plt.show()
