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


N = 256
y, x = np.indices((N, N))


def wave(fx, fy):
    return np.sin(2 * np.pi * (fx * x + fy * y) / N)


def fft(a):
    return np.fft.fftshift(np.fft.fft2(a))


photo = np.asarray(Image.open(path("input.jpg")).convert("L").resize((N, N)), dtype=float)
samples = [("10 cycles in x", wave(10, 0)), ("16 cycles in y", wave(0, 16)),
           ("mixed", wave(10, 0) + 0.5 * wave(12, 12)), ("photo", photo)]

fig, ax = plt.subplots(2, 4, figsize=(17, 8.5))
for i, (title, data) in enumerate(samples):
    ax[0, i].imshow(data, cmap="gray")
    ax[0, i].set_title(title)
    ax[1, i].imshow(np.log1p(np.abs(fft(data))), cmap="magma")
    ax[1, i].set_title("spectrum (center = DC)")
for a in ax.ravel():
    a.axis("off")
fig.tight_layout()
fig.savefig(path("s2f_overview.png"), dpi=120)

peak = np.unravel_index(np.abs(fft(samples[0][1])).argmax(), (N, N))
print("peak center theke dure:", abs(int(peak[1]) - N // 2))

S = fft(photo)
restored = np.fft.ifft2(np.fft.ifftshift(S)).real
print("inverse FFT max error:", np.abs(restored - photo).max())
power = np.abs(S) ** 2
inside = np.hypot(x - N // 2, y - N // 2) <= 15
print(f"radius 15-er bhitore energy: {100 * power[inside].sum() / power.sum():.1f}%")

show_grid([("Original", photo), ("Phase", rescale(np.angle(S))), ("After inverse FFT", restored)],
          1, 3, "s2f_phase_back.png", (14, 4.5))

print("Done:", BASE)
plt.show()
