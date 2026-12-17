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


small = np.asarray(Image.open(path("input.jpg")).convert("L").resize((96, 96)), dtype=float)
F = np.fft.fftshift(np.fft.fft2(small))
logmag = np.log(1 + np.abs(F))

rows, cols = small.shape
U, V = np.meshgrid(np.arange(cols) - cols // 2, np.arange(rows) - rows // 2)

fig = plt.figure(figsize=(14, 6))
left = fig.add_subplot(121)
left.imshow(logmag, cmap="viridis")
left.set_title("2D spectrum")
left.axis("off")
right = fig.add_subplot(122, projection="3d")
right.plot_surface(U, V, logmag, cmap="plasma", linewidth=0)
right.set(title="3D spectrum", xlabel="u", ylabel="v", zlabel="log |F|")
right.view_init(elev=30, azim=-45)
fig.tight_layout()
fig.savefig(path("my_freq3d.png"), dpi=120)

D0 = 10
high = np.fft.ifft2(np.fft.ifftshift(F * (np.hypot(U, V) > D0))).real
show_grid([("Original", small), (f"High-pass, D0={D0}", np.abs(high))],
          1, 2, "my_freq_highpass.png", (10, 4))

print("Done:", BASE)
plt.show()
