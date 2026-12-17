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


from numpy.lib.stride_tricks import sliding_window_view

img = load_gray()


def correlate(a, k):
    ph, pw = k.shape[0] // 2, k.shape[1] // 2
    padded = np.pad(a, ((ph, ph), (pw, pw)), mode="reflect")
    windows = sliding_window_view(padded, k.shape)
    return np.einsum("ijkl,kl->ij", windows, k)


def convolve(a, k):
    return correlate(a, np.flip(k))     # kernel 180 degree ghorano


box = np.full((7, 7), 1 / 49)
sharp = -np.ones((3, 3))
sharp[1, 1] = 9
sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float)
skew = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 2]], dtype=float) / 3

blurred = correlate(img, box)
sharpened = correlate(img, sharp)
s_corr = correlate(img, sobel_y)
s_conv = convolve(img, sobel_y)

show_grid([("Original", img), ("Box 7x7", blurred), ("Sharpen (8-neighbour)", sharpened),
           ("Sobel-y correlation", rescale(s_corr)), ("Sobel-y convolution", rescale(s_conv)),
           ("Corr - Conv", rescale(s_corr - s_conv))],
          2, 3, "corr_overview.png", (15, 9))

save_img(blurred, "my_box.jpg")
save_img(sharpened, "my_sharpen.jpg")
save_img(np.abs(s_corr), "my_sobel_corr.jpg")

for label, k in (("box (symmetric)", box), ("skew (asymmetric)", skew)):
    diff = np.abs(correlate(img, k) - convolve(img, k)).max()
    print(f"{label}: corr ar conv-er max parthokko = {diff:.4f}")

print("Done:", BASE)
plt.show()
