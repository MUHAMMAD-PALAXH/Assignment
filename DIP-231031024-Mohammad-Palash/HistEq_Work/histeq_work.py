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

photo = Image.open(path("input.jpg")).convert("RGB")
rgb = np.asarray(photo)


def equalize(channel):
    cdf = np.bincount(channel.ravel(), minlength=256).cumsum()
    cmin = cdf[cdf > 0].min()
    table = np.round(255 * (cdf - cmin) / max(channel.size - cmin, 1))
    return np.clip(table, 0, 255).astype(np.uint8)[channel]


# poddhoti 1: tin channel alada
each = np.stack([equalize(rgb[:, :, i]) for i in range(3)], axis=2)

# poddhoti 2: shudhu luminance (Y), rong thik thake
ycc = np.array(photo.convert("YCbCr"))
ycc[:, :, 0] = equalize(ycc[:, :, 0])
luma = np.asarray(Image.frombytes("YCbCr", photo.size, ycc.tobytes()).convert("RGB"))

fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for i, (title, img) in enumerate((("Original", rgb), ("RGB separately", each), ("Y only", luma))):
    level = np.asarray(Image.fromarray(img).convert("L"))
    ax[0, i].imshow(img)
    ax[0, i].set_title(title)
    ax[0, i].axis("off")
    ax[1, i].hist(level.ravel(), bins=64, range=(0, 256), color="slateblue")
    ax[1, i].set_title("brightness histogram")
    print(f"{title}: std = {level.std():.1f}")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "histeq_overview.png"), dpi=120)
save_img(each, "my_output/my_rgb_eq.jpg")
save_img(luma, "my_output/my_y_eq.jpg")

print("Done:", BASE)
plt.show()
