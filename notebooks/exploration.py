# %% [markdown]
# # Exploring MNIST and the preprocessing pipeline
# Each `# %%` line starts a cell. In VS Code, select "Run Cell" above it (this
# needs `pip install ipykernel`), or run the whole file from the project folder:
# `python notebooks/exploration.py`. That saves the figures to `notebooks/output`.

# %%
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.data.load_dataset import class_counts, load_splits, sample_images
from src.data.preprocess import normalize_pixels, one_hot_labels, preprocess_image

OUTPUT = ROOT / "notebooks" / "output"
OUTPUT.mkdir(exist_ok=True)

# %% Load the data and check the split
data = load_splits()
for name, images, labels in (
    ("train", data.x_train, data.y_train),
    ("validation", data.x_val, data.y_val),
    ("test", data.x_test, data.y_test),
):
    print(f"{name:<11}{images.shape}  images per digit: {class_counts(labels)}")

# %% Normalization and label preparation
batch = normalize_pixels(data.x_train[:5])
print("before:", data.x_train[:5].dtype, data.x_train[:5].min(), data.x_train[:5].max())
print("after: ", batch.dtype, batch.min(), batch.max(), batch.shape)
print("label", data.y_train[0], "becomes", one_hot_labels(data.y_train[:1])[0])

# %% Sample images
images, labels = sample_images(data.x_train, data.y_train, count=30)
figure, axes = plt.subplots(3, 10, figsize=(11, 4), layout="constrained")
for axis, image, label in zip(axes.flat, images, labels):
    axis.imshow(image, cmap="gray")
    axis.set_title(int(label), fontsize=10)
    axis.axis("off")
figure.savefig(OUTPUT / "samples.png", dpi=130)

# %% The average image of each digit
figure, axes = plt.subplots(1, 10, figsize=(11, 1.6), layout="constrained")
for digit, axis in enumerate(axes):
    axis.imshow(data.x_train[data.y_train == digit].mean(axis=0), cmap="Purples")
    axis.set_title(digit, fontsize=10)
    axis.axis("off")
figure.savefig(OUTPUT / "average_digits.png", dpi=130)

# %% What preprocessing does to a large, off-centre, dark-on-light picture
page = np.full((400, 300), 235, np.uint8)
page[230:370, 20:160] = np.minimum(235, 255 - cv2.resize(data.x_test[0], (140, 140)))
figure, axes = plt.subplots(1, 2, figsize=(6, 3.4), layout="constrained")
axes[0].imshow(page, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Upload")
axes[1].imshow(preprocess_image(page).pixels, cmap="gray")
axes[1].set_title("Model input, 28 x 28")
figure.savefig(OUTPUT / "preprocessing.png", dpi=130)
print("Figures saved to", OUTPUT)
