import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
FILE = Path("mnist.npz")

if not FILE.exists():
    urllib.request.urlretrieve(URL, FILE)

data = np.load(FILE)
images = data["x_train"]
X = images.reshape(len(images), 784) / 255.0
print("images:", images.shape, " flattened:", X.shape)

fig, axes = plt.subplots(1, 10, figsize=(15, 2))
for ax, img in zip(axes, images):
    ax.imshow(img, cmap="gray")
    ax.axis("off")
plt.savefig("digits.png")