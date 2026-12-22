import matplotlib.pyplot as plt
import numpy as np

from autoencoder import forward

data = np.load("mnist.npz")
X = data["x_train"].reshape(-1, 784)[:5000] / 255.0
y = data["y_train"][:5000]

f = np.load("autoencoder.npz")
W = [f[f"arr_{i}"] for i in range(4)]
b = [f[f"arr_{i}"] for i in range(4, 8)]

code = forward(X, W, b)[2]            # the 2 numbers for each image
print("codes:", code.shape)

plt.figure(figsize=(8, 7))
sc = plt.scatter(code[:, 0], code[:, 1], c=y, cmap="tab10", s=4)
plt.legend(*sc.legend_elements(), title="digit", loc="upper right")
plt.title("Autoencoder: each dot is one image, squeezed to 2 numbers")
plt.savefig("latent.png", dpi=120)
print("saved latent.png")