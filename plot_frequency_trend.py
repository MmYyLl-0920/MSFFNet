import os
import numpy as np
import matplotlib.pyplot as plt

def plot_frequency_trend(folder="logs/frequency", tag="fdconv_feat8"):
    files = sorted([f for f in os.listdir(folder) if f.startswith(tag) and f.endswith(".npy")])
    all_epochs = []
    all_distributions = []

    for f in files:
        epoch = int(f.split("epoch")[1].split(".")[0])
        dist = np.load(os.path.join(folder, f))
        all_epochs.append(epoch)
        all_distributions.append(dist)

    # 对齐长度
    max_len = max(len(d) for d in all_distributions)
    all_distributions = [np.pad(d, (0, max_len - len(d)), mode='constant') for d in all_distributions]

    # 绘图
    all_distributions = np.array(all_distributions)
    X, Y = np.meshgrid(np.arange(max_len), all_epochs)
    Z = all_distributions

    plt.figure(figsize=(12, 6))
    plt.contourf(X, Y, Z, cmap='viridis')
    plt.colorbar(label="Frequency Magnitude")
    plt.xlabel("Frequency Radius")
    plt.ylabel("Epoch")
    plt.title(f"Frequency Energy Evolution: {tag}")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, f"{tag}_trend.png"))
    plt.show()

if __name__ == "__main__":
    plot_frequency_trend()
