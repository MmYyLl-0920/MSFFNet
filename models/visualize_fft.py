import os
import torch
import numpy as np
import matplotlib.pyplot as plt


def visualize_feature_fft(tensor, save_dir="logs/frequency", tag="fdconv_out", epoch=0, scales=3):
    """
    对多尺度特征图进行频谱可视化，保存频谱图像
    参数：
    - tensor: 输入的特征图（多尺度）
    - save_dir: 保存频谱图像的目录
    - tag: 文件名标签
    - epoch: 当前训练的轮次
    - scales: 多尺度的数量，默认是3
    """
    os.makedirs(save_dir, exist_ok=True)
    tensor = tensor.detach().cpu()
    b, c, h, w = tensor.shape

    # 处理每个尺度的特征图
    for scale_idx in range(scales):
        scale_tensor = tensor[0, scale_idx]  # 取每个尺度的特征图

        # 对每个通道做 FFT 频谱变换
        fft = torch.fft.fftshift(torch.fft.fft2(scale_tensor), dim=(-2, -1))
        magnitude = torch.log1p(torch.abs(fft))

        # 绘制并保存频谱图
        fig, axs = plt.subplots(1, 1, figsize=(6, 6))  # 每次显示一个尺度的频谱图
        axs.imshow(magnitude.numpy(), cmap='jet')
        axs.set_title(f'{tag}-scale{scale_idx + 1}')
        axs.axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{tag}_epoch{epoch}_scale{scale_idx + 1}.png"))
        plt.close()


def extract_frequency_distribution(tensor, epoch, tag="fdconv_out", save_dir="logs/frequency", scales=3):
    """
    提取多尺度特征图的频率幅值分布，按频率半径分桶，保存为.npy文件
    用于后续绘制频率演化趋势图
    参数：
    - tensor: 输入的特征图（多尺度）
    - epoch: 当前训练的轮次
    - tag: 文件名标签
    - save_dir: 保存分布数据的目录
    - scales: 多尺度的数量，默认是3
    """
    os.makedirs(save_dir, exist_ok=True)
    tensor = tensor.detach().cpu()

    # 对每个尺度进行频率分布提取
    for scale_idx in range(scales):
        scale_tensor = tensor[0, scale_idx]  # 取每个尺度的特征图

        # 进行傅里叶变换
        fft = torch.fft.fftshift(torch.fft.fft2(scale_tensor))
        magnitude = torch.abs(fft)

        h, w = magnitude.shape
        cx, cy = w // 2, h // 2
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        r = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2).int().flatten()
        magnitude = magnitude.flatten()

        # 按频率半径分桶
        max_r = r.max().item()
        freq_bins = np.zeros(max_r + 1)
        count = np.zeros(max_r + 1)

        for i in range(len(r)):
            freq_bins[r[i]] += magnitude[i].item()
            count[r[i]] += 1
        freq_bins = freq_bins / (count + 1e-8)

        # 保存每个尺度的频率分布
        np.save(os.path.join(save_dir, f"{tag}_dist_epoch{epoch}_scale{scale_idx + 1}.npy"), freq_bins)
