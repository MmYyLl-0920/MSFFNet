import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt


class FusionBlock(nn.Module):

    def __init__(self, in_channels, out_channels, reduction_ratio=16,
                 enable_visualization=False, fusion_stages=3):
        super(FusionBlock, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.reduction_ratio = reduction_ratio
        self.enable_visualization = enable_visualization
        self.fusion_stages = fusion_stages

        mid_channels = max(in_channels // reduction_ratio, 8)

        self.stage1_fusion = nn.Sequential(
            nn.Conv2d(in_channels * 4, mid_channels * 2, 1, bias=False),
            nn.BatchNorm2d(mid_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.freq_weight_module = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.att_weight_module = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.stage2_fusion = nn.Sequential(
            nn.Conv2d(in_channels * 2, mid_channels * 2, 1, bias=False),
            nn.BatchNorm2d(mid_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        if fusion_stages >= 3:
            self.stage3_fusion = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                nn.Conv2d(out_channels + out_channels // 2, mid_channels * 2, 3, padding=1, bias=False),
                nn.BatchNorm2d(mid_channels * 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels * 2, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        else:
            self.stage3_fusion = None
        self.final_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.heatmap_data = {}
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _compute_frequency_spectrum(self, x):
        b, c, h, w = x.shape
        x_fft = torch.fft.rfft2(x, norm='ortho')
        amplitude = torch.abs(x_fft)
        full_amplitude = torch.zeros(b, c, h, w, device=x.device)
        full_amplitude[:, :, :, :w // 2 + 1] = amplitude

        if w % 2 == 0:
            full_amplitude[:, :, :, w // 2:] = torch.flip(amplitude[:, :, :, 1:w // 2], dims=[3])
        else:
            full_amplitude[:, :, :, w // 2 + 1:] = torch.flip(amplitude[:, :, :, 1:], dims=[3])

        return full_amplitude

    def _generate_frequency_heatmap(self, freq_spectrum, stage_name):
        heatmap = freq_spectrum.mean(dim=[0, 1])  # [H, W]
        heatmap_min = heatmap.min()
        heatmap_max = heatmap.max()
        if heatmap_max - heatmap_min > 1e-8:
            heatmap = (heatmap - heatmap_min) / (heatmap_max - heatmap_min)
        self.heatmap_data[stage_name] = {
            'heatmap': heatmap.cpu().numpy(),
            'min': heatmap_min.item(),
            'max': heatmap_max.item()
        }

        return heatmap.cpu().numpy()

    def _stage1_fusion_operation(self, f_bom, f_cpam):
        f_add = f_bom + f_cpam
        f_mul = f_bom * f_cpam
        f_concat = torch.cat([f_bom, f_cpam, f_add, f_mul], dim=1)
        f_fusion1 = self.stage1_fusion(f_concat)

        if self.enable_visualization:
            spec1 = self._compute_frequency_spectrum(f_fusion1)
            self._generate_frequency_heatmap(spec1, 'Stage1_Fusion')

        return f_fusion1

    def _stage2_fusion_operation(self, f_bom, f_cpam, f_fusion1):
        omega_freq = self.freq_weight_module(f_bom)
        omega_att = self.att_weight_module(f_cpam)
        f_weighted_bom = f_bom * omega_freq
        f_weighted_cpam = f_cpam * omega_att

        f_weighted_concat = torch.cat([f_weighted_bom, f_weighted_cpam], dim=1)
        f_fusion2 = self.stage2_fusion(f_weighted_concat)

        f_fusion2 = f_fusion2 + f_fusion1

        if self.enable_visualization:
            spec2 = self._compute_frequency_spectrum(f_fusion2)
            self._generate_frequency_heatmap(spec2, 'Stage2_Fusion')

        return f_fusion2

    def _stage3_fusion_operation(self, f_fusion2, f_global):
        if self.stage3_fusion is None:
            return f_fusion2

        if f_global.shape[2:] != f_fusion2.shape[2:]:
            f_global_up = F.interpolate(
                f_global,
                size=f_fusion2.shape[2:],
                mode='bilinear',
                align_corners=True
            )
        else:
            f_global_up = f_global

        f_concat = torch.cat([f_fusion2, f_global_up], dim=1)
        f_fusion3 = self.stage3_fusion(f_concat)

        f_fusion3 = f_fusion3 + f_fusion2

        if self.enable_visualization:
            spec3 = self._compute_frequency_spectrum(f_fusion3)
            self._generate_frequency_heatmap(spec3, 'Stage3_Fusion')

        return f_fusion3

    def forward(self, f_bom, f_cpam, f_global=None):
        self.heatmap_data.clear()

        f_fusion1 = self._stage1_fusion_operation(f_bom, f_cpam)

        f_fusion2 = self._stage2_fusion_operation(f_bom, f_cpam, f_fusion1)

        if self.fusion_stages >= 3 and f_global is not None:
            f_fusion3 = self._stage3_fusion_operation(f_fusion2, f_global)
        else:
            f_fusion3 = f_fusion2

        output = self.final_conv(f_fusion3)

        if self.enable_visualization:
            spec_final = self._compute_frequency_spectrum(output)
            self._generate_frequency_heatmap(spec_final, 'Final_Output')

        return output

    def visualize_heatmaps(self, save_path=None, figsize=(15, 10)):
        if not self.heatmap_data:
            print("No heatmap data available. Enable visualization during forward pass.")
            return

        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()

        stages = list(self.heatmap_data.keys())
        for idx, stage_name in enumerate(stages[:4]):  # 最多显示4个热图
            if idx < len(axes):
                ax = axes[idx]
                heatmap = self.heatmap_data[stage_name]['heatmap']

                im = ax.imshow(heatmap, cmap='hot', aspect='auto')
                ax.set_title(f'{stage_name} Heatmap')
                ax.axis('off')
                plt.colorbar(im, ax=ax)

        for idx in range(len(stages), len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Heatmaps saved to {save_path}")

        plt.show()

    def get_fusion_statistics(self):
        stats = {
            'fusion_stages': self.fusion_stages,
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'heatmap_stages': list(self.heatmap_data.keys()),
            'enable_visualization': self.enable_visualization
        }

        return stats


def create_fusion_block(in_channels, out_channels=None, enable_visualization=False):
    if out_channels is None:
        out_channels = in_channels

    return FusionBlock(
        in_channels=in_channels,
        out_channels=out_channels,
        reduction_ratio=16,
        enable_visualization=enable_visualization,
        fusion_stages=3
    )


if __name__ == '__main__':
    print("Testing Fusion Block module...")

    batch_size = 2
    channels = 64
    height = 32
    width = 32

    fusion_block = create_fusion_block(
        in_channels=channels,
        out_channels=channels,
        enable_visualization=True
    )

    f_bom = torch.randn(batch_size, channels, height, width)
    f_cpam = torch.randn(batch_size, channels, height, width)
    f_global = torch.randn(batch_size, channels // 2, height // 2, width // 2)
    output = fusion_block(f_bom, f_cpam, f_global)

    print(f"Input shapes:")
    print(f"  - BOM feature: {f_bom.shape}")
    print(f"  - CPAM feature: {f_cpam.shape}")
    print(f"  - Global feature: {f_global.shape}")
    print(f"Output shape: {output.shape}")

    # 获取统计信息
    stats = fusion_block.get_fusion_statistics()
    print(f"Fusion statistics: {stats}")

    # 可视化热图
    fusion_block.visualize_heatmaps(save_path='fusion_heatmaps.png')

    print("Fusion Block module test passed!")