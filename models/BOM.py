import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BOM(nn.Module):
    def __init__(self, in_channels, freq_bands=None, reduction_ratio=16, spatial_kernel=3):

        super(BOM, self).__init__()

        if freq_bands is None:
            freq_bands = [1 / 16, 1 / 8, 1 / 4, 1 / 2]
        self.freq_bands = freq_bands
        self.num_bands = len(freq_bands)

        self.in_channels = in_channels
        self.reduction_ratio = reduction_ratio

        self.mask_generators = nn.ModuleList()
        for _ in range(self.num_bands):
            mask_gen = nn.Sequential(
                nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
                nn.BatchNorm2d(in_channels // reduction_ratio),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels // reduction_ratio, 1, 1, bias=False),
                nn.Sigmoid()
            )
            self.mask_generators.append(mask_gen)

        self.spatial_modulation = nn.ModuleList()
        for _ in range(self.num_bands):
            modulation = nn.Sequential(
                nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
                nn.BatchNorm2d(in_channels // reduction_ratio),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False),
                nn.Sigmoid()
            )
            self.spatial_modulation.append(modulation)

        self.fusion_conv = nn.Conv2d(in_channels * self.num_bands, in_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)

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

    def _create_frequency_mask(self, height, width, band_idx, device):

        u = torch.fft.fftfreq(height, device=device).view(height, 1)
        v = torch.fft.rfftfreq(width, device=device).view(1, -1)
        dist = torch.sqrt(u ** 2 + v ** 2)

        mask = torch.zeros((height, width // 2 + 1), device=device)

        if band_idx == 0:
            mask[dist <= self.freq_bands[0]] = 1.0
        else:
            mask[(dist > self.freq_bands[band_idx - 1]) &
                 (dist <= self.freq_bands[band_idx])] = 1.0

        full_mask = torch.zeros((height, width), device=device)
        full_mask[:, :width // 2 + 1] = mask

        if width % 2 == 0:
            full_mask[:, width // 2:] = torch.flip(mask[:, 1:width // 2], dims=[1])
        else:
            full_mask[:, width // 2 + 1:] = torch.flip(mask[:, 1:], dims=[1])

        return full_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

    def _apply_frequency_mask(self, x_fft, mask):

        b, c, h, w_half = x_fft.shape  # w_half = width//2 + 1
        _, _, _, w_full = mask.shape

        mask_expanded = mask.expand(b, c, -1, -1)

        mask_rfft = mask_expanded[:, :, :, :w_half]

        filtered_fft = x_fft * mask_rfft

        return filtered_fft

    def _frequency_band_separation(self, x):
        b, c, h, w = x.shape
        x_fft = torch.fft.rfft2(x, norm='ortho')
        band_features = []
        for band_idx in range(self.num_bands):
            mask = self._create_frequency_mask(h, w, band_idx, x.device)

            filtered_fft = self._apply_frequency_mask(x_fft, mask)

            band_feature = torch.fft.irfft2(filtered_fft, s=(h, w), norm='ortho')

            band_features.append(band_feature)

        return band_features

    def forward(self, x):

        b, c, h, w = x.shape

        band_features = self._frequency_band_separation(x)

        modulated_features = []
        for band_idx, band_feature in enumerate(band_features):
            modulation_weight = self.spatial_modulation[band_idx](band_feature)
            modulated_feature = band_feature * modulation_weight
            modulated_features.append(modulated_feature)

        fused_features = torch.cat(modulated_features, dim=1)
        output = self.fusion_conv(fused_features)
        output = self.bn(output)
        output = self.relu(output)

        return output

    def get_frequency_band_info(self, height, width, device='cpu'):
        band_masks = []

        for band_idx in range(self.num_bands):
            mask = self._create_frequency_mask(height, width, band_idx, device)
            band_masks.append(mask.squeeze().cpu().numpy())

        return band_masks


def create_bom_module(in_channels, freq_bands=None):

    if freq_bands is None:
        freq_bands = [1 / 16, 1 / 8, 1 / 4, 1 / 2]

    return BOM(
        in_channels=in_channels,
        freq_bands=freq_bands,
        reduction_ratio=16,
        spatial_kernel=3
    )


if __name__ == '__main__':
    print("Testing BOM module...")
    batch_size = 2
    channels = 64
    height = 32
    width = 32

    bom = create_bom_module(in_channels=channels)
    x = torch.randn(batch_size, channels, height, width)

    output = bom(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of frequency bands: {bom.num_bands}")
    print(f"Frequency bands: {bom.freq_bands}")

    band_masks = bom.get_frequency_band_info(height, width)
    print(f"Frequency band masks generated: {len(band_masks)}")

    print("BOM module test passed!")