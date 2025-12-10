import torch
import torch.nn as nn
import torch.nn.functional as F


class CPAM(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16, position_kernel_size=7,
                 use_bottleneck=True, attention_mode='parallel'):
        super(CPAM, self).__init__()

        self.in_channels = in_channels
        self.reduction_ratio = reduction_ratio
        self.position_kernel_size = position_kernel_size
        self.use_bottleneck = use_bottleneck
        self.attention_mode = attention_mode

        mid_channels = max(in_channels // reduction_ratio, 8)

        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.AdaptiveMaxPool2d(1),
            _MergeLayer(in_channels * 2),
            nn.Conv2d(in_channels * 2, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1, bias=False),
            nn.Sigmoid()
        )

        self.position_attention = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels,
                      kernel_size=(1, position_kernel_size),
                      padding=(0, position_kernel_size // 2),
                      groups=mid_channels,
                      bias=False),
            nn.Conv2d(mid_channels, mid_channels,
                      kernel_size=(position_kernel_size, 1),
                      padding=(position_kernel_size // 2, 0),
                      groups=mid_channels,
                      bias=False),
            nn.Conv2d(mid_channels, in_channels, 1, bias=False),
            nn.Sigmoid()
        )
        if use_bottleneck:
            self.bottleneck = nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, 1, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels, in_channels, 1, bias=False)
            )
        else:
            self.bottleneck = None
        if attention_mode == 'sequential':
            self.fusion = nn.Sequential(
                nn.Conv2d(in_channels * 2, in_channels, 1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.Sigmoid()
            )
        else:
            self.fusion = None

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

    def forward(self, x):
        residual = x
        if self.bottleneck is not None:
            x = self.bottleneck(x)

        b, c, h, w = x.shape
        avg_pool = F.adaptive_avg_pool2d(x, 1)  # [B, C, 1, 1]
        max_pool = F.adaptive_max_pool2d(x, 1)  # [B, C, 1, 1]
        channel_pool = torch.cat([avg_pool, max_pool], dim=1)  # [B, 2C, 1, 1]
        channel_att = self.channel_attention(channel_pool)  # [B, C, 1, 1]
        position_att = self.position_attention(x)  # [B, C, H, W]

        if self.attention_mode == 'sequential':
            expanded_channel_att = channel_att.expand(-1, -1, h, w)
            combined_att = torch.cat([expanded_channel_att, position_att], dim=1)
            final_att = self.fusion(combined_att)
        else:
            expanded_channel_att = channel_att.expand(-1, -1, h, w)
            final_att = expanded_channel_att + position_att

        if self.bottleneck is not None:
            out = x * final_att + residual
        else:
            out = x * final_att

        return out

    def get_attention_maps(self, x):
        residual = x

        if self.bottleneck is not None:
            x = self.bottleneck(x)

        b, c, h, w = x.shape

        avg_pool = F.adaptive_avg_pool2d(x, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)
        channel_pool = torch.cat([avg_pool, max_pool], dim=1)
        channel_att = self.channel_attention(channel_pool)

        position_att = self.position_attention(x)

        if self.attention_mode == 'sequential':
            expanded_channel_att = channel_att.expand(-1, -1, h, w)
            combined_att = torch.cat([expanded_channel_att, position_att], dim=1)
            final_att = self.fusion(combined_att)
        else:
            expanded_channel_att = channel_att.expand(-1, -1, h, w)
            final_att = expanded_channel_att + position_att

        return channel_att, position_att, final_att


class _MergeLayer(nn.Module):

    def __init__(self, in_channels):
        super(_MergeLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


def create_cpam_module(in_channels, reduction_ratio=16,
                       position_kernel_size=7, attention_mode='parallel'):

    return CPAM(
        in_channels=in_channels,
        reduction_ratio=reduction_ratio,
        position_kernel_size=position_kernel_size,
        use_bottleneck=True,
        attention_mode=attention_mode
    )


if __name__ == '__main__':
    print("Testing CPAM module...")

    batch_size = 2
    channels = 64
    height = 32
    width = 32

    cpam = create_cpam_module(in_channels=channels)

    x = torch.randn(batch_size, channels, height, width)

    output = cpam(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Reduction ratio: {cpam.reduction_ratio}")
    print(f"Position kernel size: {cpam.position_kernel_size}")
    print(f"Attention mode: {cpam.attention_mode}")

    # 获取注意力图
    channel_att, position_att, final_att = cpam.get_attention_maps(x)
    print(f"Channel attention shape: {channel_att.shape}")
    print(f"Position attention shape: {position_att.shape}")
    print(f"Final attention shape: {final_att.shape}")

    print("CPAM module test passed!")