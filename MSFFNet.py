import torch
import torch.nn as nn
import torch.nn.functional as F
from models.BOM import create_bom_module
from models.CPAM import create_cpam_module
from models.FusionBlock import create_fusion_block


class MultiScaleEncoder(nn.Module):

    def __init__(self, in_channels=256, out_channels=256):
        super(MultiScaleEncoder, self).__init__()

        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, dilation=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=2, dilation=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=4, dilation=4),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)

        fused = torch.cat([b1, b2, b3], dim=1)
        output = self.fusion(fused)

        return output


class MSFFBlock(nn.Module):

    def __init__(self, in_channels, out_channels, enable_visualization=False):
        super(MSFFBlock, self).__init__()

        self.multi_scale_encoder = MultiScaleEncoder(in_channels, out_channels)
        self.bom = create_bom_module(in_channels=out_channels)
        self.cpam = create_cpam_module(in_channels=out_channels)
        self.fusion_block = create_fusion_block(
            in_channels=out_channels,
            out_channels=out_channels,
            enable_visualization=enable_visualization
        )

    def forward(self, x, global_feature=None):
        encoded = self.multi_scale_encoder(x)

        bom_output = self.bom(encoded)

        cpam_output = self.cpam(encoded)

        fused_output = self.fusion_block(bom_output, cpam_output, global_feature)

        return fused_output


class MSFFNet(nn.Module):

    def __init__(self, num_classes=2, backbone='mobilenetv2',
                 downsample_factor=16, pretrained=True,
                 enable_visualization=False):
        super(MSFFNet, self).__init__()

        self.num_classes = num_classes
        self.backbone = backbone
        self.downsample_factor = downsample_factor
        self.enable_visualization = enable_visualization

        # 根据下采样因子设置通道数
        if downsample_factor == 16:
            aspp_inchannels = 2048
            aspp_outchannels = 256
            low_level_channels = 256
        elif downsample_factor == 8:
            aspp_inchannels = 1024
            aspp_outchannels = 128
            low_level_channels = 128
        else:
            raise ValueError(f"Unsupported downsample_factor: {downsample_factor}")

        # 骨干网络（保持与原有DeepLabV3+兼容）
        if backbone == 'mobilenet':
            from nets.mobilenet import MobileNetV2
            self.backbone = MobileNetV2(downsample_factor=downsample_factor)
            aspp_inchannels = 320
            low_level_channels = 24
        elif backbone == 'xception':
            from nets.xception import Xception
            self.backbone = Xception(downsample_factor=downsample_factor)
            aspp_inchannels = 2048
            low_level_channels = 128
        elif backbone == 'mobilenetv2':
            from nets.mobilenetv2 import MobileNetV2
            self.backbone = MobileNetV2(downsample_factor=downsample_factor)
            aspp_inchannels = 320
            low_level_channels = 24
        else:
            raise ValueError(f'Unsupported backbone: {backbone}')

        self.msff_block = MSFFBlock(
            in_channels=aspp_inchannels,
            out_channels=aspp_outchannels,
            enable_visualization=enable_visualization
        )

        self.shortcut_conv = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        self.cat_conv = nn.Sequential(
            nn.Conv2d(aspp_outchannels + 48, aspp_outchannels, 3, padding=1),
            nn.BatchNorm2d(aspp_outchannels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(aspp_outchannels, aspp_outchannels, 3, padding=1),
            nn.BatchNorm2d(aspp_outchannels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

        self.cls_conv = nn.Conv2d(aspp_outchannels, num_classes, 1)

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
        H, W = x.size(2), x.size(3)

        low_level_features = self.backbone(x)

        if self.backbone.__class__.__name__ == 'MobileNetV2':
            feat1 = low_level_features[1]
            feat2 = low_level_features[2]
        else:
            feat1 = low_level_features['low_level']
            feat2 = low_level_features['out']

        global_feature = F.adaptive_avg_pool2d(feat2, (1, 1))
        msff_output = self.msff_block(feat2, global_feature)


        msff_output = F.interpolate(
            msff_output,
            size=feat1.size()[2:],
            mode='bilinear',
            align_corners=True
        )

        low_level_features = self.shortcut_conv(feat1)

        combined_features = torch.cat((msff_output, low_level_features), dim=1)
        combined_features = self.cat_conv(combined_features)

        output = self.cls_conv(combined_features)
        output = F.interpolate(
            output,
            size=(H, W),
            mode='bilinear',
            align_corners=True
        )

        return output

    def visualize_fusion_heatmaps(self, save_path=None):

        if hasattr(self.msff_block.fusion_block, 'visualize_heatmaps'):
            self.msff_block.fusion_block.visualize_heatmaps(save_path)
        else:
            print("Visualization is not enabled for this model.")


def create_msffnet_model(num_classes=2, backbone='mobilenetv2',
                         downsample_factor=16, pretrained=False,
                         enable_visualization=False):

    return MSFFNet(
        num_classes=num_classes,
        backbone=backbone,
        downsample_factor=downsample_factor,
        pretrained=pretrained,
        enable_visualization=enable_visualization
    )


if __name__ == '__main__':
    print("Testing MSFFNet...")

    model = create_msffnet_model(
        num_classes=2,
        backbone='mobilenetv2',
        downsample_factor=16,
        enable_visualization=True
    )

    input_tensor = torch.randn(2, 3, 512, 512)

    output = model(input_tensor)

    print(f"Input shape: {input_tensor.shape}")
    print(f"Output shape: {output.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    print("MSFFNet model test passed!")