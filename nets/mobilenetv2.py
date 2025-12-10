import math
import torch
import torch.nn as nn
from models.FDConv_initialversion import FDConv

BatchNorm2d = nn.BatchNorm2d

def get_fdconv_config(inp, oup, kernel_size, stride, padding, dilation=1):  # 添加 dilation 参数，默认值为 1
    return FDConv(
        inp, oup, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,  # 传递 dilation
        kernel_num=2,
        att_multi=1.0,
        ksm_only_kernel_att=True,
        use_ksm_local=True,
        use_fbm_if_k_in=[3],
        fbm_cfg={
            'k_list': [2, 4, 8],
            'lowfreq_att': False,
            'fs_feat': 'feat',
            'act': 'sigmoid',
            'spatial': 'conv',
            'spatial_group': 1,
            'spatial_kernel': 3,
            'init': 'zero',
            'global_selection': False,
        }
    )


def get_conv_bn(inp, oup, stride, use_fdconv=False):
    conv_layer = get_fdconv_config(inp, oup, kernel_size=3, stride=stride, padding=1) if use_fdconv \
                 else nn.Conv2d(inp, oup, 3, stride, 1, bias=False)
    return nn.Sequential(
        conv_layer,
        BatchNorm2d(oup),
        nn.ReLU6(inplace=True)
    )

def get_conv_1x1_bn(inp, oup, use_fdconv=False):
    conv_layer = get_fdconv_config(inp, oup, kernel_size=1, stride=1, padding=0) if use_fdconv \
                 else nn.Conv2d(inp, oup, 1, 1, 0, bias=False)
    return nn.Sequential(
        conv_layer,
        BatchNorm2d(oup),
        nn.ReLU6(inplace=True)
    )

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio, use_fdconv=False):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        hidden_dim = round(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup

        if expand_ratio == 1:
            self.conv = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                get_conv_1x1_bn(hidden_dim, oup, use_fdconv=use_fdconv)[0],
                BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                get_conv_1x1_bn(inp, hidden_dim, use_fdconv=use_fdconv)[0],
                BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                get_conv_1x1_bn(hidden_dim, oup, use_fdconv=use_fdconv)[0],
                BatchNorm2d(oup),
            )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class MobileNetV2(nn.Module):
    def __init__(self, n_class=1000, input_size=224, width_mult=1., use_fdconv=True):
        super(MobileNetV2, self).__init__()
        block = InvertedResidual
        input_channel = 32
        last_channel = 1280
        fdconv_start_channel = 64  # 仅在通道数 ≥ 64 时启用 FDConv

        interverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        assert input_size % 32 == 0
        input_channel = int(input_channel * width_mult)
        self.last_channel = int(last_channel * width_mult) if width_mult > 1.0 else last_channel

        # stem layer
        self.features = [get_conv_bn(3, input_channel, 2, use_fdconv=False)]

        # inverted residual blocks
        for t, c, n, s in interverted_residual_setting:
            output_channel = int(c * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                use_fd = use_fdconv and input_channel >= fdconv_start_channel
                self.features.append(block(input_channel, output_channel, stride, expand_ratio=t, use_fdconv=use_fd))
                input_channel = output_channel

        self.features.append(get_conv_1x1_bn(input_channel, self.last_channel, use_fdconv=use_fdconv))
        self.features = nn.Sequential(*self.features)

        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.last_channel, n_class),
        )

        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = x.mean(3).mean(2)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if hasattr(m, 'weight') and m.weight is not None:
                    n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    m.weight.data.normal_(0, math.sqrt(2. / n))
                    if m.bias is not None:
                        m.bias.data.zero_()
            elif isinstance(m, FDConv):
                continue
            elif isinstance(m, BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                n = m.weight.size(1)
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()

def mobilenetv2(pretrained=False, use_fdconv=True, **kwargs):
    model = MobileNetV2(n_class=1000, use_fdconv=use_fdconv, **kwargs)
    if pretrained:
        model.load_state_dict(torch.load('model_data/mobilenet_v2.pth.tar'), strict=False)
    return model
