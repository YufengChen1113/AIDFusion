import torch
import torch.nn as nn
import torch.nn.functional as F
from resnet import resnet18
from MSSA import MSRT

up_kwargs = {'mode': 'bilinear', 'align_corners': True}

class S2M(nn.Module):
    def __init__(self, channels, r=4):
        super(S2M, self).__init__()
        inter_channels = int(channels // r)
        self.local_att = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
        )
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )
        self.sigmoid = nn.Sigmoid()
        self.conv_block = nn.BatchNorm2d(channels)
    def forward(self, x):
        # spatial attention
        local_w = self.local_att(x)  ## local attention
        ## channel attention
        global_w = self.global_att(x)
        mask = self.sigmoid(local_w * global_w)
        masked_feature = mask * x
        output = self.conv_block(masked_feature)
        return output

class SFP(nn.Module):
    def __init__(self, channels, img=False):
        super(SFP, self).__init__()
        self.mask = S2M(channels[0])
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels=channels[0], out_channels=channels[1], kernel_size=3, padding=1),
            nn.Tanh(),
        )
    def forward(self, x):
        x = self.mask(x)
        return (self.conv_block(x) + 1) / 2

class Prediction(nn.Module):
    def __init__(self, channels):
        super(Prediction, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels=channels[0], out_channels=channels[1], kernel_size=3, padding=1),
            # FANLayer_Conv(channels[0], channels[1], kernel_size=3),
            nn.Tanh(),
        )
    def forward(self, x):
        return (self.conv_block(x) + 1) / 2

# MPSA
class BasicConv_(nn.Module):
    def __init__(
        self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False,
    ):
        super(BasicConv_, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes,out_planes,kernel_size=kernel_size,stride=stride,padding=padding,dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.bn = (
            nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True)
            if bn
            else None
        )
        self.relu = nn.ReLU() if relu else None
    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x
class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat(
            (torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1
        )
class FE(nn.Module):
    def __init__(self):
        super(FE, self).__init__()
        kernel_size = 3
        self.compress = ChannelPool()
        self.spatial = nn.Sequential(
            BasicConv_(2, 2, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False),
            nn.Conv2d(2, 2, kernel_size=(7, 1), padding=(3, 0), groups=2),
            nn.Conv2d(2, 2, kernel_size=(1, 7), padding=(0, 3), groups=2),
        )
        self.ch = nn.Conv2d(2, 1, kernel_size=1, padding=0)
    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.ch(self.spatial(x_compress) + x_compress)
        scale = torch.sigmoid_(x_out)
        return x * scale
def compute_featuremap_entropy(feature_maps: torch.Tensor, bins: int = 50) -> torch.Tensor:
    B, C, H, W = feature_maps.shape
    flattened = feature_maps.view(B, -1)
    min_vals = flattened.min(dim=-1, keepdim=True)[0]
    max_vals = flattened.max(dim=-1, keepdim=True)[0]
    normalized = (flattened - min_vals) / (max_vals - min_vals + 1e-9)
    bin_indices = torch.floor(normalized * bins).long()
    bin_indices = torch.clamp(bin_indices, 0, bins - 1)
    hist = torch.zeros((B, bins), device=feature_maps.device)
    hist.scatter_add_(
        dim=-1,
        index=bin_indices,
        src=torch.ones_like(bin_indices, dtype=torch.float32)
    )
    prob = hist / (C * H * W) + 1e-9
    entropy = - (prob * torch.log2(prob)).sum(dim=-1)
    return entropy
class MPSA(nn.Module):
    def __init__(self, gate_channels):
        super(MPSA, self).__init__()
        self.ChannelGateH = FE()
        self.ChannelGateW = FE()
        self.SpatialGate = FE()
    def forward(self, x):
        B, C, _, _ = x.size()
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_out1 = self.ChannelGateH(x_perm1)
        x_out11 = x_out1.permute(0, 2, 1, 3).contiguous()
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_out2 = self.ChannelGateW(x_perm2)
        x_out21 = x_out2.permute(0, 3, 2, 1).contiguous()
        x_out = self.SpatialGate(x)
        w1 = compute_featuremap_entropy(x_out)
        w2 = compute_featuremap_entropy(x_out11)
        w3 = compute_featuremap_entropy(x_out21)
        w = w1 + w2 + w3
        x_out = ((1-(w1 / w)).view(B, 1, 1, 1)) * x_out + ((1-(w2 / w)).view(B, 1, 1, 1)) * x_out11 + ((1-(w3 / w)).view(B, 1, 1, 1)) * x_out21
        return x_out

class OutS(nn.Module):
    def __init__(self, channels=64):
        super(OutS, self).__init__()
        self.SA = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels),
            nn.BatchNorm2d(channels),
        )
    def forward(self, x1, x2):
        out = self.SA(x1 + x2)
        out = torch.max(out, 1)[0].unsqueeze(1) + torch.mean(out, 1).unsqueeze(1)
        return out
class OutC(nn.Module):
    def __init__(self, channels=64):
        super(OutC, self).__init__()
        self.CA = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels//2, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels//2),
            nn.Sigmoid(),
        )
    def forward(self, x1, x2):
        out = self.CA(torch.cat([x1, x2], dim=1))
        return out
class MMFM(nn.Module):
    def __init__(self, channels=64, r=4):
        super(MMFM, self).__init__()
        self.SE = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            MPSA(channels),
        )

        self.CE = nn.Sequential(
            nn.Conv2d(channels*2+1, channels*2+1, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels*2+1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels*2+1, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            MPSA(channels),
        )

        self.FuseC = nn.Sequential(
            nn.Conv2d(channels*2, channels*2, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels*2, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            MPSA(channels),
        )

        self.FuseS = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            MPSA(channels),
        )

        self.OutC = OutC(channels*2)
        self.OutS = OutS(channels)

        self.SA1 = MSRT(channels)
        self.SA2 = MSRT(channels)
    def forward(self, x1, x2, x3):
        B, c, _, _ = x1.shape

        x3 = F.interpolate(x3, size=[x1.size(2), x1.size(3)], mode='bilinear', align_corners=True)
        FuseS1 = self.SE(x1 + x2 + x3)
        FuseC1 = self.CE(torch.cat([x1, x2, x3], dim=1))

        FuseSC12 = self.FuseC(torch.cat([FuseS1, FuseC1], dim=1))
        FuseCS12 = self.FuseS(FuseS1 + FuseC1)

        outC = self.OutC(FuseSC12, FuseCS12)
        outS = self.OutS(FuseSC12, FuseCS12)

        out = (self.SA1(x1) + self.SA2(x2) + (x3)) * outC + outS

        return out
class MMFM_(nn.Module):
    def __init__(self, channels=64, r=4):
        super(MMFM_, self).__init__()
        self.SE = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            MPSA(channels),
        )

        self.CE = nn.Sequential(
            nn.Conv2d(channels*2, channels*2, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels*2, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            MPSA(channels),
        )

        self.FuseC = nn.Sequential(
            nn.Conv2d(channels*2, channels*2, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels*2, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            MPSA(channels),
        )

        self.FuseS = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            MPSA(channels),
        )

        self.OutC = OutC(channels*2)
        self.OutS = OutS(channels)

        self.SA1 = MSRT(channels)
        self.SA2 = MSRT(channels)
    def forward(self, x1, x2):
        B, c, _, _ = x1.shape
        FuseS1 = self.SE(x1 + x2)
        FuseC1 = self.CE(torch.cat([x1, x2], dim=1))

        FuseSC12 = self.FuseC(torch.cat([FuseS1, FuseC1], dim=1))
        FuseCS12 = self.FuseS(FuseS1 + FuseC1)

        outC = self.OutC(FuseSC12, FuseCS12)
        outS = self.OutS(FuseSC12, FuseCS12)

        out = (self.SA1(x1) + self.SA2(x2)) * outC + outS
        return out

class FAConv(nn.Module):
    def __init__(self, input_dim, output_dim, kernel_size=1, bias=True, with_gate=True, pool=False):
        super(FAConv, self).__init__()
        self.input_linear_p = nn.Conv2d(input_dim, output_dim // 4, kernel_size=kernel_size, stride=1, padding=kernel_size//2, bias=bias)
        self.input_linear_g = nn.Conv2d(input_dim, (output_dim - output_dim // 2), kernel_size=kernel_size, stride=1, padding=kernel_size//2)
        self.activation = nn.GELU()
        if with_gate:
            self.gate = nn.Parameter(torch.randn(1, dtype=torch.float32))
        if pool:
            self.pool = nn.AdaptiveAvgPool2d(1)
    def forward(self, src):
        if not hasattr(self, 'pool'):
            src = src
        else:
            src = self.pool(src)
        g = self.activation(self.input_linear_g(src))
        p = self.input_linear_p(src)

        if not hasattr(self, 'gate'):
            output = torch.cat((torch.cos(p), torch.sin(p), g), dim=1)
        else:
            gate = torch.sigmoid(self.gate)
            output = torch.cat((gate * torch.cos(p), gate * torch.sin(p), (1 - gate) * g), dim=1)
        return output

class AIDFusion(nn.Module):
    def __init__(self, n_classes):
        super(AIDFusion, self).__init__()
        self.dims = [8, 16, 24, 32, 40]

        resnet = resnet18(pretrained=False, in_channel=3)
        self.firstconv_rgb = resnet.conv1
        self.firstbn_rgb = resnet.bn1
        self.firstrelu_rgb = resnet.relu
        self.firstmaxpool_rgb = resnet.maxpool
        self.encoder_rgb1 = resnet.layer1
        self.encoder_rgb2 = resnet.layer2
        self.encoder_rgb3 = resnet.layer3
        self.encoder_rgb4 = resnet.layer4

        resnet2 = resnet18(pretrained=False, in_channel=1)
        self.firstconv_ir = resnet2.conv1
        self.firstbn_ir = resnet2.bn1
        self.firstrelu_ir = resnet2.relu
        self.firstmaxpool_ir = resnet2.maxpool
        self.encoder_ir1 = resnet2.layer1
        self.encoder_ir2 = resnet2.layer2
        self.encoder_ir3 = resnet2.layer3
        self.encoder_ir4 = resnet2.layer4

        self.fuse5 = MMFM_(self.dims[4])
        self.fuse4 = MMFM(self.dims[3])
        self.fuse3 = MMFM(self.dims[2])
        self.fuse2 = MMFM(self.dims[1])
        self.fuse1 = MMFM(self.dims[0])

        self.pred_fusion = Prediction([self.dims[0], 1])
        self.pred_fusion2 = Prediction([self.dims[0], 1])
        self.pred_fusion3 = Prediction([self.dims[1], 1])
        self.pred_fusion4 = Prediction([self.dims[2], 1])
        self.pred_fusion5 = Prediction([self.dims[3], 1])

        self.pred_vi = nn.Sequential(
            nn.BatchNorm2d(self.dims[0]),
            FAConv(self.dims[0], self.dims[0], kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(self.dims[0]),
            FAConv(self.dims[0], self.dims[0], kernel_size=3),
            SFP([self.dims[0], 1])
        )
        self.pred_ir = nn.Sequential(
            nn.BatchNorm2d(self.dims[0]),
            FAConv(self.dims[0], self.dims[0], kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(self.dims[0]),
            FAConv(self.dims[0], self.dims[0], kernel_size=3),
            SFP([self.dims[0], 1])
        )

        self.up2x = nn.UpsamplingBilinear2d(scale_factor=2)
        self.Decoder5 = nn.Sequential(
            nn.BatchNorm2d(self.dims[4]),
            FAConv(self.dims[4], self.dims[3], kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(self.dims[3]),
            FAConv(self.dims[3], self.dims[3], kernel_size=3),
        )
        self.Decoder4 = nn.Sequential(
            nn.BatchNorm2d(self.dims[3]),
            FAConv(self.dims[3], self.dims[2], kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(self.dims[2]),
            FAConv(self.dims[2], self.dims[2], kernel_size=3),
        )
        self.Decoder3 = nn.Sequential(
            nn.BatchNorm2d(self.dims[2]),
            FAConv(self.dims[2], self.dims[1], kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(self.dims[1]),
            FAConv(self.dims[1], self.dims[1], kernel_size=3),
        )
        self.Decoder2 = nn.Sequential(
            nn.BatchNorm2d(self.dims[1]),
            FAConv(self.dims[1], self.dims[0], kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(self.dims[0]),
            FAConv(self.dims[0], self.dims[0], kernel_size=3),
        )
        self.Decoder1 = nn.Sequential(
            nn.BatchNorm2d(self.dims[0]),
            FAConv(self.dims[0], self.dims[0], kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(self.dims[0]),
            FAConv(self.dims[0], self.dims[0], kernel_size=3),
        )

    def forward(self, rgb, depth):
        rgb = rgb
        thermal = depth[:, :1, ...]

        ######################################################################
        rgb1 = (self.firstrelu_rgb(self.firstbn_rgb(self.firstconv_rgb(rgb))))
        rgb2 = (self.encoder_rgb1(self.firstmaxpool_rgb(rgb1)))
        rgb3 = (self.encoder_rgb2(rgb2))
        rgb4 = (self.encoder_rgb3(rgb3))
        rgb5 = (self.encoder_rgb4(rgb4))

        thermal1 = (self.firstrelu_ir(self.firstbn_ir(self.firstconv_ir(thermal))))
        thermal2 = (self.encoder_ir1(self.firstmaxpool_ir(thermal1)))
        thermal3 = (self.encoder_ir2(thermal2))
        thermal4 = (self.encoder_ir3(thermal3))
        thermal5 = (self.encoder_ir4(thermal4))

        # Feature fusion
        fused_f5 = self.fuse5(rgb5, thermal5)
        pred5 = (self.Decoder5(fused_f5))
        fused_img5 = self.pred_fusion5(pred5)
        fused_f4 = self.fuse4(rgb4, thermal4, fused_img5) + self.up2x(pred5)
        pred4 = (self.Decoder4(fused_f4))
        fused_img4 = self.pred_fusion4(pred4)
        fused_f3 = self.fuse3(rgb3, thermal3, fused_img4) + self.up2x(pred4)
        pred3 = (self.Decoder3(fused_f3))
        fused_img3 = self.pred_fusion3(pred3)
        fused_f2 = self.fuse2(rgb2, thermal2, fused_img3) + self.up2x(pred3)
        pred2 = (self.Decoder2(fused_f2))
        fused_img2 = self.pred_fusion2(pred2)
        fused_f1 = self.fuse1(rgb1, thermal1, fused_img2) + self.up2x(pred2)
        pred1 = self.Decoder1(fused_f1)

        vi_img = self.pred_vi(fused_f1)
        ir_img = self.pred_ir(fused_f1)
        fused_img = self.pred_fusion(pred1)

        return fused_img, vi_img, ir_img, fused_img2, fused_img3, fused_img4, fused_img5
