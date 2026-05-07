import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNMish(nn.Module):
    """Convolution -> BatchNorm -> Mish Activation Block"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.Mish()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class CSPDarkBlock(nn.Module):
    """CSP-Darknet Block from YOLOv4 with adjustable stride"""
    def __init__(self, in_channels, hidden_channels, num_blocks, stride=2):
        super().__init__()
        self.downsample_conv = ConvBNMish(in_channels, hidden_channels, 3, stride=stride)
        self.split_conv0 = ConvBNMish(hidden_channels, hidden_channels // 2, 1)
        self.split_conv1 = ConvBNMish(hidden_channels, hidden_channels // 2, 1)
        self.blocks_conv = nn.Sequential(*[
            nn.Sequential(
                ConvBNMish(hidden_channels // 2, hidden_channels // 2, 1),
                ConvBNMish(hidden_channels // 2, hidden_channels // 2, 3)
            ) for _ in range(num_blocks)
        ])
        self.concat_conv = ConvBNMish(hidden_channels, hidden_channels, 1)

    def forward(self, x):
        x = self.downsample_conv(x)
        x0 = self.split_conv0(x)
        x1 = self.split_conv1(x)
        for block in self.blocks_conv:
            x1 = x1 + block(x1)
        x = torch.cat([x0, x1], dim=1)
        x = self.concat_conv(x)
        return x


class MHSA(nn.Module):
    """Multi-Head Self-Attention Layer"""
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Conv1d(dim, dim * 3, kernel_size=1, bias=False)
        self.pos_emb = nn.Parameter(torch.randn(1, 100, dim))  # Pos emb for max seq len
        self.proj = nn.Conv1d(dim, dim, kernel_size=1)
        self.act = nn.Mish()

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.view(B, C, H * W)
        x_flat = x_flat + self.pos_emb[:, :H*W, :].permute(0, 2, 1)

        qkv = self.qkv(x_flat)
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(B, self.num_heads, self.head_dim, H * W)
        k = k.view(B, self.num_heads, self.head_dim, H * W)
        v = v.view(B, self.num_heads, self.head_dim, H * W)

        attn = torch.einsum('bncl,bncm->bnlm', q, k) * self.scale
        attn = attn.softmax(dim=-1)

        out = torch.einsum('bnlm,bncm->bncl', attn, v)
        out = out.contiguous().view(B, C, H * W)

        out = self.proj(out)
        out = self.act(out)
        out = out.view(B, C, H, W)
        return out


class MHSADarkBlock(nn.Module):
    """MHSA-Darknet Block for P7 stage with adjustable stride"""
    def __init__(self, in_channels, hidden_channels, num_layers=7, stride=2):
        super().__init__()
        self.downsample_conv = ConvBNMish(in_channels, hidden_channels, 3, stride=stride)
        self.split_conv0 = ConvBNMish(hidden_channels, hidden_channels // 2, 1)
        self.split_conv1 = ConvBNMish(hidden_channels, hidden_channels // 2, 1)
        self.mhsa_layers = nn.Sequential(*[MHSA(hidden_channels // 2) for _ in range(num_layers)])
        self.concat_conv = ConvBNMish(hidden_channels, hidden_channels, 1)

    def forward(self, x):
        x = self.downsample_conv(x)
        x0 = self.split_conv0(x)
        x1 = self.split_conv1(x)
        x1 = self.mhsa_layers(x1)
        x = torch.cat([x0, x1], dim=1)
        x = self.concat_conv(x)
        return x


class BiFPN(nn.Module):
    """Fixed BiFPN Neck — safely outputs a list of tensors"""
    def __init__(self, channels=256, epsilon=1e-4):
        super().__init__()
        self.epsilon = epsilon

        # Conv layers for feature processing
        self.conv6_up = ConvBNMish(channels, channels, 3)
        self.conv5_up = ConvBNMish(channels, channels, 3)
        self.conv4_up = ConvBNMish(channels, channels, 3)
        self.conv3_up = ConvBNMish(channels, channels, 3)
        self.conv4_down = ConvBNMish(channels, channels, 3)
        self.conv5_down = ConvBNMish(channels, channels, 3)
        self.conv6_down = ConvBNMish(channels, channels, 3)
        self.conv7_down = ConvBNMish(channels, channels, 3)

        # Learnable weights
        self.w1 = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.w2 = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
        self.w3 = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
        self.w4 = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)

        # Input convs
        self.p3_conv = ConvBNMish(512, channels, 1)
        self.p4_conv = ConvBNMish(1024, channels, 1)
        self.p5_conv = ConvBNMish(1024, channels, 1)
        self.p6_conv = ConvBNMish(1024, channels, 1)
        self.p7_conv = ConvBNMish(1024, channels, 1)

    def forward(self, p3, p4, p5, p6, p7):
        p3_in, p4_in, p5_in, p6_in, p7_in = (
            self.p3_conv(p3), self.p4_conv(p4), self.p5_conv(p5),
            self.p6_conv(p6), self.p7_conv(p7)
        )

        # Top-down pathway
        w = F.relu(self.w1); w = w / (w.sum() + self.epsilon)
        p6_td = self.conv6_up(w[0] * p6_in + w[1] * F.interpolate(p7_in, size=p6_in.shape[-2:], mode='nearest'))

        w = F.relu(self.w2); w = w / (w.sum() + self.epsilon)
        p5_td = self.conv5_up(w[0] * p5_in + w[1] * F.interpolate(p6_td, size=p5_in.shape[-2:], mode='nearest') + w[2] * F.interpolate(p7_in, size=p5_in.shape[-2:], mode='nearest'))

        w = F.relu(self.w3); w = w / (w.sum() + self.epsilon)
        p4_td = self.conv4_up(w[0] * p4_in + w[1] * F.interpolate(p5_td, size=p4_in.shape[-2:], mode='nearest') + w[2] * F.interpolate(p6_td, size=p4_in.shape[-2:], mode='nearest'))

        w = F.relu(self.w4); w = w / (w.sum() + self.epsilon)
        p3_out = self.conv3_up(w[0] * p3_in + w[1] * F.interpolate(p4_td, size=p3_in.shape[-2:], mode='nearest') + w[2] * F.interpolate(p5_td, size=p3_in.shape[-2:], mode='nearest'))

        # Bottom-up pathway (safe interpolation for matching)
        w = F.relu(self.w4); w = w / (w.sum() + self.epsilon)
        p4_out = self.conv4_down(w[0] * p4_in + w[1] * F.interpolate(p3_out, size=p4_in.shape[-2:], mode='area') + w[2] * p4_td)

        w = F.relu(self.w3); w = w / (w.sum() + self.epsilon)
        p5_out = self.conv5_down(w[0] * p5_in + w[1] * F.interpolate(p4_out, size=p5_in.shape[-2:], mode='area') + w[2] * p5_td)

        w = F.relu(self.w2); w = w / (w.sum() + self.epsilon)
        p6_out = self.conv6_down(w[0] * p6_in + w[1] * F.interpolate(p5_out, size=p6_in.shape[-2:], mode='area') + w[2] * p6_td)

        w = F.relu(self.w1); w = w / (w.sum() + self.epsilon)
        p7_out = self.conv7_down(w[0] * p7_in + w[1] * F.interpolate(p6_out, size=p7_in.shape[-2:], mode='area'))

        # ✅ Return a mutable list instead of tuple
        return [p3_out, p4_out, p5_out, p6_out, p7_out]


class ViTYOLO(nn.Module):
    """Final Combined ViT-YOLO model"""
    def __init__(self, channels=256):
        super().__init__()
        self.p0 = nn.Sequential(
            ConvBNMish(3, 32, 3, stride=1),
            ConvBNMish(32, 64, 3, stride=2),
        )
        self.p1 = CSPDarkBlock(64, 128, num_blocks=1, stride=2)
        self.p2 = CSPDarkBlock(128, 256, num_blocks=3, stride=2)
        self.p3 = CSPDarkBlock(256, 512, num_blocks=15, stride=2)
        self.p4 = CSPDarkBlock(512, 1024, num_blocks=15, stride=2)
        self.p5 = CSPDarkBlock(1024, 1024, num_blocks=7, stride=2)
        self.p6 = CSPDarkBlock(1024, 1024, num_blocks=7, stride=1)  # Changed stride to 1 here
        self.p7 = MHSADarkBlock(1024, 1024, num_layers=7, stride=1)  # Changed stride to 1 here

        self.neck = BiFPN(channels=channels)

    def forward(self, x):
        p0_out = self.p0(x)
        p1_out = self.p1(p0_out)
        p2_out = self.p2(p1_out)
        p3_out = self.p3(p2_out)
        p4_out = self.p4(p3_out)
        p5_out = self.p5(p4_out)
        p6_out = self.p6(p5_out)
        p7_out = self.p7(p6_out)

        return self.neck(p3_out, p4_out, p5_out, p6_out, p7_out)


# # --- Dummy Forward Pass ---
# if __name__ == '__main__':
#     input_image = torch.randn(1, 3, 640, 640)
#     print(f"Input image shape: {input_image.shape}\n")

#     model = ViTYOLO(channels=256)
#     model.eval()

#     with torch.no_grad():
#         output_features = model(input_image)

#     print("--- Output Feature Shapes from ViT-YOLO Model ---")
#     for idx, f in enumerate(output_features, 3):
#         print(f"P{idx} out shape: {f.shape}")
