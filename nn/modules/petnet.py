"""
PETNet: A YOLO-based prior enhanced transformer network for aerial image detection
Fully Corrected Implementation of the Backbone and Neck portions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))

class Conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=None, groups=1):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = Mish()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class DWConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=2):
        super().__init__()
        padding = kernel_size // 2
        self.dwconv = Conv(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels)
        self.pwconv = Conv(in_channels, out_channels, 1, 1)
    def forward(self, x):
        return self.pwconv(self.dwconv(x))

class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, shortcut=True):
        super().__init__()
        self.conv1 = Conv(in_channels, out_channels, 1, 1)
        self.conv2 = Conv(out_channels, out_channels, 3, 1)
        self.add = shortcut and in_channels == out_channels
    def forward(self, x):
        return x + self.conv2(self.conv1(x)) if self.add else self.conv2(self.conv1(x))

# ===================================== Prior Enhanced Transformer =====================================

class TEM(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, embed_dim // 2)
        self.act = Mish()
        self.fc2 = nn.Linear(embed_dim // 2, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        v = self.sigmoid(self.fc2(self.act(self.fc1(x))))
        return x * v

class FeedForward(nn.Module):
    def __init__(self, embed_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = embed_dim * 4
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.dwconv = Conv(hidden_dim, hidden_dim, 3, 1, groups=hidden_dim)
        self.act = Mish()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
    def forward(self, x, H, W):
        B, N, C = x.shape
        x = self.fc1(x)
        x = x.transpose(1, 2).reshape(B, -1, H, W)
        x = self.dwconv(x)
        x = x.reshape(B, -1, N).transpose(1, 2)
        x = self.act(x)
        x = self.fc2(x)
        return x

# ----------- Efficient Window Attention -----------

def window_partition(x, H, W, window_size):
    B, N, C = x.shape
    x = x.view(B, H, W, C)
    nh = H // window_size
    nw = W // window_size
    # Fallback: if spatial < window, use single window (global attention)
    if nh < 1 or nw < 1:
        window_size = min(H, W)
        nh = H // window_size
        nw = W // window_size
        assert nh > 0 and nw > 0, f"Feature map {H}x{W} too small for window attention."
    x = x[:, :nh * window_size, :nw * window_size, :]
    windows = x.unfold(1, window_size, window_size).unfold(2, window_size, window_size)
    windows = windows.contiguous().view(B, nh * nw, window_size * window_size, C)
    return windows, nh, nw, window_size

def window_merge(windows, nh, nw, window_size, H, W):
    B, num_windows, patch_size, C = windows.shape
    windows = windows.view(B, nh, nw, window_size, window_size, C)
    windows = windows.permute(0, 1, 3, 2, 4, 5).contiguous()
    x = windows.view(B, nh * window_size, nw * window_size, C)
    # Pad if needed to restore full H, W
    if x.shape[1] < H or x.shape[2] < W:
        pad = (0, 0, 0, W - x.shape[2], 0, H - x.shape[1])
        x = F.pad(x, (0, 0, 0, W - x.shape[2], 0, H - x.shape[1]))
    return x[:, :H, :W, :]

class WindowPETEncoder(nn.Module):
    def __init__(self, embed_dim, num_heads=4, window_size=16):
        super().__init__()
        self.default_window_size = window_size
        self.norm1 = nn.LayerNorm(embed_dim)
        self.tem = TEM(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(embed_dim, embed_dim)
        self.kv = nn.Linear(embed_dim, embed_dim * 2)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim)
    def forward(self, x, H, W, prior_attn=None):
        B, N, C = x.shape
        x = x + self.tem(self.norm1(x))
        x_norm = self.norm2(x)
        # Dynamically adjust window size
        win_size = min(self.default_window_size, H, W)
        windows, nh, nw, win_size = window_partition(x_norm, H, W, win_size)
        q = self.q(windows).reshape(B, nh * nw, win_size * win_size, self.num_heads, self.head_dim)
        kv = self.kv(windows).reshape(B, nh * nw, win_size * win_size, 2, self.num_heads, self.head_dim)
        k, v = kv[..., 0, :, :], kv[..., 1, :, :]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x_attn = (attn @ v).reshape(B, nh * nw, win_size * win_size, C)
        out_windows = self.proj(x_attn)
        out = window_merge(out_windows, nh, nw, win_size, H, W)
        out = out.view(B, H * W, C)
        out = out + self.ffn(self.norm3(out), H, W)
        return out, None


class PET(nn.Module):
    def __init__(self, in_channels, embed_dim=None, num_encoders=2, num_heads=4, window_size=16):
        super().__init__()
        if embed_dim is None: embed_dim = in_channels
        self.embed_dim = embed_dim
        self.patch_embed = DWConv(in_channels, embed_dim, kernel_size=3, stride=2)
        self.encoders = nn.ModuleList([WindowPETEncoder(embed_dim, num_heads, window_size) for _ in range(num_encoders)])
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
    def forward(self, x):
        B, C, H, W = x.shape
        x = self.patch_embed(x)
        _, _, H_new, W_new = x.shape
        x = x.flatten(2).transpose(1, 2)
        prior_attn = None
        for encoder in self.encoders:
            x, attn = encoder(x, H_new, W_new, prior_attn)
        x = x.transpose(1, 2).reshape(B, self.embed_dim, H_new, W_new)
        return self.upsample(x)

# ===================================== CSP & SPP Blocks =====================================

class CSPDark(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks=1, shortcut=True):
        super().__init__()
        self.shortcut = shortcut
        hidden_channels = out_channels // 2
        if shortcut:
            self.conv1 = Conv(in_channels, hidden_channels, 1, 1)
            self.conv2 = Conv(in_channels, hidden_channels, 1, 1)
            self.bottlenecks = nn.Sequential(*[Bottleneck(hidden_channels, hidden_channels, True) for _ in range(num_blocks)])
            self.conv3 = Conv(2 * hidden_channels, out_channels, 1, 1)
        else:
            self.conv1 = Conv(in_channels, hidden_channels, 1, 1)
            self.bottlenecks = nn.Sequential(*[Bottleneck(hidden_channels, hidden_channels, True) for _ in range(num_blocks)])
            self.conv3 = Conv(hidden_channels, out_channels, 1, 1)
    def forward(self, x):
        if self.shortcut:
            x1 = self.conv1(x)
            x2 = self.conv2(x)
            x2 = self.bottlenecks(x2)
            x_out = torch.cat([x2, x1], dim=1)
            return self.conv3(x_out)
        else:
            x = self.conv1(x)
            x = self.bottlenecks(x)
            return self.conv3(x)

class CSPSPP_PET(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = Conv(in_channels, hidden_channels, 1, 1)
        self.conv2 = Conv(in_channels, hidden_channels, 1, 1)
        self.pet = PET(hidden_channels, hidden_channels)
        self.conv3 = Conv(2 * hidden_channels, out_channels, 1, 1)
    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x2 = self.pet(x2)
        x = torch.cat([x1, x2], dim=1)
        return self.conv3(x)

class CSPDarkPET(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks=1):
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = Conv(in_channels, hidden_channels, 1, 1)
        self.pet = PET(hidden_channels, hidden_channels, num_encoders=num_blocks)
        self.conv2 = Conv(hidden_channels, out_channels, 1, 1)
    def forward(self, x):
        x = self.conv1(x)
        x = self.pet(x)
        return self.conv2(x)

# ===================================== PETNet Backbone =====================================

class PETNetBackbone(nn.Module):
    def __init__(self, in_channels=3, base_channels=16):
        super().__init__()
        c = base_channels
        self.stem = Conv(in_channels, c, 3, 1)
        self.b1_down = DWConv(c, c*2, 3, 2)
        self.b1 = CSPDark(c*2, c*2, num_blocks=1, shortcut=True)
        self.b2_down = DWConv(c*2, c*4, 3, 2)
        self.b2 = CSPDark(c*4, c*4, num_blocks=2, shortcut=True)
        self.b3_down = DWConv(c*4, c*8, 3, 2)
        self.b3 = CSPDark(c*8, c*8, num_blocks=2, shortcut=True)
        self.b4_down = DWConv(c*8, c*16, 3, 2)
        self.b4 = CSPDark(c*16, c*16, num_blocks=1, shortcut=True)
        self.b5_down = DWConv(c*16, c*32, 3, 2)
        self.b5 = CSPDark(c*32, c*32, num_blocks=1, shortcut=True)
        self.spp_pet = CSPSPP_PET(c*32, c*32)
    def forward(self, x):
        x = self.stem(x)
        b1 = self.b1(self.b1_down(x))    # 32
        b2 = self.b2(self.b2_down(b1))   # 64
        b3 = self.b3(self.b3_down(b2))   # 128
        b4 = self.b4(self.b4_down(b3))   # 256
        b5 = self.spp_pet(self.b5(self.b5_down(b4)))  # 512
        return b1, b2, b3, b4, b5

# ===================================== PETNet Neck =====================================

class PETNetNeck(nn.Module):
    def __init__(self, channels):
        super().__init__()
        c1, c2, c3, c4, c5 = channels

        # --- Top-down path (FPN) ---
        self.f5_conv = Conv(c5, c4, 1, 1)
        self.f4_up = nn.Upsample(scale_factor=2, mode='nearest')
        self.f4_csp = CSPDark(c4 * 2, c4, num_blocks=1, shortcut=False)
        self.f4_conv = Conv(c4, c3, 1, 1)

        self.f3_up = nn.Upsample(scale_factor=2, mode='nearest')
        self.f3_csp = CSPDark(c3 * 2, c3, num_blocks=1, shortcut=False)
        self.f3_conv = Conv(c3, c2, 1, 1)

        self.f2_up = nn.Upsample(scale_factor=2, mode='nearest')
        self.f2_csp = CSPDark(c2 * 2, c2, num_blocks=1, shortcut=False)
        self.f2_conv = Conv(c2, c1, 1, 1)

        self.f1_up = nn.Upsample(scale_factor=2, mode='nearest')
        self.f1_pet = CSPDarkPET(c1 * 2, c1, num_blocks=1)

        # --- Bottom-up path (PANet) ---
        self.p1_out = Conv(c1, c1, 1, 1)
        self.p2_down = DWConv(c1, c2, 3, 2)
        self.p2_csp = CSPDark(c2 * 2, c2, num_blocks=1, shortcut=False)
        self.p2_out = Conv(c2, c2, 1, 1)

        self.p3_down = DWConv(c2, c3, 3, 2)
        self.p3_csp = CSPDark(c3 * 2, c3, num_blocks=1, shortcut=False)
        self.p3_out = Conv(c3, c3, 1, 1)

        self.p4_down = DWConv(c3, c4, 3, 2)
        self.p4_csp = CSPDark(c4 * 2, c4, num_blocks=1, shortcut=False)
        self.p4_out = Conv(c4, c4, 1, 1)

        self.p5_down = DWConv(c4, c5, 3, 2)
        self.p5_csp = CSPDark(c5 + c4, c5, num_blocks=1, shortcut=False)
        self.p5_out = Conv(c5, c5, 1, 1)

    def forward(self, features):
        b1, b2, b3, b4, b5 = features
        # --- Top-down path ---
        f5 = self.f5_conv(b5)
        f4 = self.f4_csp(torch.cat([self.f4_up(f5), b4], 1))
        f3 = self.f3_csp(torch.cat([self.f3_up(self.f4_conv(f4)), b3], 1))
        f2 = self.f2_csp(torch.cat([self.f2_up(self.f3_conv(f3)), b2], 1))
        f1 = self.f1_pet(torch.cat([self.f1_up(self.f2_conv(f2)), b1], 1))
        # --- Bottom-up path ---
        p1 = self.p1_out(f1)
        p2_in = self.p2_down(p1)
        p2 = self.p2_csp(torch.cat([p2_in, f2], 1))
        p2_out = self.p2_out(p2)
        p3_in = self.p3_down(p2_out)
        p3 = self.p3_csp(torch.cat([p3_in, f3], 1))
        p3_out = self.p3_out(p3)
        p4_in = self.p4_down(p3_out)
        p4 = self.p4_csp(torch.cat([p4_in, f4], 1))
        p4_out = self.p4_out(p4)
        p5_in = self.p5_down(p4_out)
        p5 = self.p5_csp(torch.cat([p5_in, f5], 1))
        p5_out = self.p5_out(p5)
        return [p1, p2_out, p3_out, p4_out, p5_out]

# ===================================== Complete Model =====================================

class PETNet(nn.Module):
    def __init__(self, in_channels=3, base_channels=16):
        super().__init__()
        self.channels = [base_channels * 2 ** i for i in range(1, 6)]  # [32, 64, 128, 256, 512]
        self.backbone = PETNetBackbone(in_channels, base_channels)
        self.neck = PETNetNeck(self.channels)
    def forward(self, x):
        return self.neck(self.backbone(x))

# ===================== Testing =====================

# if __name__ == "__main__":
#     model = PETNet()
#     model.eval()
#     x = torch.randn(1, 3, 640, 640)
#     print("Testing PETNet with input shape:", x.shape)
    
#     with torch.no_grad():
#         p1, p2, p3, p4, p5 = model(x)
    
#     print("\nPETNet Backbone + Neck Implementation Successful!")
#     print("=" * 50)
#     print(f"Output P1 shape: {p1.shape}")
#     print(f"Output P2 shape: {p2.shape}")
#     print(f"Output P3 shape: {p3.shape}")
#     print(f"Output P4 shape: {p4.shape}")
#     print(f"Output P5 shape: {p5.shape}")
#     print("=" * 50)
