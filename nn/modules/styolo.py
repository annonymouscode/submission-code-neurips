import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# =====================================================
# Attention Modules (Unchanged)
# =====================================================
class CoordAttention(nn.Module):
    def __init__(self, in_channels, reduction=32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, in_channels // reduction)
        self.conv1 = nn.Conv2d(in_channels, mip, 1)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mip, in_channels, 1)
        self.conv_w = nn.Conv2d(mip, in_channels, 1)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return identity * a_w * a_h

class SELayer(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        w = F.adaptive_avg_pool2d(x, 1).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.se = SELayer(channels, reduction)
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        x_se = self.se(x)
        avg_pool = torch.mean(x_se, dim=1, keepdim=True)
        max_pool, _ = torch.max(x_se, dim=1, keepdim=True)
        s = self.spatial(torch.cat([avg_pool, max_pool], dim=1))
        return x_se * s

# =====================================================
# Window Attention & Swin Block (Corrected Implementation)
# =====================================================
def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads))
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1))
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            N, N, -1).permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = F.softmax(attn, dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(x)

class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, shift_size=0, mlp_ratio=4.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))
        self.window_size = window_size
        self.shift_size = shift_size

    def forward(self, x, H, W):
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)
        
        # Create attention mask for SW-MSA
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            img_mask = torch.zeros((1, H, W, 1), device=x.device)
            h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            shifted_x = x
            attn_mask = None

        x_windows = window_partition(shifted_x, self.window_size).view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)
        
        x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)) if self.shift_size > 0 else shifted_x
        x = x.view(B, L, C)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x

# =====================================================
# Backbone Modules (Updated)
# =====================================================
class PatchEmbedding(nn.Module):
    def __init__(self, in_ch=3, embed_dim=96, patch_size=4):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x)

class CAPatchMerging(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.ca = CoordAttention(2 * dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        x = torch.cat([x[:, 0::2, 0::2, :], x[:, 1::2, 0::2, :],
                       x[:, 0::2, 1::2, :], x[:, 1::2, 1::2, :]], -1)
        x = self.norm(x)
        x = self.reduction(x).permute(0, 3, 1, 2)
        x = self.ca(x)
        return x.flatten(2).transpose(1, 2)

class BasicLayer(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2)
            for i in range(depth)])

    def forward(self, x, H, W):
        for blk in self.blocks:
            x = blk(x, H, W)
        return x

class STCNetBackbone(nn.Module):
    # THE ONLY CHANGE IS HERE: window_size changed from 7 to 8
    def __init__(self, embed_dim=96, depths=[2, 2, 6], num_heads=[3, 6, 12], window_size=8):
        super().__init__()
        self.pe = PatchEmbedding(3, embed_dim)
        
        self.stage1 = BasicLayer(dim=embed_dim, depth=depths[0], num_heads=num_heads[0], window_size=window_size)
        self.merge1 = CAPatchMerging(embed_dim)
        
        self.stage2 = BasicLayer(dim=embed_dim * 2, depth=depths[1], num_heads=num_heads[1], window_size=window_size)
        self.merge2 = CAPatchMerging(embed_dim * 2)

        self.stage3 = BasicLayer(dim=embed_dim * 4, depth=depths[2], num_heads=num_heads[2], window_size=window_size)

    def forward(self, x):
        B, _, H, W = x.shape
        x = self.pe(x)
        H_pe, W_pe = H // 4, W // 4

        x = self.stage1(x, H_pe, W_pe)
        f1 = x

        x = self.merge1(x, H_pe, W_pe)
        H_m1, W_m1 = H_pe // 2, W_pe // 2
        
        x = self.stage2(x, H_m1, W_m1)
        f2 = x

        x = self.merge2(x, H_m1, W_m1)
        H_m2, W_m2 = H_m1 // 2, W_m1 // 2

        f3 = self.stage3(x, H_m2, W_m2)
        
        return [f1, f2, f3]

# =====================================================
# PANet Neck (Unchanged)
# =====================================================
class PANetNeck(nn.Module):
    def __init__(self, in_channels=[96, 192, 384], out_channels=256):
        super().__init__()
        self.reduce1 = nn.Conv2d(in_channels[0], out_channels, 1)
        self.reduce2 = nn.Conv2d(in_channels[1], out_channels, 1)
        self.reduce3 = nn.Conv2d(in_channels[2], out_channels, 1)
        self.upsample = nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False)
        self.cbam = CBAM(out_channels)
        self.se = SELayer(out_channels)
        self.down1 = nn.Conv2d(out_channels, out_channels, 3, 2, 1)
        self.down2 = nn.Conv2d(out_channels, out_channels, 3, 2, 1)

    def forward(self, feats):
        f1, f2, f3 = feats
        B = f1.size(0)

        # Dynamic reshaping
        L1, C1 = f1.shape[1:]
        H1, W1 = int(math.sqrt(L1)), int(math.sqrt(L1))
        f1 = f1.transpose(1, 2).reshape(B, C1, H1, W1)
        
        L2, C2 = f2.shape[1:]
        H2, W2 = int(math.sqrt(L2)), int(math.sqrt(L2))
        f2 = f2.transpose(1, 2).reshape(B, C2, H2, W2)

        L3, C3 = f3.shape[1:]
        H3, W3 = int(math.sqrt(L3)), int(math.sqrt(L3))
        f3 = f3.transpose(1, 2).reshape(B, C3, H3, W3)

        f1, f2, f3 = self.reduce1(f1), self.reduce2(f2), self.reduce3(f3)
        p5 = f3
        p4 = self.cbam(f2 + self.upsample(p5))
        p3 = self.se(f1 + self.upsample(p4))
        
        n4 = self.down1(p3) + p4
        n5 = self.down2(n4) + p5
        return [p3, n4, n5]

# =====================================================
# Final ST-YOLOA Feature Extractor
# =====================================================
class STYOLOA_FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = STCNetBackbone()
        self.neck = PANetNeck()

    def forward(self, x):
        features = self.backbone(x)
        pyramid = self.neck(features)
        return pyramid
    
# # =====================================================
# # Example run with 640x640 input
# # =====================================================
# if __name__ == "__main__":
#     model = STYOLOA_FeatureExtractor()
#     inp = torch.randn(1, 3, 640, 640)
#     feats = model(inp)
#     print("Feature maps for 640x640 input:")
#     for i, f in enumerate(feats):
#         print(f"  P{i+3} ->", f.shape)
