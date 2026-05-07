"""
YOLO SM
"""


import torch
import torch.nn as nn
import torch.nn.functional as F

class HardSwish(nn.Module):
    def forward(self, x):
        return x * F.relu6(x + 3, inplace=True) / 6


class HardSigmoid(nn.Module):
    def forward(self, x):
        return F.relu6(x + 3, inplace=True) / 6


class PdUnit(nn.Module):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=dilation, dilation=dilation,
                      groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            HardSwish()
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            HardSwish()
        )
    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class DCM(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        dilations = [7, 5, 3, 1]
        self.pd_units = nn.ModuleList([PdUnit(in_channels, in_channels, d) for d in dilations])
        self.conv_1x1 = nn.Conv2d(in_channels*(len(dilations)+1), in_channels, 1)
        self.bn = nn.BatchNorm2d(in_channels)
        self.act = HardSwish()
    def forward(self, x):
        features = [x] + [unit(x) for unit in self.pd_units]
        return self.act(self.bn(self.conv_1x1(torch.cat(features, dim=1))))


def window_partition(x, window_size):
    B, C, H, W = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    x = F.pad(x, (0, pad_w, 0, pad_h))
    H_pad, W_pad = H + pad_h, W + pad_w
    x = x.view(B, C, H_pad // window_size, window_size, W_pad // window_size, window_size)
    x = x.permute(0, 2, 4, 1, 3, 5).contiguous()  # B, nh, nw, C, ws, ws
    x = x.view(-1, C, window_size, window_size)
    return x, H_pad, W_pad


def window_merge(windows, H_pad, W_pad, window_size, B, C):
    nh = H_pad // window_size
    nw = W_pad // window_size
    x = windows.view(B, nh, nw, C, window_size, window_size)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    x = x.view(B, C, nh * window_size, nw * window_size)
    x = x[:, :, :H_pad, :W_pad]
    return x


class WindowedSpatialAttention(nn.Module):
    def __init__(self, window_size=8):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 3, padding=1, bias=False)
        self.act = HardSigmoid()
        self.window_size = window_size
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn_map = torch.cat([avg_out, max_out], dim=1)
        attn_windows, H_pad, W_pad = window_partition(attn_map, self.window_size)
        attn_windows = self.act(self.conv(attn_windows))
        attn_map = window_merge(attn_windows, H_pad, W_pad, self.window_size, x.size(0), 1)
        return attn_map * x


class SAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        t = int(abs((torch.log2(torch.tensor(channels, dtype=torch.float32)) * 2).item()))
        k = max(t if t % 2 else t + 1, 3)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.hard_sigmoid = HardSigmoid()
        self.spatial_attn = WindowedSpatialAttention(window_size=8)
    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.avg_pool(x).view(b, 1, c)
        max_out = self.max_pool(x).view(b, 1, c)
        channel_att = self.hard_sigmoid(self.conv1d(avg_out + max_out)).view(b, c, 1, 1)
        x = x * channel_att
        x = self.spatial_attn(x)
        return x

class MC(nn.Module):
    """Maximum Pooling and Convolutional Downsampling Module."""
    def __init__(self, in_channels, out_channels_half):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels, out_channels_half, 1, bias=False),
            nn.BatchNorm2d(out_channels_half), HardSwish()
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels_half, 1, bias=False),
            nn.BatchNorm2d(out_channels_half), HardSwish(),
            nn.Conv2d(out_channels_half, out_channels_half, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels_half), HardSwish()
        )
    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch2(x)], dim=1)

def channel_shuffle(x, groups):
    b, c, h, w = x.size()
    channels_per_group = c // groups
    x = x.view(b, groups, channels_per_group, h, w).permute(0, 2, 1, 3, 4).contiguous()
    return x.view(b, -1, h, w)

class GSConv2D(nn.Module):
    """Ghost Shuffle Convolution."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        c_mid = out_channels // 2
        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_channels, c_mid, 1, 1, bias=False),
            nn.BatchNorm2d(c_mid), HardSwish()
        )
        self.cheap_op = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid), HardSwish()
        )
    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_op(x1)
        out = torch.cat([x1, x2], dim=1)
        return channel_shuffle(out, 2)

class GSBottleneck(nn.Module):
    """Ghost Shuffle Bottleneck with residual connection."""
    def __init__(self, channels):
        super().__init__()
        self.convs = nn.Sequential(
            GSConv2D(channels, channels),
            SAM(channels),
            GSConv2D(channels, channels)
        )
    def forward(self, x):
        return x + self.convs(x)

class SPP_uav(nn.Module):
    """Spatial Pyramid Pooling."""
    def __init__(self, c1, c2, k=(5, 9, 13)):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = nn.Sequential(nn.Conv2d(c1, c_, 1, 1, bias=False), nn.BatchNorm2d(c_), HardSwish())
        self.cv2 = nn.Sequential(nn.Conv2d(c_ * (len(k) + 1), c2, 1, 1, bias=False), nn.BatchNorm2d(c2), HardSwish())
        self.m = nn.ModuleList([nn.MaxPool2d(x, 1, x // 2) for x in k])
    def forward(self, x):
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))

# --- Corrected Backbone and Neck ---

class DCMNet_Corrected(nn.Module):
    """Corrected backbone that outputs features from 3 different scales."""
    def __init__(self, input_channels=3):
        super().__init__()
        # Using channel numbers that align with a typical YOLO architecture
        self.stem = nn.Sequential(nn.Conv2d(input_channels, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), HardSwish())
        self.s1 = nn.Sequential(GSBottleneck(16), DCM(16))
        self.mc1 = MC(16, 24)  # out: 48 channels, res /4
        
        self.s2 = nn.Sequential(GSBottleneck(48), DCM(48))  # C3 output (for /8 resolution)
        self.mc2 = MC(48, 48)  # out: 96 channels, res /8
        
        self.s3 = nn.Sequential(GSBottleneck(96), DCM(96))  # C4 output (for /16 resolution)
        self.mc3 = MC(96, 64)  # out: 128 channels, res /16
        
        self.s4 = nn.Sequential(GSBottleneck(128), DCM(128)) # C5 output (for /32 resolution)

    def forward(self, x):
        x = self.stem(x) # /2
        x = self.s1(x)
        x = self.mc1(x)
        c3 = self.s2(x)  # /8 resolution features
        x = self.mc2(c3)
        c4 = self.s3(x)  # /16 resolution features
        x = self.mc3(c4)
        c5 = self.s4(x)  # /32 resolution features
        return c3, c4, c5

class GMF_Corrected(nn.Module):
    """Corrected Ghost Multi-scale Feature neck with PAN structure."""
    def __init__(self, c3_in=48, c4_in=96, c5_in=128, neck_c=64):
        super().__init__()
        # SAM layers for each input from backbone
        self.sam3 = SAM(c3_in)
        self.sam4 = SAM(c4_in)
        self.sam5 = SAM(c5_in)
        
        # Convolutions to unify channel dimensions after SAM
        self.conv_p3 = GSConv2D(c3_in, neck_c)
        self.conv_p4 = GSConv2D(c4_in, neck_c)
        self.conv_p5 = GSConv2D(c5_in, neck_c)

        self.spp = SPP_uav(neck_c, neck_c)
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        
        # Top-down fusion blocks
        self.fuse_td1 = nn.Sequential(GSConv2D(neck_c * 2, neck_c), GSBottleneck(neck_c))
        self.fuse_td2 = nn.Sequential(GSConv2D(neck_c * 2, neck_c), GSBottleneck(neck_c))

        # Bottom-up downsample and fusion blocks
        self.mc_bu1 = MC(neck_c, neck_c // 2)
        self.fuse_bu1 = nn.Sequential(GSConv2D(neck_c * 2, neck_c), GSBottleneck(neck_c))
        self.mc_bu2 = MC(neck_c, neck_c // 2)
        self.fuse_bu2 = nn.Sequential(GSConv2D(neck_c * 2, neck_c), GSBottleneck(neck_c))

    def forward(self, inputs):
        c3, c4, c5 = inputs  # large, medium, small feature maps

        # Process backbone outputs with SAM and unify channels
        p3 = self.conv_p3(self.sam3(c3))
        p4 = self.conv_p4(self.sam4(c4))
        p5 = self.conv_p5(self.sam5(c5))

        # --- Top-down path ---
        p5_spp = self.spp(p5)
        p4_fused = self.fuse_td1(torch.cat([p4, self.up(p5_spp)], 1))
        p3_fused = self.fuse_td2(torch.cat([p3, self.up(p4_fused)], 1))
        
        # --- Bottom-up path ---
        n3_out = p3_fused # Output for largest scale (e.g., 80x80)
        
        p3_down = self.mc_bu1(n3_out)
        n4_out = self.fuse_bu1(torch.cat([p3_down, p4_fused], 1)) # Output for medium scale (e.g., 40x40)

        p4_down = self.mc_bu2(n4_out)
        n5_out = self.fuse_bu2(torch.cat([p4_down, p5_spp], 1)) # Output for smallest scale (e.g., 20x20)
        
        return [n3_out, n4_out, n5_out]

# --- Final Model and Test ---

class YOLOSM_Model(nn.Module):
    """The complete YOLO-SM model combining backbone and neck."""
    def __init__(self, input_channels=3):
        super().__init__()
        self.backbone = DCMNet_Corrected(input_channels)
        # Channel dimensions must match backbone outputs
        self.neck = GMF_Corrected(c3_in=48, c4_in=96, c5_in=128, neck_c=64)

    def forward(self, x):
        backbone_features = self.backbone(x)
        neck_outputs = self.neck(backbone_features)
        return neck_outputs # Returns a tuple of 3 feature maps

# # --- Test on a Dummy Image ---
# if __name__ == '__main__':
#     # 1. Instantiate the final model
#     model = YOLOSM_Model()
#     model.eval()

#     # 2. Create a dummy input tensor of size (1, 3, 640, 640)
#     dummy_input = torch.randn(1, 3, 640, 640)

#     # 3. Perform a forward pass
#     with torch.no_grad():
#         # The model now returns a tuple of 3 tensors
#         output1, output2, output3 = model(dummy_input)

#     # 4. Print the shapes
#     print(f"Input shape: {dummy_input.shape}\n")
#     print("--- Output Feature Map Shapes ---")
#     print(f"Neck Output 1 (Large objects):   {output1.shape}")
#     print(f"Neck Output 2 (Medium objects):  {output2.shape}")
#     print(f"Neck Output 3 (Small objects):   {output3.shape}")
