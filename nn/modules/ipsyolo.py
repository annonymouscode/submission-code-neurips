"""
IPS-YOLO Backbone + Neck Implementation
Complete YOLOv8m architecture (CSPDarknet Backbone + PAN-FPN Neck)
Pure PyTorch - Ready for training on custom datasets
"""

import torch
import torch.nn as nn


# ============================================================================
# SHARED BUILDING BLOCKS
# ============================================================================

class Conv(nn.Module):
    """Standard convolution with batch norm and SiLU activation"""
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=None, groups=1):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Standard bottleneck block"""
    def __init__(self, in_channels, out_channels, shortcut=True, groups=1, expansion=0.5):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = Conv(in_channels, hidden_channels, 3, 1)
        self.conv2 = Conv(hidden_channels, out_channels, 3, 1, groups=groups)
        self.add = shortcut and in_channels == out_channels
    
    def forward(self, x):
        return x + self.conv2(self.conv1(x)) if self.add else self.conv2(self.conv1(x))


class C2f(nn.Module):
    """CSP Bottleneck with 2 convolutions - Core YOLOv8 building block"""
    def __init__(self, in_channels, out_channels, n=1, shortcut=False, groups=1, expansion=0.5):
        super().__init__()
        self.c = int(out_channels * expansion)
        self.conv1 = Conv(in_channels, 2 * self.c, 1, 1)
        self.conv2 = Conv((2 + n) * self.c, out_channels, 1)
        self.bottlenecks = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, groups, expansion=1.0) for _ in range(n)
        )
    
    def forward(self, x):
        y = list(self.conv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.bottlenecks)
        return self.conv2(torch.cat(y, 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer"""
    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = Conv(in_channels, hidden_channels, 1, 1)
        self.conv2 = Conv(hidden_channels * 4, out_channels, 1, 1)
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    
    def forward(self, x):
        x = self.conv1(x)
        y1 = self.maxpool(x)
        y2 = self.maxpool(y1)
        y3 = self.maxpool(y2)
        return self.conv2(torch.cat([x, y1, y2, y3], 1))


# ============================================================================
# BACKBONE - YOLOv8m CSPDarknet
# ============================================================================

class YOLOv8mBackbone(nn.Module):
    """
    YOLOv8m CSPDarknet Backbone
    Extracts multi-scale features from input images
    """
    
    def __init__(self, width_mult=0.75, depth_mult=0.67):
        """
        Args:
            width_mult: Width multiplier for channels (0.75 for YOLOv8m)
            depth_mult: Depth multiplier for layers (0.67 for YOLOv8m)
        """
        super().__init__()
        
        # Calculate channel numbers based on width multiplier
        self.ch = [int(c * width_mult) for c in [64, 128, 256, 512, 768]]
        # Calculate depth (number of bottlenecks) based on depth multiplier
        self.depth = [max(round(d * depth_mult), 1) for d in [3, 6, 6, 3]]
        
        # Stem: Initial convolution
        self.stem = Conv(3, self.ch[0], 3, 2)  # 640 -> 320, 48 channels
        
        # Stage 1: P1/2
        self.stage1_conv = Conv(self.ch[0], self.ch[1], 3, 2)  # 320 -> 160, 96 channels
        self.stage1_c2f = C2f(self.ch[1], self.ch[1], self.depth[0], True)
        
        # Stage 2: P2/4
        self.stage2_conv = Conv(self.ch[1], self.ch[2], 3, 2)  # 160 -> 80, 192 channels
        self.stage2_c2f = C2f(self.ch[2], self.ch[2], self.depth[1], True)
        
        # Stage 3: P3/8
        self.stage3_conv = Conv(self.ch[2], self.ch[3], 3, 2)  # 80 -> 40, 384 channels
        self.stage3_c2f = C2f(self.ch[3], self.ch[3], self.depth[2], True)
        
        # Stage 4: P4/16
        self.stage4_conv = Conv(self.ch[3], self.ch[4], 3, 2)  # 40 -> 20, 576 channels
        self.stage4_c2f = C2f(self.ch[4], self.ch[4], self.depth[3], True)
        self.stage4_sppf = SPPF(self.ch[4], self.ch[4], 5)
        
    
    def forward(self, x):
        """
        Forward pass returning multi-scale features for neck
        
        Args:
            x: Input tensor [B, 3, H, W]
        
        Returns:
            Dictionary with feature maps at different scales (P3, P4, P5)
        """
        # Stem
        x = self.stem(x)  # P1/2
        
        # Stage 1
        x = self.stage1_conv(x)
        x = self.stage1_c2f(x)  # P2/4
        
        # Stage 2
        x = self.stage2_conv(x)
        p3 = self.stage2_c2f(x)  # P3/8 - Output for neck
        
        # Stage 3
        x = self.stage3_conv(p3)
        p4 = self.stage3_c2f(x)  # P4/16 - Output for neck
        
        # Stage 4
        x = self.stage4_conv(p4)
        x = self.stage4_c2f(x)
        p5 = self.stage4_sppf(x)  # P5/32 - Output for neck
        
        return p3 , p4 , p5


# ============================================================================
# NECK - YOLOv8m PAN-FPN
# ============================================================================

class YOLOv8mNeck(nn.Module):
    """
    YOLOv8m Neck (PAN-FPN Architecture)
    Implements Feature Pyramid Network (FPN) + Path Aggregation Network (PAN)
    """
    
    def __init__(self, channels_p3=192, channels_p4=384, channels_p5=576, depth_mult=0.67):
        """
        Args:
            channels_p3: Number of channels from backbone P3
            channels_p4: Number of channels from backbone P4
            channels_p5: Number of channels from backbone P5
            depth_mult: Depth multiplier for C2f blocks (0.67 for YOLOv8m)
        """
        super().__init__()
        
        # Calculate depth (number of bottlenecks in C2f)
        self.depth = max(round(3 * depth_mult), 1)
        
        # ========== FPN (Top-Down Pathway) ==========
        # Upsample P5 -> P4
        self.upsample1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.c2f_fpn1 = C2f(channels_p4 + channels_p5, channels_p4, self.depth, False)
        
        # Upsample P4 -> P3
        self.upsample2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.c2f_fpn2 = C2f(channels_p3 + channels_p4, channels_p3, self.depth, False)
        
        # ========== PAN (Bottom-Up Pathway) ==========
        # Downsample P3 -> P4
        self.conv_pan1 = Conv(channels_p3, channels_p3, 3, 2)
        self.c2f_pan1 = C2f(channels_p3 + channels_p4, channels_p4, self.depth, False)
        
        # Downsample P4 -> P5
        self.conv_pan2 = Conv(channels_p4, channels_p4, 3, 2)
        self.c2f_pan2 = C2f(channels_p4 + channels_p5, channels_p5, self.depth, False)
    
    def forward(self, features):
        """
        Forward pass through the neck
        
        Args:
            features: Dictionary with keys 'p3', 'p4', 'p5' from backbone
        
        Returns:
            Dictionary with multi-scale features for detection heads
        """
        # Extract backbone features
        p3 = features[0]  # [B, 192, H/8, W/8]
        p4 = features[1]  # [B, 384, H/16, W/16]
        p5 = features[2]  # [B, 576, H/32, W/32]
        
        # ========== FPN Top-Down Path ==========
        # P5 -> P4
        p5_up = self.upsample1(p5)
        p4_fused = torch.cat([p5_up, p4], dim=1)
        p4_fpn = self.c2f_fpn1(p4_fused)
        
        # P4 -> P3
        p4_up = self.upsample2(p4_fpn)
        p3_fused = torch.cat([p4_up, p3], dim=1)
        p3_out = self.c2f_fpn2(p3_fused)
        
        # ========== PAN Bottom-Up Path ==========
        # P3 -> P4
        p3_down = self.conv_pan1(p3_out)
        p4_fused = torch.cat([p3_down, p4_fpn], dim=1)
        p4_out = self.c2f_pan1(p4_fused)
        
        # P4 -> P5
        p4_down = self.conv_pan2(p4_out)
        p5_fused = torch.cat([p4_down, p5], dim=1)
        p5_out = self.c2f_pan2(p5_fused)
        
        return p3_out , p4_out , p5_out

# ============================================================================
# COMPLETE MODEL - Backbone + Neck Integration
# ============================================================================

class IPSYOLOBackboneNeck(nn.Module):
    """
    Complete IPS-YOLO Backbone + Neck
    Ready for integration with detection heads
    """
    
    def __init__(self, width_mult=0.75, depth_mult=0.67):
        """
        Args:
            width_mult: Width multiplier for channels (0.75 for YOLOv8m)
            depth_mult: Depth multiplier for layers (0.67 for YOLOv8m)
        """
        super().__init__()
        
        # Initialize backbone
        self.backbone = YOLOv8mBackbone(width_mult=width_mult, depth_mult=depth_mult)
        
        # Initialize neck with backbone output channels
        self.neck = YOLOv8mNeck(
            channels_p3=192,
            channels_p4=384,
            channels_p5=576,
            depth_mult=depth_mult
        )
    
    def forward(self, x):
        """
        Complete forward pass
        
        Args:
            x: Input tensor [B, 3, H, W]
        
        Returns:
            Dictionary with multi-scale features ready for detection heads
        """
        # Pass through backbone
        backbone_features = self.backbone(x)
        
        # Pass through neck
        neck_features = self.neck(backbone_features)
        
        return neck_features
    
    

# if __name__ == '__main__':
#     model = IPSYOLOBackboneNeck()
#     model.eval()
#     dummy_input = torch.randn(1, 3, 640, 640)
#     with torch.no_grad():
#         out1, out2, out3 = model(dummy_input)
#     print(f"Output sizes:\nLarge: {out1.shape}\nMedium: {out2.shape}\nSmall: {out3.shape}")

