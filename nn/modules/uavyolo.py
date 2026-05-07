"""
UAVYOLOA: An Improved YOLO for Aerial Object Detection
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNLeaky(nn.Module):
    """Convolutional layer with Batch Normalization and Leaky ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ConvBNLeaky, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.LeakyReLU(0.1, inplace=True)
    
    def forward(self, x):
        return self.activation(self.bn(self.conv(x)))


class SPP(nn.Module):
    """Spatial Pyramid Pooling Module"""
    def __init__(self, pool_sizes=[5, 9, 13]):
        super(SPP, self).__init__()
        self.maxpools = nn.ModuleList([
            nn.MaxPool2d(kernel_size=ps, stride=1, padding=ps//2) 
            for ps in pool_sizes
        ])
    
    def forward(self, x):
        features = [x] + [maxpool(x) for maxpool in self.maxpools]
        return torch.cat(features, dim=1)


class ChannelAttention(nn.Module):
    """Channel Attention Module (CAM) part of CBAM"""
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return out


class SpatialAttention(nn.Module):
    def __init__(self, window_size=8):
        super().__init__()
        self.window_size = window_size
        self.conv = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        B, C, H, W = x.shape

        # Compute avg and max along channel dimension
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)

        # Divide feature maps into windows
        ws = self.window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws

        x_padded = F.pad(combined, (0, pad_w, 0, pad_h))  # pad width and height
        
        # Unfold into windows: shape (B, 2*ws*ws, num_windows)
        unfolded = x_padded.unfold(2, ws, ws).unfold(3, ws, ws) # (B, 2, nh, nw, ws, ws)
        nh, nw = unfolded.size(2), unfolded.size(3)
        windows = unfolded.contiguous().view(B, 2, nh * nw, ws, ws)
        
        # Apply conv + sigmoid window-wise
        windows = windows.permute(0, 2, 1, 3, 4).reshape(B * nh * nw, 2, ws, ws)
        attn_windows = self.sigmoid(self.conv(windows))  # (B*nh*nw, 1, ws, ws)

        # Fold back
        attn_windows = attn_windows.view(B, nh * nw, 1, ws, ws).permute(0, 2, 3, 4, 1).contiguous()
        attn_windows = attn_windows.view(B, 1, ws, ws, nh, nw)
        attn_windows = attn_windows.permute(0, 1, 4, 2, 5, 3).contiguous()
        attn_map = attn_windows.view(B, 1, nh * ws, nw * ws)  # (B,1,H_padded,W_padded)

        # Crop attn_map to original size
        attn_map = attn_map[:, :, :H, :W]
        return attn_map * x


class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_channels, reduction)
        self.sa = SpatialAttention(kernel_size)
    
    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class GhostModule(nn.Module):
    """Ghost Module for efficient feature generation"""
    def __init__(self, in_channels, out_channels, kernel_size=1, ratio=2, dw_size=3, stride=1, relu=True):
        super(GhostModule, self).__init__()
        self.out_channels = out_channels
        init_channels = out_channels // ratio
        new_channels = out_channels - init_channels
        
        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_channels, init_channels, kernel_size, stride, kernel_size//2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.LeakyReLU(0.1, inplace=True) if relu else nn.Identity()
        )
        
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size//2, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.LeakyReLU(0.1, inplace=True) if relu else nn.Identity()
        )
    
    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        return torch.cat([x1, x2], dim=1)


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck Module"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(GhostBottleneck, self).__init__()
        self.stride = stride
        
        self.ghost1 = GhostModule(in_channels, out_channels, relu=True)
        
        if stride == 2:
            self.conv_dw = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, stride=stride, padding=1, groups=out_channels, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        self.ghost2 = GhostModule(out_channels, out_channels, relu=False)
        
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x):
        residual = x
        
        x = self.ghost1(x)
        if self.stride == 2:
            x = self.conv_dw(x)
        x = self.ghost2(x)
        
        return x + self.shortcut(residual)


class SandClockOperation(nn.Module):
    """Sand Clock Operation (SCO) - core of SCFEM"""
    def __init__(self, in_channels, mid_channels):
        super(SandClockOperation, self).__init__()
        # Step 1: 1x1 conv with BN and Leaky
        self.conv1 = ConvBNLeaky(in_channels, mid_channels, 1)
        
        # Step 2: 3x3 conv (instead of spatially separable 1x3 and 3x1)
        self.conv2 = ConvBNLeaky(mid_channels, mid_channels, 3, padding=1)
        
        # Step 3: 1x1 conv with BN and Leaky (makes feature map "thin")
        self.conv3 = ConvBNLeaky(mid_channels, mid_channels // 2, 1)
        
        # Step 4: 3x3 conv
        self.conv4 = ConvBNLeaky(mid_channels // 2, mid_channels, 3, padding=1)
        
        # Step 5: 1x1 conv with ReLU
        self.conv5 = nn.Sequential(
            nn.Conv2d(mid_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        return x


class SCFEM(nn.Module):
    """Sand Clock Feature Extraction Module - replaces CSPBlock"""
    def __init__(self, in_channels, out_channels):
        super(SCFEM, self).__init__()
        mid_channels = out_channels
        
        # Main sand clock operation
        self.sco = SandClockOperation(in_channels, mid_channels)
        
        # Additional convolutions for feature enhancement
        self.conv1x1_1 = ConvBNLeaky(in_channels, out_channels, 1)
        self.conv3x3 = ConvBNLeaky(out_channels, out_channels, 3, padding=1)
        self.conv1x1_2 = ConvBNLeaky(out_channels, out_channels, 1)
        
    def forward(self, x):
        # Sand clock operation
        sco_out = self.sco(x)
        
        # Enhancement path
        out = self.conv1x1_1(sco_out)
        residual = out
        out = self.conv3x3(out)
        out = self.conv1x1_2(out)
        
        # Skip connection
        return out + residual


class UAVTYOLORiceBackbone(nn.Module):
    """Backbone of UAV T-YOLO-Rice based on CSPDarknet53-tiny with SCFEM"""
    def __init__(self):
        super(UAVTYOLORiceBackbone, self).__init__()
        
        # Input layer - replaced second conv with Ghost Bottleneck as per paper
        self.conv1 = ConvBNLeaky(3, 32, 3, stride=2, padding=1)
        self.ghost_bottleneck = GhostBottleneck(32, 64, stride=2)
        
        # First SCFEM block (replaces CSPBlock)
        self.scfem1 = SCFEM(64, 64)
        self.maxpool1 = nn.MaxPool2d(2, 2)
        
        # Second SCFEM block
        self.scfem2 = SCFEM(64, 128)
        self.maxpool2 = nn.MaxPool2d(2, 2)
        
        # Third SCFEM block
        self.scfem3 = SCFEM(128, 256)
        self.maxpool3 = nn.MaxPool2d(2, 2)
        
        # Additional convolutional layers
        self.conv2 = ConvBNLeaky(256, 512, 3, padding=1)
        
    def forward(self, x):
        # Initial processing
        x = self.conv1(x)
        x = self.ghost_bottleneck(x)
        
        # SCFEM blocks with feature extraction at different scales
        x = self.scfem1(x)
        feat1 = x  # First scale feature
        x = self.maxpool1(x)
        
        x = self.scfem2(x)
        feat2 = x  # Second scale feature
        x = self.maxpool2(x)
        
        x = self.scfem3(x)
        feat3 = x  # Third scale feature
        x = self.maxpool3(x)
        
        x = self.conv2(x)
        feat4 = x  # Fourth scale feature
        
        return feat1, feat2, feat3, feat4


class UAVTYOLORiceNeck(nn.Module):
    """Neck of UAV T-YOLO-Rice with SPP, CBAM, and FPN"""
    def __init__(self):
        super(UAVTYOLORiceNeck, self).__init__()
        
        # SPP module applied after backbone
        self.spp = SPP(pool_sizes=[5, 9, 13])
        
        # Conv after SPP (512*4 channels due to concatenation in SPP)
        self.conv_after_spp = ConvBNLeaky(512 * 4, 512, 1)
        
        # CBAM attention module
        self.cbam = CBAM(512, reduction=16)
        
        # Feature fusion layers for FPN-like structure
        # Top-down pathway
        self.conv_up1 = ConvBNLeaky(512, 256, 1)
        self.upsample1 = nn.Upsample(scale_factor=2, mode='nearest')
        
        # Lateral connection from feat3 (256 channels)
        self.conv_lat1 = ConvBNLeaky(256, 256, 1)
        
        # Fusion layer
        self.conv_fuse1 = nn.Sequential(
            ConvBNLeaky(512, 256, 1),
            ConvBNLeaky(256, 512, 3, padding=1),
            ConvBNLeaky(512, 256, 1),
            ConvBNLeaky(256, 512, 3, padding=1),
            ConvBNLeaky(512, 256, 1)
        )
        
        # Second upsampling path
        self.conv_up2 = ConvBNLeaky(256, 128, 1)
        self.upsample2 = nn.Upsample(scale_factor=2, mode='nearest')
        
        # Lateral connection from feat2 (128 channels)
        self.conv_lat2 = ConvBNLeaky(128, 128, 1)
        
        # Second fusion layer
        self.conv_fuse2 = nn.Sequential(
            ConvBNLeaky(256, 128, 1),
            ConvBNLeaky(128, 256, 3, padding=1),
            ConvBNLeaky(256, 128, 1),
            ConvBNLeaky(128, 256, 3, padding=1),
            ConvBNLeaky(256, 128, 1)
        )
        
        # Third upsampling path for additional detection layer
        self.conv_up3 = ConvBNLeaky(128, 64, 1)
        self.upsample3 = nn.Upsample(scale_factor=2, mode='nearest')
        
        # Lateral connection from feat1 (64 channels)
        self.conv_lat3 = ConvBNLeaky(64, 64, 1)
        
        # Third fusion layer
        self.conv_fuse3 = nn.Sequential(
            ConvBNLeaky(128, 64, 1),
            ConvBNLeaky(64, 128, 3, padding=1),
            ConvBNLeaky(128, 64, 1),
            ConvBNLeaky(64, 128, 3, padding=1),
            ConvBNLeaky(128, 64, 1)
        )
        
        # Bottom-up pathway for additional connections
        self.conv_down1 = ConvBNLeaky(64, 128, 3, stride=2, padding=1)
        self.conv_merge1 = nn.Sequential(
            ConvBNLeaky(256, 128, 1),
            ConvBNLeaky(128, 256, 3, padding=1),
            ConvBNLeaky(256, 128, 1),
            ConvBNLeaky(128, 256, 3, padding=1),
            ConvBNLeaky(256, 128, 1)
        )
        
        self.conv_down2 = ConvBNLeaky(128, 256, 3, stride=2, padding=1)
        self.conv_merge2 = nn.Sequential(
            ConvBNLeaky(512, 256, 1),
            ConvBNLeaky(256, 512, 3, padding=1),
            ConvBNLeaky(512, 256, 1),
            ConvBNLeaky(256, 512, 3, padding=1),
            ConvBNLeaky(512, 256, 1)
        )
        
    def forward(self, feat1, feat2, feat3, feat4):
        # Apply SPP to the deepest feature
        x = self.spp(feat4)
        x = self.conv_after_spp(x)
        
        # Apply CBAM attention
        x = self.cbam(x)
        
        # Top-down pathway
        # First fusion (with feat3)
        p5 = self.conv_up1(x)
        p5_up = self.upsample1(p5)
        lat1 = self.conv_lat1(feat3)
        p4 = torch.cat([p5_up, lat1], dim=1)
        p4 = self.conv_fuse1(p4)
        
        # Second fusion (with feat2)
        p4_up = self.upsample2(self.conv_up2(p4))
        lat2 = self.conv_lat2(feat2)
        p3 = torch.cat([p4_up, lat2], dim=1)
        p3 = self.conv_fuse2(p3)
        
        # Third fusion (with feat1) - for small object detection
        p3_up = self.upsample3(self.conv_up3(p3))
        lat3 = self.conv_lat3(feat1)
        p2 = torch.cat([p3_up, lat3], dim=1)
        p2 = self.conv_fuse3(p2)
        
        # Bottom-up pathway for feature enhancement
        # Merge p2 with p3
        p2_down = self.conv_down1(p2)
        p3_enhanced = torch.cat([p2_down, p3], dim=1)
        p3_enhanced = self.conv_merge1(p3_enhanced)
        
        # Merge p3 with p4
        p3_down = self.conv_down2(p3_enhanced)
        p4_enhanced = torch.cat([p3_down, p4], dim=1)
        p4_enhanced = self.conv_merge2(p4_enhanced)
        
        # Return three detection features for three YOLO layers
        # p2: for small objects, p3_enhanced: for medium objects, p4_enhanced: for large objects
        return p2, p3_enhanced, p4_enhanced


class UAVTYOLORice(nn.Module):
    """Complete UAV T-YOLO-Rice Backbone + Neck"""
    def __init__(self):
        super(UAVTYOLORice, self).__init__()
        self.backbone = UAVTYOLORiceBackbone()
        self.neck = UAVTYOLORiceNeck()
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, 3, H, W)
        
        Returns:
            Tuple of three feature maps for detection heads:
            - small_obj_feat: (B, 64, H/8, W/8) for small object detection
            - medium_obj_feat: (B, 128, H/16, W/16) for medium object detection  
            - large_obj_feat: (B, 256, H/32, W/32) for large object detection
        """
        # Extract multi-scale features from backbone
        feat1, feat2, feat3, feat4 = self.backbone(x)
        
        # Process through neck to get detection features
        small_obj_feat, medium_obj_feat, large_obj_feat = self.neck(feat1, feat2, feat3, feat4)
        
        return [small_obj_feat, medium_obj_feat, large_obj_feat]


# # Example usage
# if __name__ == "__main__":
#     # Create model
#     model = UAVTYOLORice()
    
#     # Test with dummy input (batch_size=1, channels=3, height=640, width=640)
#     dummy_input = torch.randn(1, 3, 640, 640)
    
#     # Forward pass
#     small_feat, medium_feat, large_feat = model(dummy_input)
    
#     print("UAV T-YOLO-Rice Model Architecture")
#     print("=" * 60)
#     print(f"Input shape: {dummy_input.shape}")
#     print(f"Small object feature shape: {small_feat.shape}")
#     print(f"Medium object feature shape: {medium_feat.shape}")
#     print(f"Large object feature shape: {large_feat.shape}")
#     print("=" * 60)
    
#     # Count parameters
#     total_params = sum(p.numel() for p in model.parameters())
#     trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     print(f"Total parameters: {total_params:,}")
#     print(f"Trainable parameters: {trainable_params:,}")


