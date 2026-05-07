import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv(nn.Module):
    '''Standard convolution with Batch Normalization and SiLU activation'''
    def __init__(self, c1, c2, k=1, s=1, p=0, d=1, g=1):
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, d, g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    # Standard bottleneck
    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, shortcut, groups, expansion
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, 3, 1, p=1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class C3(nn.Module):
    # CSP Bottleneck with 3 convolutions
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

class CSPDarknet(nn.Module):
    def __init__(self, base_channels, base_depth):
        super().__init__()
        self.stem = Conv(3, base_channels, 6, 2, 2)
        self.stage2 = nn.Sequential(
            Conv(base_channels, base_channels * 2, 3, 2, 1),
            C3(base_channels * 2, base_channels * 2, base_depth),
        )
        self.stage3 = nn.Sequential(
            Conv(base_channels * 2, base_channels * 4, 3, 2, 1),
            C3(base_channels * 4, base_channels * 4, base_depth * 3),
        )
        self.stage4 = nn.Sequential(
            Conv(base_channels * 4, base_channels * 8, 3, 2, 1),
            C3(base_channels * 8, base_channels * 8, base_depth * 3),
        )
        self.stage5 = nn.Sequential(
            Conv(base_channels * 8, base_channels * 16, 3, 2, 1),
            C3(base_channels * 16, base_channels * 16, base_depth),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage2(x)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5

class FEM(nn.Module):
    '''Corrected Feature Enhancement Module'''
    def __init__(self, c1):
        super(FEM, self).__init__()
        c_ = c1 // 4
        self.conv1 = Conv(c1, c_, 1, 1)
        self.conv2 = Conv(c1, c_, 1, 1)
        self.conv3 = Conv(c1, c_, 1, 1)
        self.conv4 = Conv(c1, c1, 1, 1)

        self.branch1 = Conv(c_, c_, 3, 1, 1)
        self.branch2 = nn.Sequential(Conv(c_, c_, k=(1, 3), p=(0, 1)), Conv(c_, c_, k=(3, 1), p=(1, 0)), Conv(c_, c_, 3, 1, p=5, d=5))
        self.branch3 = nn.Sequential(Conv(c_, c_, k=(3, 1), p=(1, 0)), Conv(c_, c_, k=(1, 3), p=(0, 1)), Conv(c_, c_, 3, 1, p=5, d=5))
        self.cat_conv = Conv(3 * c_, c1, 1, 1)

    def forward(self, x):
        x1, x2, x3, x4 = self.conv1(x), self.conv2(x), self.conv3(x), self.conv4(x)
        b1, b2, b3 = self.branch1(x1), self.branch2(x2), self.branch3(x3)
        return self.cat_conv(torch.cat([b1, b2, b3], 1)) + x4

class FFM(nn.Module):
    '''Feature Fusion Module'''
    def __init__(self, c_in, c_out):
        super(FFM, self).__init__()
        self.p3_in, self.p4_in, self.p5_in = Conv(c_in[0], c_out), Conv(c_in[1], c_out), Conv(c_in[2], c_out)
        self.p4_out, self.p3_out = Conv(c_out, c_out), Conv(c_out, c_out)
        self.p4_add, self.p5_add = Conv(c_out, c_out), Conv(c_out, c_out)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

    def forward(self, x):
        p3_in, p4_in, p5_in = x
        p5, p4, p3 = self.p5_in(p5_in), self.p4_in(p4_in), self.p3_in(p3_in)
        p4 = self.p4_add(p4 + self.upsample(p5))
        p3 = self.p3_out(p3 + self.upsample(p4))
        p4 = self.p4_out(p4 + F.max_pool2d(p3, kernel_size=2))
        p5 = self.p5_add(p5 + F.max_pool2d(p4, kernel_size=2))
        return p3, p4, p5

class FFCABackbone(nn.Module):
    def __init__(self, c1, c2, c3):
        super(FFCABackbone, self).__init__()
        self.fem1, self.fem2, self.fem3 = FEM(c1), FEM(c2), FEM(c3)

    def forward(self, p3, p4, p5):
        return self.fem1(p3), self.fem2(p4), self.fem3(p5)

class FFCANeck(nn.Module):
    def __init__(self, c_in, c_out):
        super(FFCANeck, self).__init__()
        self.ffm = FFM(c_in, c_out)

    def forward(self, x):
        return self.ffm(x)

class CompleteFFCAYOLO(nn.Module):
    '''The complete FFCA-YOLO model with a primary backbone'''
    def __init__(self, base_channels=64, base_depth=3, neck_channels=256):
        super().__init__()
        # Primary feature extractor
        self.primary_backbone = CSPDarknet(base_channels, base_depth)
        
        # The channel sizes from the CSPDarknet output
        backbone_channels = (base_channels * 4, base_channels * 8, base_channels * 16)
        
        # FFCA-YOLO's specific backbone and neck
        self.ffca_backbone = FFCABackbone(*backbone_channels)
        self.ffca_neck = FFCANeck(backbone_channels, neck_channels)

    def forward(self, x):
        # Get multi-scale feature maps from the primary backbone
        p3, p4, p5 = self.primary_backbone(x)
        
        # Enhance features with FFCA's backbone part (FEM modules)
        enhanced_features = self.ffca_backbone(p3, p4, p5)
        
        # Fuse features with FFCA's neck part (FFM module)
        neck_output = self.ffca_neck(enhanced_features)
        
        return neck_output # These are the features for the detection head

# # Example usage:
# # Create a single image tensor of size (Batch, Channels, Height, Width)
# image_input = torch.randn(1, 3, 640, 640)

# # Instantiate the complete model
# # Using default parameters which align with common YOLO architectures
# model = CompleteFFCAYOLO()

# # Get the features that are to be passed to the head
# # This now takes a single image tensor as input
# neck_output = model(image_input)

# # The output will be a tuple of tensors (P3_out, P4_out, P5_out) from the neck,
# # which can then be passed to the YOLO detection head.
# print("P3 out shape:", neck_output[0].shape)
# print("P4 out shape:", neck_output[1].shape)
# print("P5 out shape:", neck_output[2].shape)

