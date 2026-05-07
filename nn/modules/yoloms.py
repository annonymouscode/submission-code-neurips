import torch
import torch.nn as nn

class SIBM(nn.Module):
    """
    Simplified Inverted Bottleneck Module as described in the YOLO-MS paper.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super(SIBM, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.depthwise = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=kernel_size//2, groups=out_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.depthwise(out))
        return out

class MS_Block(nn.Module):
    """
    Multi-Scale Block (MS-Block) of the YOLO-MS.
    """
    def __init__(self, in_channels, out_channels, kernel_sizes, N=3):
        super(MS_Block, self).__init__()
        self.N = N
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.branches = nn.ModuleList()
        branch_channels = out_channels // N
        for i in range(len(kernel_sizes)): # Use the provided kernel sizes
            self.branches.append(SIBM(branch_channels, branch_channels, kernel_size=kernel_sizes[i]))

        self.conv_out = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_out = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        groups = torch.chunk(x, self.N, dim=1)
        
        features = [groups[0]]
        # The paper specifies N-1 branches
        for i in range(self.N - 1):
            if i == 0:
                features.append(self.branches[i](groups[i+1]))
            else:
                features.append(self.branches[i](groups[i+1] + features[-1]))

        out = torch.cat(features, dim=1)
        out = self.relu(self.bn_out(self.conv_out(out)))
        return out

class GQL(nn.Module):
    """
    Global Query Learning (GQL) module.
    """
    def __init__(self, channels, N=3):
        super(GQL, self).__init__()
        self.N = N
        self.channels = channels
        self.group_channels = channels // N
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.linear = nn.Linear(channels, channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, Q):
        b, c, h, w = x.shape
        k = self.linear(self.gap(x).view(b, c))
        k_grouped = k.view(b, self.N, self.group_channels)
        q_broadcast = Q.unsqueeze(0)
        
        attention_scores = (q_broadcast * k_grouped).sum(dim=-1)
        attention_weights_per_group = self.sigmoid(attention_scores).view(b, self.N, 1, 1)
        
        attention_map = attention_weights_per_group.repeat_interleave(self.group_channels, dim=1)
        return x * attention_map

class YOLO_MS_Backbone(nn.Module):
    """
    The backbone of YOLO-MS, with corrected data flow.
    """
    def __init__(self, base_channels, deep_mul, kernel_sizes, channels, N=3):
        super(YOLO_MS_Backbone, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        self.stages = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()
        self.gqls = nn.ModuleList()
        self.gql_queries = nn.ParameterList()

        prev_out_c = base_channels
        for i in range(4):
            stage_out_c = channels[i]
            
            self.downsample_layers.append(nn.Sequential(
                nn.Conv2d(prev_out_c, stage_out_c, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(stage_out_c),
                nn.ReLU(inplace=True)
            ))
            
            if i > 0:
                self.gqls.append(GQL(stage_out_c, N=N))
                self.gql_queries.append(nn.Parameter(torch.randn(N, stage_out_c // N)))
            
            self.stages.append(MS_Block(stage_out_c, stage_out_c, kernel_sizes[i], N=N))
            prev_out_c = stage_out_c

    def forward(self, x):
        p_outs = []
        x = self.stem(x)
        
        # Stage 1
        x = self.downsample_layers[0](x)
        x = self.stages[0](x)
        p_outs.append(x)

        # Stages 2, 3, 4
        for i in range(1, 4):
            x = self.downsample_layers[i](x)
            x = self.gqls[i-1](x, self.gql_queries[i-1])
            x = self.stages[i](x)
            p_outs.append(x)
        return p_outs

class YOLO_MS_Neck(nn.Module):
    """
    The final corrected PANet-style neck for YOLO-MS.
    """
    def __init__(self, channels, kernel_sizes, N=3):
        super(YOLO_MS_Neck, self).__init__()
        self.num_levels = len(channels)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for i in range(self.num_levels - 1, 0, -1):
            self.lateral_convs.insert(0, nn.Conv2d(channels[i-1], channels[i], 1, 1, 0))
            self.fpn_blocks.insert(0, MS_Block(channels[i] * 2, channels[i-1], kernel_sizes[i], N=N))

        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for i in range(self.num_levels - 1):
            self.downsample_convs.append(nn.Conv2d(channels[i], channels[i], 3, 2, 1))
            # Correctly initialize in_channels for the MS_Block
            self.pan_blocks.append(MS_Block(channels[i] + channels[i+1], channels[i+1], kernel_sizes[i+1], N=N))

    def forward(self, features):
        fpn_outs = [features[-1]]
        for i in range(self.num_levels - 2, -1, -1):
            prev_feat = fpn_outs[0]
            upsampled_feat = self.upsample(prev_feat)
            lateral_feat = self.lateral_convs[i](features[i])
            fused_feat = torch.cat([lateral_feat, upsampled_feat], dim=1)
            fpn_outs.insert(0, self.fpn_blocks[i](fused_feat))

        pan_outs = [fpn_outs[0]]
        for i in range(self.num_levels - 1):
            prev_feat = pan_outs[-1]
            downsampled_feat = self.downsample_convs[i](prev_feat)
            fused_feat = torch.cat([downsampled_feat, fpn_outs[i+1]], dim=1)
            pan_outs.append(self.pan_blocks[i](fused_feat))
            
        return pan_outs

class YOLO_MS(nn.Module):
    """
    The complete and stable YOLO-MS model.
    """
    def __init__(self, base_channels=64, deep_mul=0.5, N=3):
        super(YOLO_MS, self).__init__()
        self.N = N
        # Define kernel sizes for each of the 4 stages
        self.kernel_sizes = [[3, 5], [3, 5], [3, 5, 7], [3, 5, 7]]
        
        # Calculate channel dimensions for each stage, ensuring divisibility by N
        channels = []
        ch_multipliers = [2, 4, 8, 16] 
        for mult in ch_multipliers:
            raw_c = int(base_channels * mult * deep_mul)
            # Round down to the nearest multiple of N
            corrected_c = (raw_c // self.N) * self.N if raw_c % self.N != 0 else raw_c
            channels.append(corrected_c)
        
        self.backbone = YOLO_MS_Backbone(base_channels, deep_mul, self.kernel_sizes, channels, N=self.N)
        self.neck = YOLO_MS_Neck(channels, self.kernel_sizes, N=self.N)

    def forward(self, x):
        features = self.backbone(x)
        return self.neck(features)

# if __name__ == '__main__':
#     # Instantiate and test the model
#     model = YOLO_MS()
#     model.eval() # Set to evaluation mode
#     # Use a dummy input tensor to verify the forward pass
#     dummy_input = torch.randn(2, 3, 640, 640)
    
#     print("Verifying model forward pass...")
#     try:
#         with torch.no_grad(): # Disable gradient calculation for inference
#             output_features = model(dummy_input)
        
#         print("\nForward pass successful!")
#         print("Output feature shapes from the neck:")
#         for i, f in enumerate(output_features):
#             print(f"Level {i+3}: {f.shape}")
#     except Exception as e:
#         print(f"\nAn error occurred during the forward pass: {e}")

