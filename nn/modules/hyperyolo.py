import torch
import torch.nn as nn
import torch.nn.functional as F
import math



# ==================== Basic Building Blocks ====================


class Conv(nn.Module):
    """Standard convolutional layer with BatchNorm and activation."""


    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU() if act else nn.Identity()


    def forward(self, x):
        return self.act(self.bn(self.conv(x)))



class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution = Depthwise Conv + Pointwise Conv."""


    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, act=True):
        super().__init__()
        self.dw_conv = Conv(in_channels, in_channels, kernel_size=kernel_size, stride=stride, 
                            padding=padding, groups=in_channels, act=True)
        self.pw_conv = Conv(in_channels, out_channels, kernel_size=1, stride=1, padding=0, act=act)


    def forward(self, x):
        x = self.dw_conv(x)
        x = self.pw_conv(x)
        return x



class Bottleneck(nn.Module):
    """Bottleneck block with optional shortcut."""


    def __init__(self, in_channels, out_channels, shortcut=True, groups=1, expansion=0.5):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = Conv(in_channels, hidden_channels, kernel_size=3, stride=1, padding=1, groups=groups, act=True)
        self.cv2 = Conv(hidden_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=groups, act=True)
        self.add = shortcut and in_channels == out_channels


    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y



class C2f(nn.Module):
    """C2f block: CSPBottleneck with 2 convolutions (from YOLOv8)."""


    def __init__(self, in_channels, out_channels, n=1, shortcut=False, groups=1, expansion=0.5):
        super().__init__()
        self.c = int(out_channels * expansion)
        self.cv1 = Conv(in_channels, 2 * self.c, kernel_size=1, stride=1, padding=0)
        self.cv2 = Conv((2 + n) * self.c, out_channels, kernel_size=1, stride=1, padding=0)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, groups, expansion=1.0) for _ in range(n)
        )


    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))



# ==================== MANet Components (Backbone) ====================


class BypassConv(nn.Module):
    """1x1 Bypass Convolution for efficient information flow."""


    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = Conv(in_channels, out_channels, kernel_size=1, stride=1, padding=0, act=False)


    def forward(self, x):
        return self.conv(x)



class MANetBlock(nn.Module):
    """Mixed Aggregation Network Block combining three architecture variants."""


    def __init__(self, in_channels, out_channels, n_c2f=2, shortcut=True):
        super().__init__()


        # Branch 1: 1x1 Bypass Convolutions
        self.bypass_path = BypassConv(in_channels, out_channels)


        # Branch 2: Depthwise Separable Convolutions
        self.dw_sep_path = nn.Sequential(
            DepthwiseSeparableConv(in_channels, out_channels, kernel_size=3, stride=1, padding=1, act=True),
            DepthwiseSeparableConv(out_channels, out_channels, kernel_size=3, stride=1, padding=1, act=True)
        )


        # Branch 3: C2f Module
        self.c2f_path = C2f(in_channels, out_channels, n=n_c2f, shortcut=shortcut, expansion=0.5)


        # Fusion layer
        self.fusion = Conv(3 * out_channels, out_channels, kernel_size=1, stride=1, padding=0, act=True)


    def forward(self, x):
        bypass_out = self.bypass_path(x)
        dw_sep_out = self.dw_sep_path(x)
        c2f_out = self.c2f_path(x)


        combined = torch.cat([bypass_out, dw_sep_out, c2f_out], dim=1)
        output = self.fusion(combined)


        return output



# ==================== Hyper-YOLO Backbone ====================


class HyperYOLOBackbone(nn.Module):
    """Hyper-YOLO Backbone with MANet (Mixed Aggregation Network)."""


    def __init__(self, depth_multiple=1.0, width_multiple=1.0, in_channels=3):
        super().__init__()
        self.depth_multiple = depth_multiple
        self.width_multiple = width_multiple


        # Define channel widths
        channels = [64, 128, 256, 512]
        self.channels = [max(round(c * width_multiple), 8) for c in channels]


        # Calculate depth
        self.n_c2f = max(round(3 * depth_multiple), 1)


        # Stem
        self.stem = nn.Sequential(
            Conv(in_channels, self.channels[0], kernel_size=3, stride=1, padding=1, act=True),
            Conv(self.channels[0], self.channels[0], kernel_size=3, stride=2, padding=1, act=True)
        )


        # Stage 1
        self.stage1 = nn.Sequential(
            Conv(self.channels[0], self.channels[1], kernel_size=3, stride=2, padding=1, act=True),
            MANetBlock(self.channels[1], self.channels[1], n_c2f=self.n_c2f, shortcut=True)
        )


        # Stage 2
        self.stage2 = nn.Sequential(
            Conv(self.channels[1], self.channels[2], kernel_size=3, stride=2, padding=1, act=True),
            *[MANetBlock(self.channels[2], self.channels[2], n_c2f=self.n_c2f, shortcut=True) 
              for _ in range(2)]
        )


        # Stage 3
        self.stage3 = nn.Sequential(
            Conv(self.channels[2], self.channels[3], kernel_size=3, stride=2, padding=1, act=True),
            *[MANetBlock(self.channels[3], self.channels[3], n_c2f=self.n_c2f, shortcut=True) 
              for _ in range(2)]
        )



    def forward(self, x):
        """Forward pass returning multi-scale features."""
        x = self.stem(x)
        x1 = self.stage1(x)      # stride=4
        x2 = self.stage2(x1)     # stride=8
        x3 = self.stage3(x2)     # stride=16


        return [x1, x2, x3]



# ==================== Efficient Hypergraph Computation (Neck) ====================


class EfficientHypergraphConstruction(nn.Module):
    """
    Efficient hypergraph construction using k-nearest neighbors.
    MODIFIED: Avoids creating a dense (N, N) incidence matrix 'H' to prevent memory explosion.
    Instead, it directly returns the top-k values and indices, which represent the sparse graph.
    """


    def __init__(self, k_neighbors=8, spatial_scale=2):
        super().__init__()
        self.k = k_neighbors
        self.spatial_scale = spatial_scale


    def forward(self, x):
        B, C, H, W = x.shape


        # Spatial pooling to reduce resolution
        if self.spatial_scale > 1:
            x_pooled = F.avg_pool2d(x, kernel_size=self.spatial_scale, stride=self.spatial_scale)
            _, _, H_small, W_small = x_pooled.shape
        else:
            x_pooled = x
            H_small, W_small = H, W


        N = H_small * W_small
        features = x_pooled.view(B, C, N).permute(0, 2, 1)  # (B, N, C)
        features_norm = F.normalize(features, p=2, dim=2)


        # Compute similarity matrix. NOTE: This still creates a large (B, N, N) temporary tensor.
        # However, it is immediately used and discarded, which is more manageable than holding
        # multiple such matrices in memory as in the original implementation.
        similarity = torch.bmm(features_norm, features_norm.transpose(1, 2))  # (B, N, N)


        # Keep only top-k connections
        # Ensure k is not greater than the number of nodes
        k_eff = min(self.k, N)
        topk_values, topk_indices = torch.topk(similarity, k=k_eff, dim=2)

        # FIX: Instead of creating a huge dense matrix H, we return the sparse information directly.
        return (topk_values, topk_indices), (H_small, W_small)



class EfficientHypergraphConvolution(nn.Module):
    """
    Efficient hypergraph convolution.
    MODIFIED: Operates on a sparse graph representation (top-k values and indices)
    to avoid memory-exploding dense matrix multiplications. This performs an operation
    similar to a Graph Attention Network (GAT) layer.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.theta = Conv(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.residual_proj = Conv(in_channels, out_channels, kernel_size=1, stride=1, padding=0) if in_channels != out_channels else nn.Identity()


    def forward(self, x, hypergraph_data, output_size):
        B, C, H_dim, W_dim = x.shape
        H_target, W_target = output_size
        topk_values, topk_indices = hypergraph_data

        if (H_dim, W_dim) != output_size:
            x_resized = F.adaptive_avg_pool2d(x, output_size)
        else:
            x_resized = x

        N = H_target * W_target
        x_flat = x_resized.view(B, C, N).permute(0, 2, 1)  # (B, N, C)
        
        # ===== EFFICIENT SPARSE GRAPH CONVOLUTION =====
        
        k = topk_indices.shape[-1]

        # Efficiently gather features of the k neighbors for each node
        batch_offset = torch.arange(B, device=x.device).view(B, 1, 1) * N
        abs_indices = topk_indices + batch_offset
        
        # Index into the flattened (B*N, C) tensor to get neighbor features
        # CORRECTED: Use .reshape() on `x_flat` because it's non-contiguous after permute.
        neighbor_features = x_flat.reshape(B * N, C)[abs_indices.reshape(-1)].reshape(B, N, k, C)

        # Use similarity scores as attention weights and normalize
        attn_weights = F.softmax(topk_values, dim=-1) # (B, N, k)

        # Perform weighted aggregation of neighbor features
        x_propagated = torch.sum(neighbor_features * attn_weights.unsqueeze(-1), dim=2) # (B, N, C)

        # Reshape back to spatial dimensions for convolution
        x_prop_spatial = x_propagated.permute(0, 2, 1).view(B, C, H_target, W_target)
        x_out = self.theta(x_prop_spatial)

        # ===== END EFFICIENT CONVOLUTION =====

        # Residual connection
        x_res = self.residual_proj(x_resized)
        if x_res.shape[2:] != x_out.shape[2:]:
            x_res = F.interpolate(x_res, size=x_out.shape[2:], mode='bilinear', align_corners=False)

        x_out = x_out + x_res

        # Resize back to original size if it was downsampled
        if (H_dim, W_dim) != x_out.shape[2:]:
             x_out = F.interpolate(x_out, size=(H_dim, W_dim), mode='bilinear', align_corners=False)

        return x_out



class SemanticCollectingAndScattering(nn.Module):
    """Semantic Collecting and Scattering mechanism."""


    def __init__(self, channels_list, k_neighbors=8, spatial_scale=2):
        super().__init__()
        self.channels_list = channels_list
        total_channels = sum(channels_list)


        self.hypergraph_constructor = EfficientHypergraphConstruction(k_neighbors, spatial_scale)
        self.hypergraph_convs = nn.ModuleList([
            EfficientHypergraphConvolution(total_channels, ch) for ch in channels_list
        ])
        self.collect_proj = Conv(total_channels, total_channels, kernel_size=1, stride=1, padding=0)


    def forward(self, features):
        # Find target size (largest feature map)
        sizes = [f.shape[2:] for f in features]
        target_size = max(sizes, key=lambda x: x[0] * x[1])


        # Collecting: Resize all features to the largest size and concatenate
        resized_features = []
        for feat in features:
            if feat.shape[2:] != target_size:
                feat_resized = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            else:
                feat_resized = feat
            resized_features.append(feat_resized)


        collected = torch.cat(resized_features, dim=1)
        collected = self.collect_proj(collected)


        # Hypergraph construction (now returns sparse data)
        hypergraph_data, hypergraph_size = self.hypergraph_constructor(collected)


        # Scattering: Propagate information via graph conv and resize to original feature sizes
        scattered_features = []
        for i, (conv, original_feat) in enumerate(zip(self.hypergraph_convs, features)):
            # Pass the collected features and the sparse graph data to the conv layer
            enhanced = conv(collected, hypergraph_data, hypergraph_size)

            # Resize the enhanced feature map back to its original size for this level
            original_size = original_feat.shape[2:]
            if enhanced.shape[2:] != original_size:
                enhanced = F.interpolate(enhanced, size=original_size, mode='bilinear', align_corners=False)

            scattered_features.append(enhanced)


        return scattered_features



# ==================== HyperC2Net Neck ====================


class HyperC2Net(nn.Module):
    """HyperC2Net - Hypergraph-Based Cross-Level and Cross-Position Network."""


    def __init__(self, in_channels=[128, 256, 512], out_channels=[128, 256, 512],
                 k_neighbors=8, spatial_scale=2, num_iterations=2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_iterations = num_iterations


        # Input projections
        self.input_projs = nn.ModuleList([
            Conv(in_ch, out_ch, kernel_size=1, stride=1, padding=0)
            for in_ch, out_ch in zip(in_channels, out_channels)
        ])


        # SCS modules
        self.scs_modules = nn.ModuleList([
            SemanticCollectingAndScattering(out_channels, k_neighbors, spatial_scale)
            for _ in range(num_iterations)
        ])


        # Output refinement
        self.output_refine = nn.ModuleList([
            nn.Sequential(
                Conv(ch, ch, kernel_size=3, stride=1, padding=1),
                Conv(ch, ch, kernel_size=1, stride=1, padding=0)
            )
            for ch in out_channels
        ])


    def forward(self, features):
        # Initial projection to align channel dimensions
        projected = [proj(feat) for proj, feat in zip(self.input_projs, features)]


        # Iteratively refine features using the SCS mechanism
        current_features = projected
        for scs in self.scs_modules:
            current_features = scs(current_features)


        # Final refinement of the output features
        output_features = [
            refine(feat) for refine, feat in zip(self.output_refine, current_features)
        ]


        return output_features



# ==================== Complete Hyper-YOLO Model ====================


class HyperYOLO(nn.Module):
    """Complete Hyper-YOLO model with Backbone + Neck.

    Args:
        depth_multiple: Depth scaling factor
        width_multiple: Width scaling factor
        in_channels: Input image channels (default: 3 for RGB)
        k_neighbors: K for hypergraph construction
        spatial_scale: Spatial downsampling for hypergraph
        num_iterations: Number of SCS iterations in neck
    """


    def __init__(self, depth_multiple=0.33, width_multiple=0.5, in_channels=3,
                 k_neighbors=8, spatial_scale=2, num_iterations=2):
        super().__init__()


        # Backbone
        self.backbone = HyperYOLOBackbone(depth_multiple, width_multiple, in_channels)


        # Get backbone output channels.
        # This should match the channels defined and used in the backbone's stages.
        backbone_channels = [max(round(c * width_multiple), 8) for c in [128, 256, 512]]


        # Neck (output channels same as backbone)
        self.neck = HyperC2Net(
            in_channels=backbone_channels,
            out_channels=backbone_channels,
            k_neighbors=k_neighbors,
            spatial_scale=spatial_scale,
            num_iterations=num_iterations
        )


    def forward(self, x):
        """
        Args:
            x: Input image tensor (B, 3, H, W)

        Returns:
            List of enhanced multi-scale features for detection head
        """
        # Backbone forward
        backbone_features = self.backbone(x)


        # Neck forward
        neck_features = self.neck(backbone_features)


        return neck_features



# if __name__ == "__main__":
#     # Ensure model is on the correct device (e.g., 'cuda' if available)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Running on device: {device}")

#     model = HyperYOLO(
#         depth_multiple=0.33,
#         width_multiple=0.5,
#         in_channels=3,
#         k_neighbors=8,
#         spatial_scale=2,
#         num_iterations=2
#     ).to(device)

#     # Use a try-except block to catch potential runtime errors
#     try:
#         # Create a dummy input tensor on the same device as the model
#         dummy_input = torch.randn(1, 3, 640, 640).to(device)
        
#         print(f"Input shape: {dummy_input.shape}")

#         # Perform a forward pass
#         outputs = model(dummy_input)
        
#         print("\n--- Forward pass successful ---")
#         for i, out in enumerate(outputs):
#             print(f"Output {i} shape: {out.shape}")

#     except Exception as e:
#         print(f"\nAn error occurred during the forward pass: {e}")
#         # If it's a CUDA error, provide a hint.
#         if 'CUDA' in str(e):
#             print("\nHint: A CUDA error occurred. Even with the optimizations, the model might be too large for your GPU with the current settings (e.g., image size, width/depth multiples). Try reducing the batch size or input resolution.")
