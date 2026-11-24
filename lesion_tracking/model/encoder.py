"""
    The pretrained nnFoundation encoder, used as a frozen feature extractor.
"""

import torch
import torch.nn as nn
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet


def build_encoder():
    """The nnFoundationCNN encoder. (https://arxiv.org/abs/2609.26924)"""
    return build_unet().encoder

def build_unet(num_classes=1):
    """The whole nnFoundationCNN U-Net (encoder + decoder); the lesion detector trains all of it."""
    return ResidualEncoderUNet(
        input_channels=1,
        n_stages=6,
        features_per_stage=(32, 64, 128, 256, 320, 320),
        conv_op=nn.Conv3d,
        kernel_sizes=[[3, 3, 3]] * 6,
        strides=[[1, 1, 1]] + [[2, 2, 2]] * 5,
        n_blocks_per_stage=(1, 3, 4, 6, 6, 6),
        num_classes=num_classes,
        n_conv_per_stage_decoder=(1, 1, 1, 1, 1),
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
    )

def load_encoder_weights(unet):
    """Load pretrained encoder weights"""
    checkpoint = torch.load(map_location="cpu", weights_only=True)
    weights = {k: v for k, v in checkpoint["network_weights"].items() if k.startswith("encoder.")}
    missing, unexpected = unet.load_state_dict(weights, strict=False)
    assert not [k for k in missing if k.startswith("encoder.")] and not unexpected, "checkpoint mismatch"
    return len(weights)

class NNFoundationEncoder(nn.Module):
    """
    Frozen nnFoundation encoder that returns the feature maps of the chosen stages (`levels`).
    It never trains: no gradients, and it stays in eval mode even if a parent calls .train().
    """

    def __init__(self, levels, ckpt_path, device="cpu", half=False):
        """half: run the encoder in float16 on the GPU (mixed precision, about 2x faster on a V100). The features are
        returned as float32, so template matching and the heatmap head are unchanged."""
        super().__init__()
        self.half = half
        self.encoder = build_encoder()
        # the checkpoint holds the whole U-Net; keep only the encoder weights ("encoder.xxx" -> "xxx")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        weights = {k[len("encoder."):]: v for k, v in checkpoint["network_weights"].items()
                   if k.startswith("encoder.")}
        self.encoder.load_state_dict(weights)
        self.levels = list(levels)
        self.device = torch.device(device)
        for p in self.parameters():
            p.requires_grad = False
        self.to(self.device).eval()
        print(f"nnFoundation encoder loaded from {ckpt_path}: {len(weights)} tensors, frozen"
              + (", float16" if half and self.device.type == "cuda" else ""))

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, ct):
        """(B, D, H, W) normalised CT -> [feature map of each level in self.levels], each (B, C, n, n, n)."""
        use_half = self.half and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_half):
            feats = self.encoder(ct[:, None].to(self.device, non_blocking=True))
        return [feats[level].float() for level in self.levels]

