"""The three segmenters compared in the paper (Section III-D)."""
import math

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CFG


# --------------------------------------------------------------------------- U-Net (7.8 M, random init)
class DoubleConv(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_channels, n_classes=1, base=32, depth=4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.inc = DoubleConv(in_channels, chs[0])
        self.downs = nn.ModuleList([nn.Sequential(nn.MaxPool2d(2), DoubleConv(chs[i], chs[i + 1])) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([DoubleConv(chs[i] * 2, chs[i]) for i in reversed(range(depth))])
        self.outc = nn.Conv2d(chs[0], n_classes, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(skips[-1]))
        x = skips.pop()
        for up, dec in zip(self.ups, self.dec):
            x = up(x)
            s = skips.pop()
            if x.shape[-2:] != s.shape[-2:]:
                x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([s, x], 1))
        return self.outc(x)


# --------------------------------------------------------------------------- DeepLabV3+ (22.4 M, ImageNet ResNet-34)
def adapt_first_conv(w, c):
    """Reuse RGB filters for c input channels (2 channels: R and G filters scaled by 3/2)."""
    if c == 3:
        return w.clone()
    if c == 1:
        return w.sum(1, keepdim=True)
    return torch.stack([w[:, i % 3] for i in range(c)], 1) * (3.0 / c)


class DeepLabWrapper(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.pretrained = CFG.DEEPLAB_WEIGHTS is not None
        try:
            self.net = smp.DeepLabV3Plus(CFG.DEEPLAB_ENCODER, encoder_weights=CFG.DEEPLAB_WEIGHTS,
                                         in_channels=in_channels, classes=1)
        except Exception as e:
            print(f"WARNING: pretrained {CFG.DEEPLAB_ENCODER} weights unavailable ({type(e).__name__}) -> random init.")
            self.pretrained = False
            self.net = smp.DeepLabV3Plus(CFG.DEEPLAB_ENCODER, encoder_weights=None, in_channels=in_channels, classes=1)

    def forward(self, x):
        return self.net(x)

    def param_groups(self, lr):
        enc = list(self.net.encoder.parameters())
        ids = {id(p) for p in enc}
        rest = [p for p in self.net.parameters() if id(p) not in ids]
        return [{"params": enc, "lr": lr * (CFG.ENCODER_LR_MULT if self.pretrained else 1.0)}, {"params": rest, "lr": lr}]


# --------------------------------------------------------------------------- CLIP-ViT segmenter (88.4 M)
def cbr(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CLIPViTSeg(nn.Module):
    """CLIP ViT-B/16 vision tower + DPT-style fusion of blocks 4/8/12 + full-resolution CNN stem (Fig. 1)."""

    def __init__(self, in_channels, n_classes=1):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModel
        P = CFG.PATCH_SIZE
        vit = None
        self.pretrained = False
        if CFG.CLIP_PRETRAINED:
            try:
                vit = CLIPVisionModel.from_pretrained(CFG.CLIP_NAME)
                self.pretrained = True
            except Exception as e:
                print(f"WARNING: could not load {CFG.CLIP_NAME} ({type(e).__name__}) -> random init ViT-B/16.")
        if vit is None:
            vit = CLIPVisionModel(CLIPVisionConfig(hidden_size=768, intermediate_size=3072, num_hidden_layers=12,
                                                   num_attention_heads=12, patch_size=16, image_size=224,
                                                   projection_dim=512))
        ps, D = vit.config.patch_size, vit.config.hidden_size
        assert P % ps == 0, f"PATCH_SIZE must be a multiple of {ps}"
        core = getattr(vit, "vision_model", vit)      # layout differs between transformers 4.x and 5.x
        emb = core.embeddings
        new = nn.Conv2d(in_channels, D, ps, ps, bias=False)
        new.weight.data = adapt_first_conv(emb.patch_embedding.weight.data, in_channels)
        emb.patch_embedding = new
        vit.config.num_channels = in_channels
        if P != vit.config.image_size:                  # interpolate position embeddings for other patch sizes
            old = emb.position_embedding.weight.data
            g0, g1 = int(math.sqrt(old.shape[0] - 1)), P // ps
            grid = F.interpolate(old[1:].reshape(1, g0, g0, D).permute(0, 3, 1, 2), size=(g1, g1),
                                 mode="bicubic", align_corners=False)
            pe = torch.cat([old[:1], grid.permute(0, 2, 3, 1).reshape(g1 * g1, D)], 0)
            emb.position_embedding = nn.Embedding(g1 * g1 + 1, D)
            emb.position_embedding.weight.data.copy_(pe)
            emb.num_patches, emb.num_positions, emb.image_size = g1 * g1, g1 * g1 + 1, P
            emb.register_buffer("position_ids", torch.arange(g1 * g1 + 1).unsqueeze(0), persistent=False)
            vit.config.image_size = P
        self.vit, self.P, self.g, self.layers = vit, P, P // ps, tuple(CFG.CLIP_LAYERS)
        dc = CFG.CLIP_DECODER_CH
        n_up = int(round(math.log2(ps)))
        chs = [dc] + [max(dc // 2 ** (k + 1), 32) for k in range(n_up)]
        self.proj = nn.ModuleList([cbr(D, dc, 1) for _ in self.layers])
        self.fuse = cbr(dc * len(self.layers), dc)
        self.ups = nn.ModuleList([cbr(chs[k], chs[k + 1]) for k in range(n_up)])
        self.stem = nn.Sequential(cbr(in_channels, 32), cbr(32, 32))
        self.head = nn.Sequential(cbr(chs[-1] + 32, 32), nn.Conv2d(32, n_classes, 1))

    def forward(self, x):
        B, _, H, W = x.shape
        assert H == self.P and W == self.P, f"CLIP-ViT expects {self.P}x{self.P} inputs, got {H}x{W}"
        hs = self.vit(pixel_values=x, output_hidden_states=True).hidden_states
        fs = [pr(hs[l][:, 1:, :].transpose(1, 2).reshape(B, -1, self.g, self.g)) for l, pr in zip(self.layers, self.proj)]
        y = self.fuse(torch.cat(fs, 1))
        for blk in self.ups:
            y = blk(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        return self.head(torch.cat([y, self.stem(x)], 1))

    def param_groups(self, lr):
        enc = list(self.vit.parameters())
        ids = {id(p) for p in enc}
        rest = [p for p in self.parameters() if id(p) not in ids]
        return [{"params": enc, "lr": lr * (CFG.ENCODER_LR_MULT if self.pretrained else 1.0)}, {"params": rest, "lr": lr}]


# --------------------------------------------------------------------------- factory
def build_model(name, in_channels):
    if name == "unet":
        return UNet(in_channels, 1, CFG.UNET_BASE)
    if name == "deeplabv3plus":
        return DeepLabWrapper(in_channels)
    if name == "clip_vit":
        return CLIPViTSeg(in_channels)
    raise ValueError(name)


def count_params(m):
    return sum(p.numel() for p in m.parameters())
