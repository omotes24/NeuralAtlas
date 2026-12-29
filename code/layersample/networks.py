"""The 36 public networks, and how every block of them is read.

    NETWORKS[name] = (short name, siblings, task, millions of pictures it has learned from)
    load(name, device) -> f(pictures) = (features [n, all channels], channels of every block), side of the pictures

A layer is one block.  Its features are the means of the channels over the positions; class tokens are not used.
Names that start with "tv:" come from torchvision, "hub:" from torch.hub, "hf:" from transformers, all others from timm."""

import numpy as np
import torch

NETWORKS = {
    # labels
    "tv:resnet50": ("R50", "r50", "label", 1.28),
    "tv:resnet152": ("R152", "r50", "label", 1.28),
    "tv:vit_b_16": ("ViT-B", "vit", "label", 1.28),
    "tv:swin_t": ("Swin-T", "swin", "label", 1.28),
    "tv:convnext_tiny": ("ConvNeXt-T", "convnext", "label", 1.28),
    "tv:vgg16": ("VGG16", "vgg", "label", 1.28),
    "deit3_base_patch16_224.fb_in1k": ("DeiT3-B", "deit", "label", 1.28),
    "efficientnet_b0.ra_in1k": ("EffNet-B0", "effnet", "label", 1.28),
    "regnety_032.ra_in1k": ("RegNetY", "regnet", "label", 1.28),
    "densenet121.tv_in1k": ("DenseNet", "densenet", "label", 1.28),
    "inception_v3.tv_in1k": ("Inception", "inception", "label", 1.28),
    "convnext_base.fb_in22k": ("ConvNeXt-B22k", "convnext22", "label", 14),
    "vit_base_patch16_224.augreg_in21k": ("ViT-B21k", "vit21", "label", 14),
    "resnetv2_50x1_bit.goog_in21k": ("BiT-R50", "bit", "label", 14),
    "mixer_b16_224.goog_in21k": ("Mixer-B", "mixer", "label", 14),
    "swin_tiny_patch4_window7_224.ms_in22k": ("Swin-T22k", "swin22", "label", 14),
    "beitv2_base_patch16_224.in1k_ft_in22k": ("BEiTv2-B", "beit", "label", 14),
    "resnext101_32x8d.fb_wsl_ig1b_ft_in1k": ("WSL-X101", "wsl", "label", 940),
    # sentences
    "hf:openai/clip-vit-large-patch14": ("CLIP-L", "openai", "text", 400),
    "resnet50_clip.openai": ("CLIP-R50", "openai", "text", 400),
    "vit_base_patch16_clip_224.laion400m_e32": ("LAION400M-B", "laion", "text", 400),
    "vit_base_patch16_clip_224.laion2b": ("LAION2B-B", "laion", "text", 2320),
    "vit_base_patch16_siglip_224.webli": ("SigLIP-B", "siglip", "text", 9000),
    "resnet50_clip.cc12m": ("CC12M-R50", "cc12m", "text", 12),
    "resnet50_clip.yfcc15m": ("YFCC-R50", "yfcc", "text", 15),
    "aimv2_large_patch14_224.apple_pt": ("AIMv2-L", "aim", "text", 12000),
    # pictures alone
    "vit_small_patch14_dinov2.lvd142m": ("DINOv2-S", "dinov2", "self", 142),
    "hub:dinov2_vitb14": ("DINOv2-B", "dinov2", "self", 142),
    "hub:dinov2_vitl14": ("DINOv2-L", "dinov2", "self", 142),
    "vit_base_patch16_dinov3.lvd1689m": ("DINOv3-B", "dinov3", "self", 1689),
    "hub:dino_resnet50": ("DINO-R50", "dino", "self", 1.28),
    "vit_base_patch16_224.dino": ("DINO-B", "dino", "self", 1.28),
    # hidden parts
    "vit_base_patch16_224.mae": ("MAE-B", "mae", "masked", 1.28),
    "hiera_base_224.mae": ("Hiera-B", "hiera", "masked", 1.28),
    "convnextv2_tiny.fcmae": ("FCMAE-T", "fcmae", "masked", 1.28),
    "eva02_base_patch14_224.mim_in22k": ("EVA02-B", "eva", "masked", 14),
}
TASKS = ("label", "text", "self", "masked")
SIBLINGS = {name: row[1] for name, row in NETWORKS.items()}
TASK = {row[1]: row[2] for row in NETWORKS.values()}

# the build of a network:  ResNet includes ResNeXt, BiT and the ResNets of CLIP, ConvNeXt its second version, ViT all plain vision transformers
BUILD = dict.fromkeys(NETWORKS, "ViT")
BUILD |= dict.fromkeys(["tv:resnet50", "tv:resnet152", "resnetv2_50x1_bit.goog_in21k", "resnext101_32x8d.fb_wsl_ig1b_ft_in1k", "resnet50_clip.openai", "resnet50_clip.cc12m", "resnet50_clip.yfcc15m", "hub:dino_resnet50"], "ResNet")
BUILD |= dict.fromkeys(["tv:convnext_tiny", "convnext_base.fb_in22k", "convnextv2_tiny.fcmae"], "ConvNeXt")
BUILD |= dict.fromkeys(["tv:swin_t", "swin_tiny_patch4_window7_224.ms_in22k"], "Swin")
BUILD |= {q: NETWORKS[q][0] for q in ("tv:vgg16", "efficientnet_b0.ra_in1k", "regnety_032.ra_in1k", "densenet121.tv_in1k", "inception_v3.tv_in1k", "mixer_b16_224.goog_in21k", "hiera_base_224.mae")}

# six folds;  siblings are always in the same fold
FOLDS = {
    1: ["dinov2", "openai", "mae", "vit", "vit21", "deit"],
    2: ["dinov3", "laion", "hiera", "swin", "swin22"],
    3: ["dino", "siglip", "fcmae", "convnext", "convnext22"],
    4: ["cc12m", "yfcc", "eva", "r50", "bit", "wsl"],
    5: ["aim", "beit", "vgg", "inception", "densenet"],
    6: ["effnet", "regnet", "mixer"],
}
FOLD = {q: next(k for k, out in FOLDS.items() if SIBLINGS[q] in out) for q in NETWORKS}


def others(q, same_build=False):
    """the networks whose features are used to foretell the network q:  those of the other folds that are of another build
    (same_build: all networks of the other folds, Section 7)"""
    return [n for n in NETWORKS if FOLD[n] != FOLD[q] and (same_build or BUILD[n] != BUILD[q])]


# convolutional networks;  a population made from them is tried on all others, and the other way round (Section 7)
CNN = [q for q, row in NETWORKS.items() if row[1] in "r50 vgg convnext effnet regnet densenet inception convnext22 bit wsl cc12m yfcc fcmae".split() or q in ("resnet50_clip.openai", "hub:dino_resnet50")]


def chosen(blocks, most=14):
    """the blocks that are used: all of them, or 14 at equal distances from the first to the last"""
    return list(range(blocks)) if blocks <= most else [int(k) for k in np.unique(np.linspace(0, blocks - 1, most).round().astype(int))]


def blocks_of(net):
    """the blocks of a network of timm, torchvision or transformers, in the order of the computation"""
    net = getattr(net, "trunk", net)
    if hasattr(net, "vision_model"):
        return list(net.vision_model.encoder.layers)
    if hasattr(net, "encoder"):
        return list(net.encoder.layers)
    if hasattr(net, "blocks"):
        flat = len(net.blocks) == 0 or not isinstance(net.blocks[0], torch.nn.Sequential)
        return list(net.blocks) if flat else [b for stage in net.blocks for b in stage]
    for a in ("stages", "layers"):
        if hasattr(net, a):
            return [b for s in getattr(net, a) for b in (s.blocks if hasattr(s, "blocks") else s.children())]
    if hasattr(net, "layer1"):
        return [b for stage in (net.layer1, net.layer2, net.layer3, net.layer4) for b in stage]
    if hasattr(net, "s1"):
        return [b for stage in (net.s1, net.s2, net.s3, net.s4) for b in stage.children()]
    if hasattr(net, "features"):
        dense = [m for m in net.features.modules() if type(m).__name__ == "DenseLayer"]
        relu = [m for m in net.features if isinstance(m, torch.nn.ReLU)]
        return dense or relu or [b for k in (1, 3, 5, 7) for b in net.features[k]]  # DenseNet, VGG, torchvision's ConvNeXt and Swin
    return [m for name, m in net.named_children() if name.startswith("Mixed")]  # Inception


def load(name, device="cuda", pretrained=True):
    mean, std, side, first = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 224, 0
    if name.startswith("tv:"):
        import torchvision

        net = torchvision.models.get_model(name[3:], weights="IMAGENET1K_V1" if pretrained else None)
        first = 1 if "vit" in name else 0
    elif name == "hub:dino_resnet50":
        net = torch.hub.load("facebookresearch/dino:main", "dino_resnet50", pretrained=pretrained)
    elif name.startswith("hub:dinov2"):
        net, first = torch.hub.load("facebookresearch/dinov2", name[4:], pretrained=pretrained), 1
    elif name.startswith("hf:"):
        from transformers import CLIPVisionModel

        net, first = CLIPVisionModel.from_pretrained(name[3:]), 1
    else:
        import timm

        net = timm.create_model(name, pretrained=pretrained, num_classes=0)
        c = net.pretrained_cfg
        mean, std, first = c["mean"], c["std"], getattr(net, "num_prefix_tokens", 0) or 0
        side = c["input_size"][-1] if c.get("fixed_input_size") or c["input_size"][-1] in (224, 256, 299) else 224
    net = net.to(device).eval().requires_grad_(False)
    channels_last, kept = "swin" in name, []

    def keep(_, __, out):
        h = out[0] if isinstance(out, (tuple, list)) else out
        if h.ndim == 3:
            h = h[:, first:].mean(1)
        else:
            h = h.mean((1, 2)) if channels_last else h.mean((2, 3))
        kept.append(h.float())

    for block in blocks_of(net):
        block.register_forward_hook(keep)
    m, s = (torch.tensor(v, device=device)[None, :, None, None] for v in (mean, std))

    @torch.no_grad()
    def f(x):
        """x: pictures [n, 3, side, side] with values from 0 to 1"""
        kept.clear()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            net((x - m) / s)
        return torch.cat(kept, 1), [h.shape[1] for h in kept]

    f.net = net
    return f, side
