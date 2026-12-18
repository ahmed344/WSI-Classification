"""Model-specific loading and preprocessing for the shared native-20× grid."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from .artifacts import Crop
from .dataset import WSI_tiles
from .geometry import INPUT_SIZE


NORMALIZATION = {
    "hoptimus": ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)),
    "uni2h": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "genbio": ((0.697, 0.575, 0.728), (0.188, 0.240, 0.187)),
}


def preprocessing(model: str, tile_size: int) -> transforms.Compose:
    """Keep 20× pixels intact, downsample 40× once, then normalize per model."""
    if tile_size not in (INPUT_SIZE, 2 * INPUT_SIZE):
        raise ValueError(f"Unsupported calibrated tile width: {tile_size}")
    mean, std = NORMALIZATION[model]
    steps = []
    if tile_size != INPUT_SIZE:
        steps.append(transforms.Resize((INPUT_SIZE, INPUT_SIZE), antialias=True))
    return transforms.Compose([*steps, transforms.ToTensor(), transforms.Normalize(mean, std)])


def _local_vit(path: Path) -> torch.nn.Module:
    # The project's two local checkpoints contain full timm models, not state dicts.
    from timm.layers import Attention, GluMlp, LayerScale, PatchEmbed
    from timm.layers.format import Format
    from timm.layers.norm import LayerNorm
    from timm.models.vision_transformer import Block, VisionTransformer
    from torch.nn import Conv2d, Dropout, Identity, Linear, Sequential, SiLU

    classes = [GluMlp, PatchEmbed, LayerScale, Attention, VisionTransformer, Block,
               Format, LayerNorm, Dropout, Linear, SiLU, Identity, Conv2d, Sequential]
    with torch.serialization.safe_globals(classes):
        model = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    for module in model.modules():
        if isinstance(module, Attention) and not hasattr(module, "gate"):
            # Older ungated checkpoints predate the optional timm attention gate.
            module.gate = None
    return model


def _load_model(name: str, models: Path) -> torch.nn.Module:
    if name == "hoptimus":
        return _local_vit(models / "H-Optimus-0.pth")
    if name == "uni2h":
        if (models / "uni2-h.pth").is_file():
            return _local_vit(models / "uni2-h.pth")
        import timm

        return timm.create_model(
            "hf-hub:MahmoodLab/UNI2-h", pretrained=True, img_size=INPUT_SIZE,
            patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
            mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
            mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
            reg_tokens=8, dynamic_img_size=True,
        )
    if name == "genbio":
        from transformers import AutoModel

        return AutoModel.from_pretrained("genbio-ai/genbio-pathfm", trust_remote_code=True)
    raise ValueError(f"Unknown encoder: {name}")


class Encoder:
    """Run one frozen encoder, preserving the grid's row order."""

    def __init__(self, name: str, models: Path, batch_size: int, workers: int) -> None:
        self.name = name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _load_model(name, models).eval().to(self.device)
        self.batch_size = batch_size
        self.workers = workers

    @torch.inference_mode()
    def extract(self, crop: Crop) -> torch.Tensor:
        """Return one CPU feature row per selected center."""
        dataset = WSI_tiles(
            crop.link, crop.tiles, (crop.tile_size, crop.tile_size),
            preprocessing(self.name, crop.tile_size),
        )
        loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.workers, pin_memory=self.device.type == "cuda",
        )
        try:
            return torch.cat([self.model(batch.to(self.device)).cpu() for batch in loader])
        finally:
            dataset.close()
