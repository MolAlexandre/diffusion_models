import torch
import torch.nn as nn

from ddpm.noise_scheduler import NoiseScheduler
from stable_diffusion.autoencoder.vae import load_vae
from stable_diffusion.sdxl.micro_conditioning import MicroConditioning, perfect_image
from stable_diffusion.text.clip_text import CLIPTextEncoder, build_text_encoder
from stable_diffusion.text.tokenizer import Tokenizer, build_tokenizer
from stable_diffusion.text2img.text_to_image import TextToImage
from stable_diffusion.text2img.u_net_text import UNetText
from stable_diffusion.utils.latent_scale import ScaledAutoencoder

# Le U-Net de SDXL est celui de SD 1.x avec d'autres réglages : UNetText(**SDXL_UNET), 2,57 milliards de paramètres
# context_dim = 768 + 1280 | vector_dim = 1280 + 6 * 256
SDXL_UNET = dict(model_ch=320, channel_mult=[1, 2, 4], depths=[0, 2, 10], mid_depth=10,
                 context_dim=2048, head_dim=64, vector_dim=2816)


class SDXL(TextToImage):
    """Trois changements : un U-Net plus profond en bas, deux text encoders, et l'image décrite par six nombres."""
    def __init__(self, model: UNetText, text_encoder: CLIPTextEncoder, text_encoder_2: CLIPTextEncoder,
                 tokenizer: Tokenizer, tokenizer_2: Tokenizer, autoencoder: ScaledAutoencoder,
                 scheduler: NoiseScheduler, img_size: int = 32, micro_dim: int = 256, device: str = "cpu"):
        super().__init__(model, text_encoder, tokenizer, autoencoder, scheduler, device)
        self.text_encoder_2 = text_encoder_2
        self.tokenizer_2 = tokenizer_2
        self.img_size = img_size
        self.micro_emb = MicroConditioning(micro_dim)

    def learned(self) -> nn.ModuleDict:
        networks = super().learned()
        if any(p.requires_grad for p in self.text_encoder_2.parameters()):
            networks["text_encoder_2"] = self.text_encoder_2
        return networks

    def encode_text(self, textes: list[str], micro: torch.Tensor | None = None):
        seq_1, _ = self.text_encoder(self.tokenizer(textes).to(self.device))
        seq_2, pooled = self.text_encoder_2(self.tokenizer_2(textes).to(self.device))
        context = torch.cat([seq_1, seq_2], dim=-1)             # (B, L, D1 + D2) : les deux lectures de chaque mot

        if micro is None:
            micro = perfect_image(len(textes), self.img_size, self.device)
        vector = torch.cat([pooled, self.micro_emb(micro)], dim=-1)     # (B, D2 + 6*micro_dim) : tout ce qui est global
        return {"context": context, "vector": vector}


def build_sdxl(cfg: dict, vae_path: str) -> SDXL:
    device = cfg["device"]
    tokenizer = build_tokenizer(cfg["text_encoder"])
    tokenizer_2 = build_tokenizer(cfg["text_encoder_2"])
    text_encoder = build_text_encoder(cfg["text_encoder"], tokenizer).to(device)
    text_encoder_2 = build_text_encoder(cfg["text_encoder_2"], tokenizer_2).to(device)

    # La dernière couche d'un CLIP publié sert surtout à comparer texte et image : SDXL lit celle d'avant.
    # Un text encoder appris ici, avec le U-Net, n'a pas ce défaut
    text_encoder.penultimate = cfg["text_encoder"]["clip_dir"] is not None
    text_encoder_2.penultimate = cfg["text_encoder_2"]["clip_dir"] is not None

    micro_dim = cfg["train_sdxl"]["micro_dim"]
    model = UNetText(
        in_ch=cfg["vae"]["latent_ch"],
        out_ch=cfg["vae"]["latent_ch"],
        context_dim=text_encoder.dim + text_encoder_2.dim,
        vector_dim=text_encoder_2.dim_pooled + 6 * micro_dim,
        **cfg["unet_sdxl"],
    ).to(device)
    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )
    vae = ScaledAutoencoder(load_vae(cfg, vae_path))
    return SDXL(
        model, text_encoder, text_encoder_2, tokenizer, tokenizer_2, vae, scheduler,
        img_size=cfg["data"]["img_size"], micro_dim=micro_dim, device=device,
    )
