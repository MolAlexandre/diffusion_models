from dit.DiT import DiT
from stable_diffusion.conditional.u_net_cond import UNetConditional


def data_shape(cfg: dict) -> tuple:
    """Forme de ce que le modèle débruite : (C, H, W), en pixels ou dans le latent du VAE."""
    img_size = cfg["data"]["img_size"]
    if cfg["rectified_flow"]["space"] == "pixel":
        return cfg["data"]["img_channels"], img_size, img_size
    factor = 2 ** (len(cfg["vae"]["channels"]) - 1)
    return cfg["vae"]["latent_ch"], img_size // factor, img_size // factor


def build_model(cfg: dict):
    """Le U-Net conditionnel ou le DiT du repo, inchangés : seule la cible change, v au lieu de ε."""
    ch, H, W = data_shape(cfg)
    rf = cfg["rectified_flow"]

    if rf["model"] == "unet":
        return UNetConditional(
            in_ch=ch,
            out_ch=ch,
            channels=cfg["unet"]["channels"],
            has_attn=cfg["unet"]["has_attn"],
            dim_time=cfg["unet"]["dim_time"],
            groups=cfg["unet"]["groups"],
            use_skip_connections=cfg["unet"]["skip_connection"],
            use_time_embedding=cfg["unet"]["time_embedding"],
            num_classes=rf["num_classes"],
        )

    if rf["model"] == "dit":
        pixel = rf["space"] == "pixel"
        return DiT(
            embed_dim=cfg["dit"]["embed_dim"],
            num_dit_block=cfg["dit"]["num_blocks"],
            num_heads=cfg["dit"]["num_heads"],
            H_latent=H,
            W_latent=W,
            patch_h=rf["pixel_patch"] if pixel else cfg["dit"]["patch_h"],
            patch_w=rf["pixel_patch"] if pixel else cfg["dit"]["patch_w"],
            ch_latent=ch,
            embed_time=cfg["dit"]["embed_time"],
            use_class=True,
            num_classes=rf["num_classes"],
        )

    raise ValueError(f"Modèle inconnu : {rf['model']}")
