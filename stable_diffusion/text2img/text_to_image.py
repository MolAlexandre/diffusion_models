import torch
import torch.nn as nn
import torch.nn.functional as F

from ddim.noise_scheduler import DDIMScheduler
from ddpm.noise_scheduler import NoiseScheduler
from stable_diffusion.autoencoder.vae import load_vae
from stable_diffusion.text.clip_text import CLIPTextEncoder, build_text_encoder
from stable_diffusion.text.tokenizer import Tokenizer, build_tokenizer
from stable_diffusion.text2img.u_net_text import UNetText
from stable_diffusion.utils.latent_scale import ScaledAutoencoder


class TextToImage(nn.Module):
    """Text encoder, U-Net et VAE réunis. Ils ne se parlent que par des tenseurs : context (B, L, D) et latent (B, 4, h, w)."""
    def __init__(self, model: UNetText, text_encoder: CLIPTextEncoder, tokenizer: Tokenizer,
                 autoencoder: ScaledAutoencoder, scheduler: NoiseScheduler, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.model = model
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.autoencoder = autoencoder
        self.scheduler = scheduler
        self.ddim = DDIMScheduler(
            T=len(scheduler.betas),
            beta_start=scheduler.betas[0].item(),
            beta_end=scheduler.betas[-1].item(),
            device=device
        )

    def learned(self) -> nn.ModuleDict:
        """Ce qui apprend, donc ce que suit l'EMA et ce que l'on sauvegarde. Un text encoder gelé n'en fait pas partie."""
        networks = {"unet": self.model}
        if any(p.requires_grad for p in self.text_encoder.parameters()):
            networks["text_encoder"] = self.text_encoder
        return nn.ModuleDict(networks)

    def save(self, path: str, weights: dict | None = None):
        weights = self.learned().state_dict() if weights is None else weights
        torch.save({"weights": weights, "latent_scale": self.autoencoder.scale}, path)

    def load(self, path: str):
        state = torch.load(path, map_location=self.device)
        self.learned().load_state_dict(state["weights"])
        self.autoencoder.scale = state["latent_scale"]

    def encode_text(self, textes: list[str]) -> dict[str, torch.Tensor]:
        context, _ = self.text_encoder(self.tokenizer(textes).to(self.device))
        return {"context": context}  # (B, L, D)

    @torch.no_grad()
    def encode_image(self, x0: torch.Tensor):
        z, _, _ = self.autoencoder.encode(x0)
        return z

    @torch.no_grad()
    def decode(self, z: torch.Tensor):
        images = self.autoencoder.decode(z)
        return ((images.clamp(-1, 1) + 1) / 2).cpu()

    def compute_loss(self, x0: torch.Tensor, captions: list[str], p_uncond: float = 0.1, **extra):
        z0 = self.encode_image(x0)
        B = z0.shape[0]

        # Une légende sur dix est vidée : le même réseau apprend aussi à prédire sans texte, pour le CFG
        dropped = torch.rand(B) < p_uncond
        captions = ["" if drop else c for c, drop in zip(captions, dropped)]
        cond = self.encode_text(captions, **extra)

        t = torch.randint(0, len(self.scheduler.betas), (B,), device=self.device)
        noise = torch.randn_like(z0)
        z_t = self.scheduler.q_sample(z0, t, noise)
        pred_noise = self.model(z_t, t, **cond)
        return F.mse_loss(pred_noise, noise)

    def guided_noise(self, z, t, cond: dict, uncond: dict | None, guidance_scale: float):
        if uncond is None:
            return self.model(z, t, **cond)
        both = {k: torch.cat([cond[k], uncond[k]]) for k in cond}
        eps_cond, eps_uncond = self.model(z.repeat(2, 1, 1, 1), t.repeat(2), **both).chunk(2)
        return eps_uncond + guidance_scale * (eps_cond - eps_uncond)

    def denoise(self, z, timesteps, prompts, negative_prompt="", guidance_scale=7.5, eta=0.0, z0=None, mask=None, **extra):
        """La boucle DDIM, commune à sample, img2img et inpaint. timesteps va du plus bruité au plus propre."""
        self.eval()
        # Le texte ne dépend pas de t : on l'encode une fois pour toute la boucle
        cond = self.encode_text(prompts, **extra)
        uncond = None
        if guidance_scale != 1.0:   # à w = 1 la prédiction sans condition disparaît, et le negative prompt avec
            uncond = self.encode_text([negative_prompt] * len(prompts), **extra)

        for t_val, t_prev_val in zip(timesteps[:-1], timesteps[1:]):
            t = torch.full((len(z),), t_val, device=self.device, dtype=torch.long)
            t_prev = torch.full((len(z),), t_prev_val, device=self.device, dtype=torch.long)
            pred_noise = self.guided_noise(z, t, cond, uncond, guidance_scale)
            z = self.ddim.ddim_step(t, t_prev, z, pred_noise, eta, clip=False)
            if mask is not None:
                z = mask * z + (1 - mask) * self.scheduler.q_sample(z0, t_prev)  # autour du trou, l'image d'origine
        return self.decode(z)

    @torch.no_grad()
    def sample(self, prompts: list[str], latent_shape: tuple, num_steps: int = 50, **options):
        """Texte → image. options : negative_prompt, guidance_scale, eta."""
        z = torch.randn(len(prompts), *latent_shape, device=self.device)
        return self.denoise(z, self.ddim.set_timesteps(num_steps), prompts, **options)

    @torch.no_grad()
    def img2img(self, x0: torch.Tensor, prompts: list[str], strength: float = 0.75, num_steps: int = 50, **options):
        """On bruite l'image jusqu'à un niveau intermédiaire, puis on déroule la fin de la boucle avec le nouveau prompt."""
        timesteps = self.ddim.set_timesteps(num_steps)
        n = round(strength * (len(timesteps) - 1))  # strength 0 : l'image ne bouge pas, 1 : il n'en reste presque rien
        timesteps = timesteps[len(timesteps) - 1 - n:]
        t_start = torch.full((len(x0),), timesteps[0], device=self.device, dtype=torch.long)
        z = self.scheduler.q_sample(self.encode_image(x0), t_start)
        return self.denoise(z, timesteps, prompts, **options)

    @torch.no_grad()
    def inpaint(self, x0: torch.Tensor, mask: torch.Tensor, prompts: list[str], num_steps: int = 50, **options):
        """mask (B, 1, H, W) vaut 1 dans le trou. Sans réentraînement : on réimpose le reste de l'image à chaque pas."""
        z0 = self.encode_image(x0)
        mask = F.adaptive_max_pool2d(mask, z0.shape[-2:])   # une case du latent touchée par le trou est à refaire
        z = torch.randn_like(z0)
        return self.denoise(z, self.ddim.set_timesteps(num_steps), prompts, z0=z0, mask=mask, **options)


def build_text2img(cfg: dict, vae_path: str) -> TextToImage:
    """Le modèle complet, prêt à entraîner ou à charger avec .load(...)."""
    device = cfg["device"]
    tokenizer = build_tokenizer(cfg["text_encoder"])
    text_encoder = build_text_encoder(cfg["text_encoder"], tokenizer).to(device)
    model = UNetText(
        in_ch=cfg["vae"]["latent_ch"],
        out_ch=cfg["vae"]["latent_ch"],
        context_dim=text_encoder.dim,
        **cfg["unet_text"],
    ).to(device)
    scheduler = NoiseScheduler(
        T=cfg["scheduler"]["T"],
        beta_start=cfg["scheduler"]["beta_start"],
        beta_end=cfg["scheduler"]["beta_end"],
        device=device,
    )
    vae = ScaledAutoencoder(load_vae(cfg, vae_path))    # l'échelle est mesurée à l'entraînement, puis rangée avec les poids
    return TextToImage(model, text_encoder, tokenizer, vae, scheduler, device)


def latent_shape(cfg: dict) -> tuple:
    size = cfg["data"]["img_size"] // 2 ** (len(cfg["vae"]["channels"]) - 1)    # 32×32 → 8×8
    return cfg["vae"]["latent_ch"], size, size
