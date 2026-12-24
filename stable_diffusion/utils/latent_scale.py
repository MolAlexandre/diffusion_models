import torch
import torch.nn as nn


class ScaledAutoencoder(nn.Module):
    """
    Le noise schedule suppose des données de variance 1, et un latent ne l'est pas : 5,5 d'écart-type dans SD 1.x.
    On multiplie donc z par 1/écart-type avant la diffusion (0,18215 dans SD), et on divise avant le décodeur.
    S'enroule autour d'un VAE ou d'un VQ-VAE déjà entraîné : le reste du code ne voit pas la différence.
    """
    def __init__(self, autoencoder: nn.Module, scale: float = 1.0):
        super().__init__()
        self.autoencoder = autoencoder
        self.scale = scale

    def encode(self, x: torch.Tensor):
        z, *rest = self.autoencoder.encode(x)
        return (z.float() * self.scale, *rest)  # float : en précision mixte, le bruit et la cible restent en float32

    def decode(self, z: torch.Tensor):
        return self.autoencoder.decode(z / self.scale)


@torch.no_grad()
def measure_latent_scale(autoencoder: nn.Module, dataloader, device: str = "cpu", num_batches: int = 10) -> float:
    """1 / écart-type du latent, mesuré sur quelques batches d'images encodées."""
    latents = []
    for i, (x0, _) in enumerate(dataloader):
        if i == num_batches:
            break
        z, _, _ = autoencoder.encode(x0.to(device))
        latents.append(z.float())
    z = torch.cat(latents)  # (N, latent_ch, h, w)
    print(f"Latent : moyenne {z.mean().item():.3f}, écart-type {z.std().item():.3f}")
    return 1 / z.std().item()


if __name__ == "__main__":
    import os
    from config_loader import load_config
    from dataset import get_dataloader
    from stable_diffusion.autoencoder.vae import VAE
    from stable_diffusion.autoencoder.vqvae import VQVAE

    cfg = load_config("config.yaml")
    device = cfg["device"]
    dataloader = get_dataloader(cfg["data"])

    for name, autoencoder_class in {"vae": VAE, "vqvae": VQVAE}.items():
        path = cfg["paths"][f"{name}_ckpt"]
        if not os.path.exists(path):
            print(f"{name} : pas de poids dans {path}")
            continue
        autoencoder = autoencoder_class(**cfg[name]).to(device).eval()
        autoencoder.load_state_dict(torch.load(path, map_location=device))
        scale = measure_latent_scale(autoencoder, dataloader, device)
        print(f"À mettre dans config.yaml, section latent_scale, {name}: {scale:.5f}")
