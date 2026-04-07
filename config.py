from dataclasses import dataclass, field
from typing import List
import torch


# ─────────────────────────────────────────
# Blocs partagés
# ─────────────────────────────────────────

@dataclass
class UNetConfig:
    in_ch: int = 3
    out_ch: int = 3
    channels: List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    has_attn: List[bool] = field(default_factory=lambda: [False, True, True, True])
    dim_time: int = 128
    groups: int = 8
    num_heads: int = 4
    time_embedding: bool = True
    skip_connection: bool = True
    num_classes: int = 10 
    img_cond: bool = False 
    img_cond_input_ch: int = 1
    img_cond_output_ch: int = 4

@dataclass
class SchedulerConfig:
    T: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02

@dataclass
class DataConfig:
    dataset: str = "CIFAR10"
    data_dir: str = "./data"
    img_size: int = 32
    img_channels: int = 3 # utilisé pour les transforms
    batch_size: int = 64
    num_workers: int = 4

@dataclass
class TrainConfig:
    epochs: int = 10
    disc_start : int = 2
    lr: float = 2e-4
    save_every: int = 5
    sample_every: int = 5
    n_samples: int = 4
    checkpoint_dir: str = "./checkpoints"
    output_dir: str = "./output"
    

# ─────────────────────────────────────────
# Config DDPM (pixel space)
# ─────────────────────────────────────────

@dataclass
class DDPMConfig:
    unet: UNetConfig = field(default_factory=UNetConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    seed: int = 42

# ─────────────────────────────────────────
# Config LDM (latent space)
# ─────────────────────────────────────────

@dataclass
class VQVAEConfig:
    img_ch: int = 3
    latent_ch: int = 4
    channels: List[int] = field(default_factory=lambda: [64, 128, 256, 256])
    has_attn: List[bool] = field(default_factory=lambda: [False, False, False, False])
    groups: int = 32
    codebook_size: int = 8192
    embedding_dim: int = 4
    beta: float = 0.25

@dataclass
class DiscriminatorConfig:
    img_ch: int = 3

@dataclass
class LossConfig:
    lambda_lpips: float = 1.0
    lambda_pixel_rec: float = 1.0
    lambda_codebook: float = 1.0
    lambda_adv: float = 0.5
    lambda_kl: float = 1e-6

@dataclass
class TrainVQVAEConfig:
    epochs: int = 10
    lr: float = 4e-4
    disc_start: int = 1000  # step à partir duquel le discriminateur s'active

@dataclass
class TrainLDMConfig:
    epochs: int = 10
    lr: float = 2e-4
    disc_start: int = 2
    save_every: int = 5
    sample_every: int = 5
    n_samples: int = 4
    output_dir: str = "./output"
    p_uncond: float = 0.1 

# ─────────────────────────────────────────
# Config LDM (latent space)
# ─────────────────────────────────────────

@dataclass
class LDMConfig:
    vqvae: VQVAEConfig = field(default_factory=VQVAEConfig)
    discriminator: DiscriminatorConfig = field(default_factory=DiscriminatorConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    unet: UNetConfig = field(default_factory=UNetConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train_vqvae: TrainVQVAEConfig = field(default_factory=TrainVQVAEConfig)
    train: TrainLDMConfig = field(default_factory=TrainLDMConfig)
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    seed: int = 42

# ─────────────────────────────────────────
# Presets DDPM
# ─────────────────────────────────────────

DDPM_MNIST = DDPMConfig(
    unet=UNetConfig(
        in_ch=1, out_ch=1,
        channels=[32, 64, 128],
        has_attn=[False, False, True],
        dim_time=128,
    ),
    scheduler=SchedulerConfig(T=1000),
    data=DataConfig(dataset="MNIST", img_size=32, img_channels=1, batch_size=128),
    train=TrainConfig(epochs=20, n_samples=4),
)

DDPM_CIFAR10 = DDPMConfig(
    unet=UNetConfig(
        channels=[64, 128, 256],
        has_attn=[False, True, True],
        dim_time=128,
    ),
    scheduler=SchedulerConfig(T=1000),
    data=DataConfig(dataset="CIFAR10", img_size=32, img_channels=3, batch_size=128),
    train=TrainConfig(epochs=50, n_samples=4),
)

# ─────────────────────────────────────────
# Presets LDM
# ─────────────────────────────────────────

LDM_MNIST = LDMConfig(
    vqvae=VQVAEConfig(
        img_ch=1, # MNIST = 1 channel
        latent_ch=4,
        channels=[32, 64, 128, 128],
        groups=16, # groups < min(channels) 
        embedding_dim=4,
    ),
    discriminator=DiscriminatorConfig(img_ch=1),
    unet=UNetConfig(
        in_ch=4, out_ch=4, # travaille dans l'espace latent (4 ch)
        channels=[64, 128, 256],
        has_attn=[False, False, False],
        dim_time=128,
        groups=8,
    ),
    scheduler=SchedulerConfig(T=1000),
    data=DataConfig(dataset="MNIST", img_size=32, img_channels=1, batch_size=64),
    train_vqvae=TrainVQVAEConfig(epochs=10, lr=4e-4, disc_start=500),
    train=TrainLDMConfig(epochs=10, lr=2e-4, n_samples=2),
)

LDM_CIFAR10 = LDMConfig(
    vqvae=VQVAEConfig(img_ch=3, latent_ch=4),
    discriminator=DiscriminatorConfig(img_ch=3),
    unet=UNetConfig(
        in_ch=4, out_ch=4,
        channels=[64, 128, 256],
        has_attn=[False, False, False],
        dim_time=128,
    ),
    scheduler=SchedulerConfig(T=1000),
    data=DataConfig(dataset="CIFAR10", img_size=32, img_channels=3, batch_size=64),
    train_vqvae=TrainVQVAEConfig(epochs=20, disc_start=1000),
    train=TrainLDMConfig(epochs=50, n_samples=4),
)

LDM_MNIST_CONDITIONAL = LDMConfig(
    vqvae=VQVAEConfig(
        img_ch=1,
        latent_ch=4,
        channels=[32, 64, 128, 128],
        groups=16,
        embedding_dim=4,
    ),
    discriminator=DiscriminatorConfig(img_ch=1),
    unet=UNetConfig(
        in_ch=4, out_ch=4,
        channels=[64, 128, 256],
        has_attn=[False, False, False],
        dim_time=128,
        groups=8,
        num_classes=10,
    ),
    scheduler=SchedulerConfig(T=1000),
    data=DataConfig(dataset="MNIST", img_size=32, img_channels=1, batch_size=64),
    train_vqvae=TrainVQVAEConfig(epochs=10, lr=4e-4, disc_start=500),
    train=TrainLDMConfig(epochs=15, lr=2e-4, n_samples=4, p_uncond=0.1),
)

LDM_CELEBA_CONDITIONAL = LDMConfig(
    vqvae=VQVAEConfig(
        img_ch=3,
        latent_ch=4,
        channels=[32, 64, 128, 128], 
        has_attn=[False,False,False,True],
        groups=32,
        embedding_dim=4,
    ),
    discriminator=DiscriminatorConfig(img_ch=3),
    unet=UNetConfig(
        img_cond=True,
        in_ch=4, out_ch=4,
        channels=[64, 128, 256],
        has_attn=[False, False, True],
        dim_time=256,
        groups=32,
        num_classes=None,
    ),
    scheduler=SchedulerConfig(T=1000),
    data=DataConfig(dataset="CelebA", img_size=64, img_channels=3, batch_size=32,num_workers=4),
    train_vqvae=TrainVQVAEConfig(epochs=25, lr=4e-4, disc_start=1000),
    train=TrainLDMConfig(epochs=100, lr=1e-4, n_samples=2, p_uncond=0.1),
)


LDM_CIFAR_CONDITIONAL = LDMConfig(
    vqvae=VQVAEConfig(
        img_ch=3,
        latent_ch=4,
        channels=[32, 64, 128, 128],
        has_attn=[False,False,False,True],
        groups=16,
        embedding_dim=4,
    ),
    discriminator=DiscriminatorConfig(img_ch=3),
    unet=UNetConfig(
        in_ch=4, out_ch=4,
        channels=[64, 128, 256],
        has_attn=[False, False, True],
        dim_time=128,
        groups=32,
        num_classes=10,
    ),
    scheduler=SchedulerConfig(T=1000),
    data=DataConfig(dataset="CIFAR10", img_size=32, img_channels=3, batch_size=64),
    train_vqvae=TrainVQVAEConfig(epochs=10, lr=4e-4, disc_start=500),
    train=TrainLDMConfig(epochs=10, lr=2e-4, n_samples=2, p_uncond=0.1),
)

@dataclass
class Config:
    mode: str = "ddpm"          # "ddpm" | "ldm" | "vae"
    unet: UNetConfig = field(default_factory=UNetConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    # Spécifique LDM/VAE
    vqvae: VQVAEConfig = field(default_factory=VQVAEConfig)
    discriminator: DiscriminatorConfig = field(default_factory=DiscriminatorConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train_vqvae: TrainVQVAEConfig = field(default_factory=TrainVQVAEConfig)
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    seed: int = 42