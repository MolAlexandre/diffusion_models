import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
from config import DataConfig


def get_transforms(img_size: int) -> T.Compose:
    """
    Normalise dans [-1, 1]: convention DDPM.
    Le UNet prédit le bruit sur des images dans cet espace.
    """
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),                          # [0, 255] → [0, 1]
        T.Normalize([0.5, 0.5, 0.5],           # [0, 1]   → [-1, 1]
                    [0.5, 0.5, 0.5]),
    ])


def get_dataloader(cfg: DataConfig) -> DataLoader:
    transforms = get_transforms(cfg.img_size)

    if cfg.dataset == "CIFAR10":
        dataset = torchvision.datasets.CIFAR10(
            root=cfg.data_dir, train=True, download=True, transform=transforms
        )
    elif cfg.dataset == "MNIST":
        dataset = torchvision.datasets.MNIST(
            root=cfg.data_dir, train=True, download=True, transform=transforms
        )
    elif cfg.dataset == "CelebA":
        dataset = torchvision.datasets.CelebA(
            root=cfg.data_dir, split="train", download=True, transform=transforms
        )
    elif cfg.dataset == "custom":
        dataset = torchvision.datasets.ImageFolder(
            root=cfg.data_dir, transform=transforms
        )
    else:
        raise ValueError(f"Dataset inconnu : {cfg.dataset}")

    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
    )