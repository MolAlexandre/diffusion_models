import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
from config import DataConfig

def get_transforms(img_size: int, img_channels: int) -> T.Compose:
    """Le UNet prédit le bruit sur des images dans l'espace [-1,1]."""
    mean = [0.5] * img_channels
    std  = [0.5] * img_channels  
    transforms = [T.Resize((img_size, img_size))]
    if img_channels == 3:
        transforms.append(T.RandomHorizontalFlip()) 
    transforms += [T.ToTensor(), T.Normalize(mean, std)] # [0, 255] -> [0, 1] -> [-1, 1]
    return T.Compose(transforms)


def get_dataloader(cfg: DataConfig) -> DataLoader:
    transforms = get_transforms(cfg.img_size, cfg.img_channels)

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