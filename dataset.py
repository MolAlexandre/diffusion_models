import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T
from video.moving_mnist import MovingMNISTFrames


def get_transforms(img_size: int, img_channels: int) -> T.Compose:
    """Le UNet / VAE travaille avec des images dans [-1, 1]."""
    mean = [0.5] * img_channels
    std = [0.5] * img_channels

    transforms = [T.Resize((img_size, img_size))]
    if img_channels == 3:
        transforms.append(T.RandomHorizontalFlip())
    transforms += [T.ToTensor(), T.Normalize(mean, std)]  # [0,255]→[0,1]→[-1,1]
    return T.Compose(transforms)


def get_dataloader(cfg: dict) -> DataLoader:
    """
    cfg est un dict, typiquement cfg["data"] venant de config.yaml.
    Keys attendues:
      - dataset, data_dir, img_size, img_channels, batch_size, num_workers
      - max_batches (optionnel) : ne garde que les premiers batches
    """
    transforms = get_transforms(cfg["img_size"], cfg["img_channels"])

    if cfg["dataset"] == "CIFAR10":
        dataset = torchvision.datasets.CIFAR10(
            root=cfg["data_dir"], train=True, download=True, transform=transforms
        )
    elif cfg["dataset"] == "MNIST":
        dataset = torchvision.datasets.MNIST(
            root=cfg["data_dir"], train=True, download=True, transform=transforms
        )
    elif cfg["dataset"] == "CelebA":
        dataset = torchvision.datasets.CelebA(
            root=cfg["data_dir"], split="train", download=True, transform=transforms
        )
    elif cfg["dataset"] == "MovingMNIST":  # images isolées des vidéos de video/moving_mnist.py
        dataset = MovingMNISTFrames(
            cfg["data_dir"], img_size=cfg["img_size"], num_digits=cfg.get("num_digits", 2)
        )
    elif cfg["dataset"] == "custom":
        dataset = torchvision.datasets.ImageFolder(
            root=cfg["data_dir"], transform=transforms
        )
    else:
        raise ValueError(f"Dataset inconnu : {cfg['dataset']}")

    if cfg.get("max_batches"):
        n_images = min(len(dataset), cfg["max_batches"] * cfg["batch_size"])
        dataset = Subset(dataset, range(n_images))

    return DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )