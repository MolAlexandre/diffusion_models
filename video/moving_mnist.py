import copy
import math
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset, Subset

DIGIT_SIZE = 28


def bounce(position: torch.Tensor, margin: int) -> torch.Tensor:
    """Rebond sur les bords : le chiffre file tout droit dans une boîte dépliée, puis on la replie sur [0, margin]."""
    return margin - (position % (2 * margin) - margin).abs()


class MovingMNIST(Dataset):
    """
    Des chiffres de MNIST qui rebondissent dans un carré noir. Une vidéo se recalcule à partir de son indice :
    rien à télécharger de plus que MNIST, rien à stocker, et toujours les mêmes vidéos pour une même graine.
    num_images : images isolées ajoutées après les num_frames images du clip (entraînement commun de Latte).
    """
    def __init__(self, data_dir: str, img_size: int = 64, num_frames: int = 16, num_digits: int = 2,
                 num_images: int = 0, num_videos: int = 60_000, seed: int = 42):
        assert img_size > DIGIT_SIZE, f"il faut de la place pour bouger : img_size > {DIGIT_SIZE}"
        mnist = torchvision.datasets.MNIST(root=data_dir, train=True, download=True)
        self.digits, self.labels = mnist.data, mnist.targets  # (60000, 28, 28) en uint8, (60000,)
        self.img_size = img_size
        self.num_frames = num_frames
        self.num_digits = num_digits
        self.num_images = num_images
        self.num_videos = num_videos
        self.seed = seed

    def __len__(self):
        return self.num_videos

    def make_clip(self, num_frames: int, rng: torch.Generator):
        margin = self.img_size - DIGIT_SIZE  # le coin haut gauche d'un chiffre reste dans [0, margin]
        idx = torch.randint(len(self.digits), (self.num_digits,), generator=rng)
        start = torch.rand(self.num_digits, 2, generator=rng) * margin
        angle = 2 * math.pi * torch.rand(self.num_digits, generator=rng)
        speed = 0.1 * margin * torch.stack([angle.sin(), angle.cos()], dim=-1)  # (K, 2) : pixels par image

        t = torch.arange(num_frames).view(-1, 1, 1)
        corners = bounce(start + speed * t, margin).round().long()  # (F, K, 2)

        clip = torch.zeros(num_frames, self.img_size, self.img_size, dtype=torch.uint8)
        for frame, corner in zip(clip, corners):
            for digit, (row, col) in zip(self.digits[idx], corner.tolist()):
                window = frame[row:row + DIGIT_SIZE, col:col + DIGIT_SIZE]
                torch.maximum(window, digit, out=window)  # deux chiffres se croisent sans s'effacer
        return clip, self.labels[idx].expand(num_frames, -1)

    def __getitem__(self, i: int):
        rng = torch.Generator().manual_seed(self.seed + i)
        clips = [self.make_clip(self.num_frames, rng)]
        clips += [self.make_clip(1, rng) for _ in range(self.num_images)]  # chacune vient d'une autre vidéo

        video = torch.cat([clip for clip, _ in clips]).unsqueeze(1).float() / 127.5 - 1  # [-1, 1]
        labels = torch.cat([label for _, label in clips])
        return video, labels  # (F + num_images, 1, H, W), (F + num_images, num_digits)


class MovingMNISTFrames(MovingMNIST):
    """Des images isolées de ces vidéos, au format (image, label) des autres datasets : pour entraîner le VAE."""
    def __init__(self, data_dir: str, **kwargs):
        super().__init__(data_dir, num_frames=1, num_images=0, **kwargs)

    def __getitem__(self, i: int):
        video, labels = super().__getitem__(i)
        return video[0], labels[0]  # (1, H, W), (num_digits,)


def get_video_dataloader(cfg: dict, batch_size: int, num_frames: int, num_images: int = 0) -> DataLoader:
    dataset = MovingMNIST(
        data_dir=cfg["data"]["data_dir"],
        img_size=cfg["video"]["img_size"],
        num_frames=num_frames,
        num_digits=cfg["video"]["num_digits"],
        num_images=num_images,
        num_videos=cfg["video"]["num_videos"],
        seed=cfg["seed"],
    )
    if cfg["data"].get("max_batches"):
        dataset = Subset(dataset, range(cfg["data"]["max_batches"] * batch_size))

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def frames_config(cfg: dict) -> dict:
    """La même config, mais get_dataloader(cfg["data"]) y rend des images de Moving MNIST."""
    cfg = copy.deepcopy(cfg)
    cfg["data"]["dataset"] = "MovingMNIST"
    cfg["data"]["img_size"] = cfg["video"]["img_size"]
    cfg["data"]["num_digits"] = cfg["video"]["num_digits"]
    return cfg
