import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler, TensorDataset

from config_loader import load_config
from dataset import get_dataloader
from stable_diffusion.lora import add_lora, save_lora
from stable_diffusion.text.captions import style_captions
from stable_diffusion.text2img.text_to_image import build_text2img
from stable_diffusion.text2img.train_text2img import fit


def bold(x: torch.Tensor):
    return F.max_pool2d(x, kernel_size=3, stride=1, padding=1)  # chaque pixel prend le plus clair de ses voisins : trait épais


def slanted(x: torch.Tensor):
    shear = torch.tensor([[1., 0.4, 0.], [0., 1., 0.]]).repeat(len(x), 1, 1)
    grid = F.affine_grid(shear, x.shape, align_corners=False)
    return F.grid_sample(x + 1, grid, align_corners=False) - 1  # + 1 puis - 1 : le bord rempli par des 0 devient du noir


STYLES = {"bold": bold, "slanted": slanted, "none": lambda x: x}


def small_dataset(cfg: dict) -> TensorDataset:
    """Quelques images seulement, choisies par chiffre puis passées dans le style à apprendre."""
    digits, n_images = cfg["train_lora"]["digits"], cfg["train_lora"]["n_images"]
    images, labels = [], []
    for x0, label in get_dataloader(cfg["data"]).dataset:
        if digits is None or label in digits:
            images.append(x0)
            labels.append(label)
        if len(images) == n_images:
            break
    return TensorDataset(STYLES[cfg["train_lora"]["style"]](torch.stack(images)), torch.tensor(labels))


def train_lora(cfg: dict, vae_path: str, text2img_path: str, save_path: str = "lora.pth"):
    torch.manual_seed(cfg["seed"])
    device = cfg["device"]
    print(f"Device : {device}")

    pipe = build_text2img(cfg, vae_path)
    pipe.load(text2img_path)
    pipe.text_encoder.eval().requires_grad_(False)
    add_lora(pipe.model, rank=cfg["train_lora"]["rank"])

    n_lora = sum(p.numel() for p in pipe.model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in pipe.model.parameters())
    print(f"Paramètres entraînés : {n_lora} sur {n_total} ({100 * n_lora / n_total:.1f} %)")

    # Peu d'images, donc on les relit : steps_per_epoch batches tirés avec remise
    data = small_dataset(cfg)
    batch_size = cfg["train_lora"]["batch_size"]
    steps = cfg["data"].get("max_batches") or cfg["train_lora"]["steps_per_epoch"]
    sampler = RandomSampler(data, replacement=True, num_samples=steps * batch_size)
    dataloader = DataLoader(data, batch_size=batch_size, sampler=sampler, pin_memory=torch.cuda.is_available())

    def batch_loss(x0, label):
        return pipe.compute_loss(x0, style_captions(label), cfg["train_lora"]["p_uncond"])

    fit(pipe.model, batch_loss, dataloader, cfg["train_lora"], device)

    save_lora(pipe.model, save_path)
    print(f"Poids LoRA sauvegardés : {save_path}")


if __name__ == "__main__":
    import os
    cfg = load_config("config.yaml")
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_lora(
        cfg,
        vae_path=cfg["paths"]["vae_ckpt"],
        text2img_path=cfg["paths"]["text2img_ckpt"],
        save_path=cfg["paths"]["lora_ckpt"],
    )
