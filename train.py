import os
import copy
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from PIL import Image
import torchvision.utils as vutils
from tqdm import tqdm

from config import Config, CIFAR10_CONFIG
from dataset import get_dataloader
from ddpm.noise_scheduler import NoiseScheduler
from ddpm.u_net import UNet
from ddpm.diffusion import DDPM


def make_gif(frames, output_path, nrow=2, duration=80):
    pil_frames = []
    for frame in frames:
        grid = vutils.make_grid(frame, nrow=nrow, padding=2)
        img  = (grid.permute(1, 2, 0).numpy() * 255).astype("uint8")
        pil_frames.append(Image.fromarray(img))
    pil_frames[0].save(
        output_path,
        save_all      = True,
        append_images = pil_frames[1:],
        loop          = 0,
        duration      = duration,
    )
    print(f"GIF sauvegardé : {output_path}  ({len(pil_frames)} frames)")

class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay     = decay
        self.ema_model = copy.deepcopy(model).eval()

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(p.data, alpha=1 - self.decay)

def save_checkpoint(ddpm, ema, optimizer, epoch, cfg: Config):
    os.makedirs(cfg.train.checkpoint_dir, exist_ok=True)
    path = os.path.join(cfg.train.checkpoint_dir, f"ckpt_epoch{epoch:04d}.pt")
    torch.save({
        "epoch":     epoch,
        "model":     ddpm.model.state_dict(),
        "ema_model": ema.ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, path)
    print(f"Checkpoint sauvegardé : {path}")

def load_checkpoint(path: str, ddpm: DDPM, ema: EMA, optimizer):
    ckpt = torch.load(path, map_location=ddpm.device)
    ddpm.model.load_state_dict(ckpt["model"])
    ema.ema_model.load_state_dict(ckpt["ema_model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    print(f"Checkpoint chargé : {path} (epoch {ckpt['epoch']})")
    return ckpt["epoch"]

def train(cfg: Config, resume_from: str = None):
    torch.manual_seed(cfg.seed)
    device = cfg.device
    print(f"Device : {device}")

    dataloader = get_dataloader(cfg.data)

    model = UNet(
        in_ch    = cfg.unet.in_ch,
        out_ch   = cfg.unet.out_ch,
        channels = cfg.unet.channels,
        has_attn = cfg.unet.has_attn,
        dim_time = cfg.unet.dim_time,
        groups   = cfg.unet.groups,
        use_skip_connections = cfg.unet.skip_connections,
        use_time_embedding = cfg.unet.time_embedding
    ).to(device)

    scheduler = NoiseScheduler(
        T          = cfg.scheduler.T,
        beta_start = cfg.scheduler.beta_start,
        beta_end   = cfg.scheduler.beta_end,
        device     = device,
    )

    ddpm      = DDPM(model, scheduler, device)
    ema       = EMA(model, decay=cfg.train.ema_decay)
    optimizer = Adam(model.parameters(), lr=cfg.train.lr)
    lr_sched  = CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)

    start_epoch = 0
    if resume_from:
        start_epoch = load_checkpoint(resume_from, ddpm, ema, optimizer)

    img_shape = (cfg.unet.in_ch, cfg.data.img_size, cfg.data.img_size)

    for epoch in range(start_epoch, cfg.train.epochs):
        model.train()
        total_loss = 0.0

        for x0, _ in tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg.train.epochs}"):
            x0 = x0.to(device)
            optimizer.zero_grad()
            loss = ddpm.compute_loss(x0)
            loss.backward()
            if cfg.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
            ema.update(model)
            total_loss += loss.item()

        lr_sched.step()
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1:4d}/{cfg.train.epochs}]  loss={avg_loss:.4f}  lr={lr_sched.get_last_lr()[0]:.2e}")

        # Sampling + GIF à chaque sample_every
        if (epoch + 1) % cfg.train.sample_every == 0:
            os.makedirs(cfg.train.output_dir, exist_ok=True)
            ddpm_ema = DDPM(ema.ema_model, scheduler, device)
            samples, frames = ddpm_ema.sample(cfg.train.n_samples, img_shape, capture_every=5)

            grid = vutils.make_grid(samples, nrow=2, padding=2)
            vutils.save_image(grid, f"{cfg.train.output_dir}/samples_epoch{epoch+1:04d}.png")
            make_gif(frames, f"{cfg.train.output_dir}/diffusion_epoch{epoch+1:04d}.gif", nrow=2, duration=80)

        if (epoch + 1) % cfg.train.save_every == 0:
            save_checkpoint(ddpm, ema, optimizer, epoch + 1, cfg)

    print("Entraînement terminé.")


if __name__ == "__main__":
    cfg = CIFAR10_CONFIG
    # train(cfg, resume_from="./checkpoints/ckpt_epoch0050.pt")
    train(cfg)
