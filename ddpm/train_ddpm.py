import torch
from torch.optim import Adam
from tqdm import tqdm

from config import Config
from dataset import get_dataloader
from ddpm.noise_scheduler import NoiseScheduler
from ddpm.u_net import UNet
from ddpm.diffusion import DDPM

def load_checkpoint(path: str, ddpm: DDPM, optimizer: Adam):
    ckpt = torch.load(path, map_location=ddpm.device)
    ddpm.model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    print(f"Checkpoint chargé : {path} (epoch {ckpt['epoch']})")
    return ckpt["epoch"]

def train(cfg: Config, resume_from: str = None, save_path: str = None):
    torch.manual_seed(cfg.seed)
    device = cfg.device
    print(f"Device : {device}")

    dataloader = get_dataloader(cfg.data)

    model = UNet(
        in_ch = cfg.unet.in_ch,
        out_ch = cfg.unet.out_ch,
        channels = cfg.unet.channels,
        has_attn = cfg.unet.has_attn,
        dim_time = cfg.unet.dim_time,
        groups = cfg.unet.groups,
        use_skip_connections = cfg.unet.skip_connection,
        use_time_embedding = cfg.unet.time_embedding
    ).to(device)

    scheduler = NoiseScheduler(
        T = cfg.scheduler.T,
        beta_start = cfg.scheduler.beta_start,
        beta_end = cfg.scheduler.beta_end,
        device = device,
    )

    ddpm = DDPM(model, scheduler, device)
    optimizer = Adam(model.parameters(), lr=cfg.train.lr)

    start_epoch = 0
    if resume_from:
        start_epoch = load_checkpoint(resume_from, ddpm, optimizer)

    for epoch in range(start_epoch, cfg.train.epochs):
        model.train()
        total_loss = []

        for x0, _ in tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg.train.epochs}"):
            x0 = x0.to(device)
            optimizer.zero_grad()
            loss = ddpm.compute_loss(x0)
            loss.backward()
            optimizer.step()
            total_loss.append(loss.item())

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1:4d}/{cfg.train.epochs}], loss={avg_loss:.4f}")
    
    torch.save(model.state_dict(), save_path)
    print(f"Poids ddpm Unet sauvegardés : {save_path}")


if __name__ == "__main__":
    from config import DDPM_CIFAR10
    import os
    cfg = DDPM_CIFAR10
    # train(cfg, resume_from="./checkpoints/ckpt_epoch0050.pt")
    folder = os.makedirs("save_model", exist_ok=True)
    train(cfg, save_path=f"{folder}/ddpm.pth")
