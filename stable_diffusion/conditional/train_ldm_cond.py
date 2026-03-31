import torch 
import torch as nn 
from torch.optim import Adam
from stable_diffusion.conditional.u_net_cond import UNetConditional
from config import Config 
from ddpm.noise_scheduler import NoiseScheduler
from dataset import get_dataloader
from stable_diffusion.conditional.latent_diffusion_cond import LatentDiffusionConditional
from stable_diffusion.autoencoder.vqvae import VQVAE
from stable_diffusion.autoencoder.vae import VAE
from tqdm import tqdm

def train_ldm_cond(cfg: Config, vqvae_path:str ,save_path:str = "ldm_cond.pth"):
    torch.manual_seed(cfg.seed)
    device = cfg.device
    print(f"Device : {device}")

    vqvae = VQVAE(
        img_ch=cfg.vqvae.img_ch,
        latent_ch=cfg.vqvae.latent_ch,
        channels=cfg.vqvae.channels,
        has_attn=cfg.vqvae.has_attn,
        groups=cfg.vqvae.groups,
        codebook_size=cfg.vqvae.codebook_size,
        embedding_dim=cfg.vqvae.embedding_dim,
        beta=cfg.vqvae.beta,
        ).to(device)
    vqvae.load_state_dict(torch.load(vqvae_path, map_location=device))
    vqvae.eval()
    for p in vqvae.parameters():
        p.requires_grad = False

    dataloader = get_dataloader(cfg.data)

    model = UNetConditional(
        in_ch = cfg.unet.in_ch,
        out_ch = cfg.unet.out_ch,
        channels = cfg.unet.channels,
        has_attn = cfg.unet.has_attn,
        dim_time = cfg.unet.dim_time,
        groups = cfg.unet.groups,
        use_skip_connections= cfg.unet.skip_connection,
        use_time_embedding= cfg.unet.time_embedding,
        num_classes=cfg.unet.num_classes,  
        ).to(device)

    scheduler = NoiseScheduler(
        T = cfg.scheduler.T,
        beta_start = cfg.scheduler.beta_start,
        beta_end = cfg.scheduler.beta_end,
        device = device
        )
    
    optimizer = Adam(model.parameters(), lr=cfg.train.lr)
    ldm = LatentDiffusionConditional(
        model = model, 
        autoencoder = vqvae, 
        scheduler = scheduler,
        device= device
        )
    
    for epoch in range(cfg.train.epochs):
        model.train()
        total_loss = []

        for x0, class_label in tqdm(dataloader, desc =f"Epoch: {epoch+1}/{cfg.train.epochs}"):
            x0 = x0.to(device)
            class_label = class_label.to(device)
            optimizer.zero_grad()
            loss = ldm.compute_loss(x0, class_label, cfg.train.p_uncond)
            loss.backward()
            optimizer.step()
            total_loss.append(loss.item())

        print(f"Epoch {epoch+1} | LDM loss: {sum(total_loss)/len(total_loss):.4f}")

    torch.save(model.state_dict(), save_path)
    print(f"Poids ldm Unet sauvegardés : {save_path}")


if __name__ == "__main__":
    from config import LDM_CELEBA_CONDITIONAL
    import os
    cfg = LDM_CELEBA_CONDITIONAL
    # train(cfg, resume_from="./checkpoints/ckpt_epoch0050.pt")
    folder = "save_model"
    os.makedirs("save_model", exist_ok=True)
    train_ldm_cond(cfg, vqvae_path = f"{folder}/vqvae_celeba.pth", save_path = f"{folder}/ldm_cond_celeba.pth")






