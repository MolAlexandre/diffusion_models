import os
from config_loader import load_config
from stable_diffusion.train_vae import train_vae
from video.moving_mnist import frames_config

# Le VAE des vidéos reste un VAE d'images. On le réentraîne seulement sur des images de Moving MNIST :
# celui de MNIST n'a vu que des chiffres centrés, un seul à la fois, en 32×32.

if __name__ == "__main__":
    cfg = frames_config(load_config("config.yaml"))
    os.makedirs(cfg["paths"]["save_dir"], exist_ok=True)
    train_vae(cfg, save_path=cfg["paths"]["vae_video_ckpt"])
