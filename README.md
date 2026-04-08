# Diffusion Models

Implementation from scratch of DDPM, DDIM, Latent Diffusion (LDM), and ControlNet in PyTorch.  
All models share a single configuration file (`config.yaml`) and a common U-Net backbone.

---

## Architecture

```
diffusion_models/
├── config.yaml                   # Single configuration file for all modules
├── config_loader.py              # YAML loader with cuda fallback
├── dataset.py                    # Dataloader factory (MNIST, CIFAR-10, CelebA, custom)
│
├── ddpm/
│   ├── u_net.py                  # U-Net backbone (shared across all models)
│   ├── noise_scheduler.py        # Linear beta schedule, q_sample, p_mean, p_variance
│   ├── diffusion.py              # DDPM forward/reverse process
│   ├── train_ddpm.py             # Training script
│   └── ddpm_inference.py         # Sampling script
│
├── ddim/
│   ├── diffusion.py              # DDIM deterministic sampler (eta parameter)
│   └── ddim_inference.py         # Sampling script
│
├── stable_diffusion/
│   ├── autoencoder/
│   │   ├── vae.py                # Variational Autoencoder (KL loss)
│   │   ├── vqvae.py              # VQ-VAE (codebook + commitment loss)
│   │   ├── discriminator.py      # PatchGAN discriminator for adversarial training
│   │   └── lpips.py              # Perceptual loss (LPIPS)
│   ├── conditional/              # Class-conditional and image-conditional modules
│   ├── utils/
│   │   └── filters.py            # Canny edge filter and image utilities
│   ├── latent_diffusion.py       # LDM forward/reverse process
│   ├── train_vae.py              # VAE training with LPIPS + adversarial loss
│   ├── train_vqvae.py            # VQVAE training with codebook + adversarial loss
│   ├── train_ldm.py              # LDM training (requires a pretrained autoencoder)
│   ├── inference.py              # LDM sampling
│   └── inference_vqvae.py        # VQVAE reconstruction inference
│
└── controlNet/
    ├── controlNet.py             # ControlNet: frozen UNet copy + zero-convolution injections
    ├── diffusion.py              # DDPMControlNet and LDMControlNet wrappers
    ├── train_cnet_ddpm.py        # ControlNet training on pixel-space DDPM
    ├── train_cnet_ldm.py         # ControlNet training on latent-space LDM
    ├── inference_cnet_ddpm.py    # Conditioned sampling (DDPM + Canny hint)
    └── inference_cnet_ldm.py     # Conditioned sampling (LDM + Canny hint)
```

---

## Models

### DDPM
Denoising Diffusion Probabilistic Model trained directly in pixel space.  
The U-Net predicts the noise added at each timestep `t` via a linear beta schedule.  
Supports unconditional generation.

### DDIM
Deterministic sampler built on top of the same U-Net and noise scheduler as DDPM.  
Reduces the number of denoising steps from `T` (typically 1000) down to `num_steps` (e.g. 100)  
by skipping timesteps. Setting `eta: 0.0` gives fully deterministic trajectories.

### Latent Diffusion Model (LDM)
The diffusion process runs in the compressed latent space of a pretrained autoencoder.  
Two autoencoders are available: VAE (continuous latents, KL regularization) and VQVAE (discrete codebook).  
Both are trained with a combination of pixel reconstruction loss, LPIPS perceptual loss, and a PatchGAN adversarial loss.  
The U-Net then learns to denoise in latent space, which significantly reduces compute compared to pixel-space diffusion.
Supports unconditional generation, class conditioning (`num_classes`), and semantic synthesis (`img_cond`)

### ControlNet
Spatial conditioning extension compatible with both DDPM and LDM.  
A trainable copy of the frozen U-Net encoder processes the hint image (Canny edges)  
and injects residuals into the frozen decoder via zero-initialized convolutions.  
Only the ControlNet branch is trained; the base U-Net weights remain fixed.

---

## Configuration

All hyperparameters are centralized in `config.yaml`. Key sections:

| Section | Controls |
|---|---|
| `data` | Dataset, image size, channels, batch size |
| `scheduler` | Number of timesteps T, beta schedule bounds |
| `ddim` | Number of DDIM steps, eta |
| `unet` | Architecture: channels, attention, time embedding, conditioning |
| `vqvae` | Autoencoder architecture and codebook parameters |
| `controlnet` | Hint input channels, spatial downsampling factor |
| `loss` | Loss weights: LPIPS, pixel, codebook, adversarial, KL |
| `train` | Epochs, learning rate, sampling frequency |
| `train_vqvae` | Separate training schedule for the autoencoder |
| `paths` | Checkpoint paths for all models |

Values that must remain consistent across sections are indicated by comments directly in the YAML  
(e.g. `vqvae.embedding_dim` must equal `unet.in_ch` when `mode: ldm`).

---

## Usage

**1. Train the autoencoder (LDM only)**
```bash
python stable_diffusion/train_vqvae.py
```

**2. Train the diffusion model**
```bash
# Pixel space
python ddpm/train_ddpm.py

# Latent space (requires pretrained VAE/VQVAE)
python stable_diffusion/train_ldm.py
```

**3. Sample**
```bash
python ddpm/ddpm_inference.py
python stable_diffusion/inference.py
```

**4. Train ControlNet**
```bash
# On DDPM
python controlNet/train_cnet_ddpm.py

# On LDM (requires pretrained VQVAE + LDM)
python controlNet/train_cnet_ldm.py
```

**5. Conditioned sampling with ControlNet**
```bash
python controlNet/inference_cnet_ddpm.py
python controlNet/inference_cnet_ldm.py
```

---

## Dependencies

```
torch
torchvision
tqdm
pyyaml
opencv-python
```

---

## References

- Ho et al., *Denoising Diffusion Probabilistic Models* (2020) — https://arxiv.org/abs/2006.11239  
- Song et al., *Denoising Diffusion Implicit Models* (2020) — https://arxiv.org/abs/2010.02502  
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models* (2022) — https://arxiv.org/abs/2112.10752  
- Zhang et al., *Adding Conditional Control to Text-to-Image Diffusion Models* (2023) — https://arxiv.org/abs/2302.05543
