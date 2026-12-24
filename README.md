# Diffusion Models

DDPM, DDIM, Latent Diffusion, ControlNet and DiT, implemented from scratch in PyTorch.
Every model shares one `config.yaml`, one noise scheduler and, except for DiT, one U-Net. The default setup is MNIST at 32×32, small enough to train every part on a single GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/overview-dark.svg">
  <img alt="How the modules build on each other" src="assets/schemas/overview-light.svg">
</picture>

| Model | Works on | Denoiser | Parameters | Conditioning |
|---|---|---|---|---|
| DDPM | pixels, 1×32×32 | U-Net | 7.68 M | none |
| Latent Diffusion | latents, 4×4×4 (VQ-VAE) | U-Net | 7.68 M | class or image |
| ControlNet | pixels or latents | frozen U-Net + trained copy | 5.92 M trained | Canny edges |
| DiT | latents, 4×8×8 (VAE) | transformer, 4 blocks | 4.97 M | class |

DDIM is a sampler, not a model: it reuses any of these networks and needs far fewer steps.

**How to read the diagrams.** Blue is convolution, orange is attention, teal changes the resolution, green is a linear layer, violet is conditioning, red starts at zero, grey has no spatial mixing. Hatched blocks are frozen. Shapes are channels × height × width.

## DDPM

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/ddpm-train-dark.svg">
  <img alt="DDPM training step" src="assets/schemas/ddpm-train-light.svg">
</picture>

One training step: pick a random time `t`, add the matching amount of noise in one jump, ask the network which noise was added. Sampling runs the chain backwards, 1000 network calls with the default schedule.

Code: [`ddpm/noise_scheduler.py`](ddpm/noise_scheduler.py), [`ddpm/diffusion.py`](ddpm/diffusion.py).

### The U-Net

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/unet-dark.svg">
  <img alt="U-Net architecture" src="assets/schemas/unet-light.svg">
</picture>

The way down trades resolution for channels. The way up restores resolution, and each level concatenates the matching skip. The time embedding enters every residual block. Attention sits at the bottom only, where the map is 8×8 and costs 64 tokens.

<details>
<summary>Inside a ResNetBlock and an attention block</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/resblock-dark.svg">
  <img alt="ResNetBlock" src="assets/schemas/resblock-light.svg">
</picture>

Time is added between the two convolutions, one value per channel.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/attnblock-dark.svg">
  <img alt="Attention block" src="assets/schemas/attnblock-light.svg">
</picture>

</details>

Code: [`ddpm/u_net.py`](ddpm/u_net.py).

## DDIM

Same trained network, different sampler. DDIM predicts the clean image at each step, then jumps directly to an earlier time. With `eta: 0.0` the path is deterministic, and the default is 100 steps instead of 1000.

Code: [`ddim/`](ddim).

## Latent Diffusion

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/ldm-dark.svg">
  <img alt="Latent diffusion" src="assets/schemas/ldm-light.svg">
</picture>

The autoencoder is trained first, then frozen. Diffusion runs entirely between the encoder and the decoder, on 64 values instead of 1024. A class is added to the time embedding, an image is concatenated to the input.

Code: [`stable_diffusion/latent_diffusion.py`](stable_diffusion/latent_diffusion.py), [`stable_diffusion/conditional/`](stable_diffusion/conditional).

### Autoencoders

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/vae-dark.svg">
  <img alt="VAE architecture" src="assets/schemas/vae-light.svg">
</picture>

The VAE outputs a mean and a variance per latent value. It reuses the U-Net blocks, without time and without skips.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/vqvae-dark.svg">
  <img alt="Vector quantization" src="assets/schemas/vqvae-light.svg">
</picture>

The VQ-VAE replaces each latent vector with its nearest entry in a codebook. The straight-through trick copies the gradient across that choice.

<details>
<summary>How both are trained: four losses</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/ae-train-dark.svg">
  <img alt="Autoencoder losses" src="assets/schemas/ae-train-light.svg">
</picture>

The discriminator only starts after `disc_start` steps, once reconstructions are already reasonable.

</details>

Code: [`stable_diffusion/autoencoder/`](stable_diffusion/autoencoder).

### Classifier-free guidance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/cfg-dark.svg">
  <img alt="Classifier-free guidance" src="assets/schemas/cfg-light.svg">
</picture>

The class is dropped 10 % of the time during training, so one network learns both predictions. At sampling time, the gap between them is amplified.

## ControlNet

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/controlnet-dark.svg">
  <img alt="ControlNet architecture" src="assets/schemas/controlnet-light.svg">
</picture>

The base U-Net stays frozen. A trainable copy of its encoder reads the edges and corrects the skips and the bottleneck through convolutions initialized at zero, so training starts from the exact behaviour of the base model.

Code: [`controlNet/controlnet.py`](controlNet/controlnet.py).

## DiT

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/dit-dark.svg">
  <img alt="Diffusion Transformer" src="assets/schemas/dit-light.svg">
</picture>

The latent is cut into 64 tokens and processed by a plain transformer. Time and class are summed into one vector `c`.

<details>
<summary>Inside a DiTBlock</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/ditblock-dark.svg">
  <img alt="DiTBlock with adaLN-Zero" src="assets/schemas/ditblock-light.svg">
</picture>

`c` produces six vectors per block: a scale, a shift and a gate for each branch. The gates start at zero, so every block starts as the identity.

</details>

Code: [`dit/`](dit).

## Usage

**1. Train an autoencoder**
```bash
# KL autoencoder, used by DiT
python -m stable_diffusion.train_vae

# Vector-quantized autoencoder, used by LDM and latent ControlNet
python -m stable_diffusion.train_vqvae
```

**2. Train DDPM / LDM**
```bash
# Pixel space
python -m ddpm.train_ddpm

# Latent space (requires a pretrained VQ-VAE)
python -m stable_diffusion.train_ldm
```

**3. Sample DDPM / LDM**
```bash
python -m ddpm.ddpm_inference
python -m stable_diffusion.inference
```

**4. Train ControlNet**
```bash
# On DDPM
python -m controlNet.train_cnet_ddpm

# On LDM (requires pretrained VQVAE + LDM)
python -m controlNet.train_cnet_ldm
```

**5. Sample with ControlNet**
```bash
python -m controlNet.inference_cnet_ddpm
python -m controlNet.inference_cnet_ldm
```

**6. Train DiT**
```bash
# Requires a pretrained VAE
python -m dit.train_dit
```

**7. Sample with DiT**
```bash
# Unconditional
python -m dit.inference_dit

# Class-conditional with CFG
python -m dit.inference_dit_cond
```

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
| `dit` | Transformer depth, heads, patch size, latent shape, class conditioning |
| `loss` | Loss weights: LPIPS, pixel, codebook, adversarial, KL |
| `train` | Epochs, learning rate, sampling frequency |
| `train_dit` | Separate training schedule for the DiT |
| `train_vqvae` | Separate training schedule for the autoencoder |
| `paths` | Checkpoint paths for all models |

Values that must remain consistent across sections are indicated by comments directly in the YAML  
(e.g. `dit.ch_latent` must equal `vae.latent_ch`, and `dit.H_latent` / `dit.W_latent` must match the VAE downsampling factor).

<details>
<summary><b>File tree</b></summary>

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
├── controlNet/
│   ├── controlnet.py             # ControlNet: frozen UNet copy + zero-convolution injections
│   ├── diffusion.py              # DDPMControlNet and LDMControlNet wrappers
│   ├── train_cnet_ddpm.py        # ControlNet training on pixel-space DDPM
│   ├── train_cnet_ldm.py         # ControlNet training on latent-space LDM
│   ├── inference_cnet_ddpm.py    # Conditioned sampling (DDPM + Canny hint)
│   └── inference_cnet_ldm.py     # Conditioned sampling (LDM + Canny hint)
│
└── dit/
    ├── DiT.py                    # DiT model: patch embed → adaLN blocks → unpatch
    ├── dit_block.py              # DiTBlock with adaLN-Zero conditioning
    ├── patch_embedding.py        # PatchEmbedding (Conv2d) and UnPatch (FinalLayer)
    ├── time_embedding.py         # Sinusoidal timestep embedding + MLP projection
    ├── train_dit.py              # Training script (requires pretrained VAE)
    ├── inference_dit.py          # Unconditional sampling
    └── inference_dit_cond.py     # Class-conditional sampling with CFG
```

</details>

## Dependencies

```
torch
torchvision
tqdm
pyyaml
opencv-python
numpy
```

## References

- Ho et al., *Denoising Diffusion Probabilistic Models* (2020) — https://arxiv.org/abs/2006.11239  
- Song et al., *Denoising Diffusion Implicit Models* (2020) — https://arxiv.org/abs/2010.02502  
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models* (2022) — https://arxiv.org/abs/2112.10752  
- Zhang et al., *Adding Conditional Control to Text-to-Image Diffusion Models* (2023) — https://arxiv.org/abs/2302.05543  
- Peebles & Xie, *Scalable Diffusion Models with Transformers* (2023) — https://arxiv.org/abs/2212.09748
