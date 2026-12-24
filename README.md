# Diffusion Models

From DDPM to the architectures behind Stable Diffusion, SDXL, SD3, FLUX and video models, implemented from scratch in PyTorch.
One `config.yaml` drives everything, and each model reuses the blocks of the previous ones. The default setup is MNIST at 32×32, small enough to train every part on a single GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/overview-dark.svg">
  <img alt="How the modules build on each other" src="assets/schemas/overview-light.svg">
</picture>

| Model | Works on | Denoiser | Parameters | Conditioning |
|---|---|---|---|---|
| DDPM | pixels, 1×32×32 | U-Net | 7.68 M | none |
| Latent Diffusion | latents, 4×4×4 (VQ-VAE) | U-Net | 7.68 M | class or image |
| ControlNet | pixels or latents | frozen U-Net + trained copy | 5.92 M trained | Canny edges |
| Text to image | latents, 4×8×8 (VAE) | U-Net with cross-attention | 34.9 M + 3.2 M text encoder | text |
| SDXL | latents, 4×8×8 (VAE) | the same U-Net, deeper at the bottom | 78.4 M + 14.0 M text encoders | text, image size, crop |
| DiT | latents, 4×8×8 (VAE) | transformer, 4 blocks | 4.97 M | class |
| MM-DiT | latents, 4×8×8 (VAE) | transformer, 6 double-stream blocks | 30.9 M + 3.2 M text encoder | text |
| Latte | video latents, 16×4×16×16 (VAE) | transformer, 12 blocks | 32.5 M | digits |
| Video U-Net | video latents, 16×4×16×16 (VAE) | frozen U-Net + temporal layers | 11.6 M trained, 21.2 M frozen | none |

DDIM and the other samplers are not models: they reuse a trained network, most of them in far fewer steps. Rectified flow is another training target: it applies to the U-Net, the DiT and the MM-DiT.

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

## More samplers

The weights of DDPM can be read in other ways:

| Sampler | Idea | Calls per step |
|---|---|---|
| Reverse SDE | walks back with fresh noise (Euler–Maruyama), optional Langevin corrector | 1 |
| Probability flow ODE, Euler | adds no noise on the way: this is DDIM with `eta: 0.0` | 1 |
| Probability flow ODE, Heun | corrects the slope with a second look | 2 |
| DPM-Solver++ 2M | extrapolates the clean image from the previous step | 1 |

Steps are spaced uniformly in time, in log-SNR, or as in Karras et al. `inference_samplers.py` draws one row per sampler, from the same starting noise, with its number of network calls.

Code: [`samplers/`](samplers).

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

The discriminator only starts after `disc_start` steps, once reconstructions are already reasonable. LPIPS uses its published weights if `save_model/lpips_vgg.pth` exists ([`lpips/weights/v0.1/vgg.pth`](https://github.com/richzhang/PerceptualSimilarity/tree/master/lpips/weights/v0.1)), and equal weights otherwise.

</details>

The noise schedule assumes data of variance 1, and a latent rarely has it. The script below measures the factor to write in `latent_scale` before training LDM, DiT or the latent ControlNet. The models further down measure it themselves and store it with their weights.

```bash
python -m stable_diffusion.utils.latent_scale
```

Code: [`stable_diffusion/autoencoder/`](stable_diffusion/autoencoder), [`stable_diffusion/utils/latent_scale.py`](stable_diffusion/utils/latent_scale.py).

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

## Text to image

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/text2img-dark.svg">
  <img alt="From prompt to image" src="assets/schemas/text2img-light.svg">
</picture>

The label becomes a caption, for example "a handwritten three". A CLIP-style text encoder turns it into one vector per token, and the U-Net reads them through cross-attention. By default the text encoder is small and learns together with the U-Net. `text_encoder.clip_dir` loads published CLIP weights instead.

The same pipeline does image-to-image and inpainting, with a negative prompt if needed (`sample_text2img`). At the sizes given in the comments of `config.yaml`, the network is the Stable Diffusion 1.5 U-Net, with its 859.5 M parameters.

<details>
<summary>Inside a spatial transformer</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/spatial-transformer-dark.svg">
  <img alt="Spatial transformer block" src="assets/schemas/spatial-transformer-light.svg">
</picture>

Self-attention lets the positions of the image talk to each other, cross-attention lets each position pick its words. The output projection starts at zero.

</details>

Code: [`stable_diffusion/text/`](stable_diffusion/text), [`stable_diffusion/text2img/`](stable_diffusion/text2img).

### SDXL

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/sdxl-dark.svg">
  <img alt="SDXL conditioning" src="assets/schemas/sdxl-light.svg">
</picture>

The same U-Net class with other settings: no attention on the largest map, deeper transformers at the bottom. Two text encoders are read side by side, and the network is told the original size of each image and how it was cropped. MNIST has neither small nor cropped images, so the training script makes some. At the published sizes: 2.57 billion parameters.

Code: [`stable_diffusion/sdxl/`](stable_diffusion/sdxl).

### LoRA

Each attention projection `W` of the trained U-Net is frozen and becomes `W + B·A`, with `B` at zero. That leaves 144 K parameters to train, 0.4 % of the model. The default run teaches a thick-stroke style from 64 images, attached to a word the base model never saw. To sample with it, set `sample_text2img.use_lora: true` and end the prompts with "in sks style".

Code: [`stable_diffusion/lora.py`](stable_diffusion/lora.py).

## Rectified flow

Noise and image are joined by a straight line, `x_t = (1 − t) x_0 + t ε`, and the network predicts the velocity `v = ε − x_0`. Sampling follows it with plain Euler steps, 28 by default. Training times are drawn from a logit-normal law, and `shift` pushes them towards noise for large images. The DiT and the U-Net above are used unchanged, on latents or on pixels.

Code: [`rectified_flow/`](rectified_flow).

## MM-DiT

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/mmdit-dark.svg">
  <img alt="MM-DiT block" src="assets/schemas/mmdit-light.svg">
</picture>

Text and image each keep their own weights and share one attention, so each reads the other. It is trained as a rectified flow. The defaults follow SD3. With `num_double: 4`, `num_single: 8` and `pos_embed: "rope"`, it follows FLUX: after the double-stream blocks, both sequences are joined and go through single-stream blocks.

<details>
<summary>Inside a single-stream block</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/single-block-dark.svg">
  <img alt="Single-stream block" src="assets/schemas/single-block-light.svg">
</picture>

Attention and MLP run in parallel from the same input. Positions are rotations of the queries and keys (RoPE).

</details>

Code: [`mmdit/`](mmdit).

## Video

Moving MNIST is computed on the fly from MNIST: two digits bouncing in a 64×64 square, 16 frames per clip. The VAE remains an image VAE, applied to each frame. Two ways to add time:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/latte-dark.svg">
  <img alt="Latte" src="assets/schemas/latte-light.svg">
</picture>

**Latte** alternates spatial and temporal DiT blocks. Each clip is trained with 8 unrelated images, which skip the temporal blocks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/schemas/temporal-layers-dark.svg">
  <img alt="Temporal layers on an image U-Net" src="assets/schemas/temporal-layers-light.svg">
</picture>

**Temporal layers**, as in Stable Video Diffusion: a U-Net is first trained on single frames, then frozen, and a temporal layer is added behind each spatial one. They start as the identity, and one learned number per layer, `α`, sets how much time comes in.

Code: [`video/`](video).

## Usage

```bash
pip install -r requirements.txt
```

What has to be trained before what:

```
stable_diffusion.train_vqvae ──► stable_diffusion.train_ldm ──► controlNet.train_cnet_ldm
                             └─► stable_diffusion.conditional.train_ldm_cond
stable_diffusion.train_vae ────► dit.train_dit
                             ├─► stable_diffusion.text2img.train_text2img ──► stable_diffusion.train_lora
                             ├─► stable_diffusion.sdxl.train_sdxl
                             ├─► rectified_flow.train_rf
                             └─► mmdit.train_mmdit
ddpm.train_ddpm ───────────────► controlNet.train_cnet_ddpm
video.train_vae_video ─────────► video.train_latte
                             └─► video.train_video_unet
```

**DDPM and its samplers** (pixels: set `unet.in_ch` and `unet.out_ch` to 1)
```bash
python -m ddpm.train_ddpm
python -m ddpm.ddpm_inference
python -m ddim.ddim_inference
python -m samplers.inference_samplers
```

**Autoencoders**
```bash
# KL autoencoder, used by DiT, text to image, rectified flow and MM-DiT
python -m stable_diffusion.train_vae

# Vector-quantized autoencoder, used by LDM and latent ControlNet
python -m stable_diffusion.train_vqvae
```

**Latent diffusion**
```bash
python -m stable_diffusion.train_ldm
python -m stable_diffusion.inference

# Class-conditional (set unet.num_classes to 10)
python -m stable_diffusion.conditional.train_ldm_cond
python -m stable_diffusion.conditional.inference_cond
```

**ControlNet**
```bash
# On DDPM
python -m controlNet.train_cnet_ddpm
python -m controlNet.inference_cnet_ddpm

# On LDM
python -m controlNet.train_cnet_ldm
python -m controlNet.inference_cnet_ldm
```

**DiT**
```bash
python -m dit.train_dit

# Unconditional, then class-conditional with CFG
python -m dit.inference_dit
python -m dit.inference_dit_cond
```

**Text to image, SDXL, LoRA**
```bash
python -m stable_diffusion.text2img.train_text2img
python -m stable_diffusion.text2img.inference_text2img

python -m stable_diffusion.sdxl.train_sdxl
python -m stable_diffusion.sdxl.inference_sdxl

# On top of text2img, then sample with sample_text2img.use_lora: true
python -m stable_diffusion.train_lora
```

**Rectified flow and MM-DiT**
```bash
python -m rectified_flow.train_rf
python -m rectified_flow.inference_rf

python -m mmdit.train_mmdit
python -m mmdit.inference_mmdit
```

**Video**
```bash
python -m video.train_vae_video

python -m video.train_latte
python -m video.inference_latte

# Images first, then the temporal layers
python -m video.train_video_unet
python -m video.inference_video_unet
```

Weights go to `save_model/`, images and videos to `results/`.

**Quick check.** `test_cpu: true` in `config.yaml` runs any of these scripts on the CPU with two small batches, to see that everything works before a real training. Its weights go to `save_model/test_cpu/`.

## Configuration

All hyperparameters are centralized in `config.yaml`. Key sections:

| Section | Controls |
|---|---|
| `device`, `test_cpu` | GPU by default, or a short run on the CPU |
| `data` | Dataset, image size, channels, batch size |
| `scheduler` | Number of timesteps T, beta schedule bounds |
| `ddim` | Number of DDIM steps, eta |
| `unet` | Architecture: channels, attention, time embedding, conditioning |
| `vae`, `vqvae` | Autoencoder architectures and codebook parameters |
| `controlnet` | Hint input channels, spatial downsampling factor |
| `dit` | Transformer depth, heads, patch size, latent shape, class conditioning |
| `loss` | Loss weights: LPIPS, pixel, codebook, adversarial, KL |
| `train` | Epochs, learning rate, sampling frequency |
| `train_dit` | Separate training schedule for the DiT |
| `train_vae`, `train_vqvae` | Separate training schedules for the autoencoders |
| `latent_scale`, `ema` | Latent scaling and moving average of the weights, for LDM and DiT |
| `samplers` | Number of steps, Langevin corrector |
| `text_encoder`, `text_encoder_2` | Text encoder sizes, or a folder of published CLIP weights |
| `unet_text`, `unet_sdxl` | U-Net with cross-attention: channels, transformer depth per level |
| `train_text2img`, `train_sdxl`, `train_lora` | Training of the text-to-image models |
| `sample_text2img` | Prompts, negative prompt, guidance, image-to-image and inpainting |
| `rectified_flow` | Network, latent or pixel space, timestep shift, training and sampling |
| `mmdit`, `train_mmdit` | Double and single blocks, position embedding, training |
| `video` | Moving MNIST: frame size, number of frames and digits |
| `latte`, `train_latte` | Spatial and temporal blocks, joint training with images |
| `video_unet`, `train_video_unet` | Image U-Net and its temporal layers |
| `paths` | Checkpoint paths for all models |

Values that must remain consistent across sections are indicated by comments directly in the YAML  
(e.g. `dit.ch_latent` must equal `vae.latent_ch`, and `dit.H_latent` / `dit.W_latent` must match the VAE downsampling factor).

The large models train in mixed precision, bfloat16 or float16 depending on the GPU. `accum_steps` accumulates gradients over several batches, and `use_checkpoint` trades compute for memory.

<details>
<summary><b>File tree</b></summary>

```
diffusion_models/
├── config.yaml                   # Single configuration file for all modules
├── config_loader.py              # YAML loader with cuda fallback and test_cpu mode
├── dataset.py                    # Dataloader factory (MNIST, CIFAR-10, CelebA, Moving MNIST, custom)
│
├── ddpm/
│   ├── u_net.py                  # U-Net backbone and its blocks, reused across the repo
│   ├── noise_scheduler.py        # Linear beta schedule, q_sample, p_mean, p_variance
│   ├── diffusion.py              # DDPM forward/reverse process
│   ├── train_ddpm.py             # Training script
│   └── ddpm_inference.py         # Sampling script
│
├── ddim/
│   ├── noise_scheduler.py        # Timestep subset and DDIM step
│   ├── diffusion.py              # DDIM deterministic sampler (eta parameter)
│   └── ddim_inference.py         # Sampling script
│
├── samplers/
│   ├── base.py                   # Noise levels and step spacing (uniform, log-SNR, Karras)
│   ├── sde.py                    # Reverse SDE (Euler-Maruyama, Langevin corrector)
│   ├── ode.py                    # Probability flow ODE (Euler, Heun)
│   ├── dpm_solver.py             # DPM-Solver++ 2M
│   └── inference_samplers.py     # All samplers side by side, on the DDPM weights
│
├── stable_diffusion/
│   ├── autoencoder/
│   │   ├── vae.py                # Variational Autoencoder (KL loss)
│   │   ├── vqvae.py              # VQ-VAE (codebook + commitment loss)
│   │   ├── discriminator.py      # PatchGAN discriminator for adversarial training
│   │   └── lpips.py              # Perceptual loss (LPIPS)
│   ├── conditional/              # Class-conditional and image-conditional modules
│   ├── text/
│   │   ├── captions.py           # Label → caption
│   │   ├── tokenizer.py          # Word tokenizer, and CLIP's BPE tokenizer
│   │   └── clip_text.py          # CLIP-style text encoder, loading of published weights
│   ├── text2img/
│   │   ├── spatial_transformer.py # Self-attention, cross-attention, GEGLU
│   │   ├── u_net_text.py         # The Stable Diffusion U-Net
│   │   ├── text_to_image.py      # Full pipeline: text2img, img2img, inpainting
│   │   └── train_text2img.py, inference_text2img.py
│   ├── sdxl/
│   │   ├── micro_conditioning.py # Image size and crop, as six numbers
│   │   ├── sdxl.py               # Two text encoders, pooled vector
│   │   └── train_sdxl.py, inference_sdxl.py
│   ├── lora.py                   # LoRA layers: add, save, load, merge
│   ├── train_lora.py             # Style training on top of text2img
│   ├── utils/
│   │   ├── attention.py          # Multi-head attention, self or cross
│   │   ├── ema.py                # Moving average of the weights
│   │   ├── latent_scale.py       # Brings the latent to unit variance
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
├── dit/
│   ├── DiT.py                    # DiT model: patch embed → adaLN blocks → unpatch
│   ├── dit_block.py              # DiTBlock with adaLN-Zero conditioning
│   ├── patch_embedding.py        # PatchEmbedding (Conv2d) and UnPatch (FinalLayer)
│   ├── time_embedding.py         # Sinusoidal timestep embedding + MLP projection
│   ├── train_dit.py              # Training script (requires pretrained VAE)
│   ├── inference_dit.py          # Unconditional sampling
│   └── inference_dit_cond.py     # Class-conditional sampling with CFG
│
├── rectified_flow/
│   ├── flow.py                   # Straight path, logit-normal times, Euler sampling, CFG
│   ├── build.py                  # DiT or U-Net, in latent or pixel space
│   └── train_rf.py, inference_rf.py
│
├── mmdit/
│   ├── mmdit_block.py            # Double-stream block: two sets of weights, one attention
│   ├── single_block.py           # Single-stream block
│   ├── rope.py                   # Rotary position embedding on several axes
│   ├── mmdit.py                  # Full model, SD3 or FLUX layout
│   └── train_mmdit.py, inference_mmdit.py
│
└── video/
    ├── moving_mnist.py           # Moving MNIST, computed from MNIST
    ├── latte.py                  # Alternating spatial and temporal DiT blocks
    ├── temporal_layers.py        # Temporal layers on top of the image U-Net
    ├── video_diffusion.py        # Latent diffusion on videos, GIF export
    ├── train_vae_video.py        # VAE on Moving MNIST frames
    └── train_latte.py, inference_latte.py, train_video_unet.py, inference_video_unet.py
```

</details>

## Dependencies

```
torch
torchvision
tqdm
pyyaml
kornia
numpy
```

## References

- Ho et al., *Denoising Diffusion Probabilistic Models* (2020) — https://arxiv.org/abs/2006.11239  
- Song et al., *Denoising Diffusion Implicit Models* (2020) — https://arxiv.org/abs/2010.02502  
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models* (2022) — https://arxiv.org/abs/2112.10752  
- Zhang et al., *Adding Conditional Control to Text-to-Image Diffusion Models* (2023) — https://arxiv.org/abs/2302.05543  
- Peebles & Xie, *Scalable Diffusion Models with Transformers* (2023) — https://arxiv.org/abs/2212.09748  
- Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations* (2021) — https://arxiv.org/abs/2011.13456  
- Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (2022) — https://arxiv.org/abs/2206.00364  
- Lu et al., *DPM-Solver++* (2022) — https://arxiv.org/abs/2211.01095  
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (2021) — https://arxiv.org/abs/2103.00020  
- Ho & Salimans, *Classifier-Free Diffusion Guidance* (2022) — https://arxiv.org/abs/2207.12598  
- Podell et al., *SDXL* (2023) — https://arxiv.org/abs/2307.01952  
- Hu et al., *LoRA* (2021) — https://arxiv.org/abs/2106.09685  
- Liu et al., *Flow Straight and Fast* (2022) — https://arxiv.org/abs/2209.03003  
- Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (2024) — https://arxiv.org/abs/2403.03206  
- Black Forest Labs, *FLUX* (2024) — https://github.com/black-forest-labs/flux  
- Su et al., *RoFormer* (2021) — https://arxiv.org/abs/2104.09864  
- Ma et al., *Latte* (2024) — https://arxiv.org/abs/2401.03048  
- Blattmann et al., *Stable Video Diffusion* (2023) — https://arxiv.org/abs/2311.15127  
- Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (2018) — https://arxiv.org/abs/1801.03924
