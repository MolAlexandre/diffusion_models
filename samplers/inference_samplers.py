import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid

from config_loader import load_config
from ddpm.u_net import UNet
from ddpm.noise_scheduler import NoiseScheduler
from ddpm.diffusion import DDPM
from ddim.noise_scheduler import DDIMScheduler
from ddim.diffusion import DDIM
from samplers.sde import ReverseSDE
from samplers.ode import ProbabilityFlowODE
from samplers.dpm_solver import DPMSolverPP


def add_labels(rows: list, labels: list, width: int = 130, zoom: int = 2) -> Image.Image:
    """Une ligne d'images par sampler, son nom et son nombre d'appels à gauche."""
    strips = [to_pil_image(make_grid(images, nrow=len(images))) for images in rows]
    w, h = strips[0].width * zoom, strips[0].height * zoom
    page = Image.new("RGB", (width + w, h * len(strips)), "white")
    draw = ImageDraw.Draw(page)
    for i, (strip, label) in enumerate(zip(strips, labels)):
        page.paste(strip.resize((w, h), Image.NEAREST), (width, i * h))
        draw.multiline_text((6, i * h + 5), label, fill="black")
    return page


def compare(cfg: dict, weights_path: str, save_path: str = "samplers.png", n_samples: int = 8):
    device = cfg["device"]
    img_ch, img_size = cfg["data"]["img_channels"], cfg["data"]["img_size"]
    T, num_steps = cfg["scheduler"]["T"], cfg["samplers"]["num_steps"]

    model = UNet(
        in_ch=img_ch,
        out_ch=img_ch,
        channels=cfg["unet"]["channels"],
        has_attn=cfg["unet"]["has_attn"],
        dim_time=cfg["unet"]["dim_time"],
        groups=cfg["unet"]["groups"],
        use_skip_connections=cfg["unet"]["skip_connection"],
        use_time_embedding=cfg["unet"]["time_embedding"],
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    print(f"Poids chargés : {weights_path}")

    betas = dict(T=T, beta_start=cfg["scheduler"]["beta_start"], beta_end=cfg["scheduler"]["beta_end"], device=device)
    scheduler = NoiseScheduler(**betas)

    langevin = dict(langevin_steps=cfg["samplers"]["langevin_steps"], snr=cfg["samplers"]["snr"])
    samplers = {
        "DDPM": (DDPM(model, scheduler, device), {}),
        "SDE inverse": (ReverseSDE(model, scheduler, device, **langevin), {"num_steps": T}),
        "DDIM": (DDIM(DDIMScheduler(**betas), model, device), {"num_steps": num_steps}),
        "Euler, Karras": (ProbabilityFlowODE(model, scheduler, device, method="euler"), {"num_steps": num_steps}),
        # deux appels par pas : moitié moins de pas, même budget
        "Heun, Karras": (ProbabilityFlowODE(model, scheduler, device, method="heun"), {"num_steps": (num_steps + 1) // 2}),
        "DPM-Solver++ 2M": (DPMSolverPP(model, scheduler, device), {"num_steps": num_steps}),
    }

    calls = 0
    def count(*_):
        nonlocal calls
        calls += 1
    model.register_forward_hook(count)

    rows, labels = [], []
    for name, (sampler, options) in samplers.items():
        torch.manual_seed(cfg["seed"])  # le premier tirage est x_T : même bruit de départ pour tous
        calls = 0
        rows.append(sampler.sample(n_samples, (img_ch, img_size, img_size), **options))
        labels.append(f"{name}\n{calls} appels")
        print(f"{name:<16} : {calls} appels au réseau")

    add_labels(rows, labels).save(save_path)
    print(f"Images sauvegardées : {save_path}")


if __name__ == "__main__":
    import os
    cfg = load_config("config.yaml")
    os.makedirs("results", exist_ok=True)
    compare(cfg, weights_path=cfg["paths"]["ddpm_ckpt"], save_path="results/samplers.png")
