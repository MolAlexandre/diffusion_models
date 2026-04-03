import torch
from ddim.noise_scheduler import DDIMScheduler
from ddpm.u_net import UNet

class DDIM:
    def __init__(self, scheduler: DDIMScheduler, model: UNet, device: str = "cpu"):
        self.scheduler = scheduler
        self.device = device
        self.model = model

    @torch.no_grad()
    def sample(self, n_samples, img_shape, num_steps=50, eta=0.0):
        x = torch.randn(n_samples, *img_shape, device=self.device)
        timesteps = self.scheduler.set_timesteps(num_steps)

        for i in range(len(timesteps)):
            t = torch.full((n_samples,), timesteps[i], device=self.device, dtype=torch.long)
            if i == len(timesteps)-1: 
                t_prev = torch.full((n_samples,), 0, device=self.device, dtype=torch.long)
            else :
                t_prev = torch.full((n_samples,), timesteps[i+1], device=self.device, dtype=torch.long)

            pred_noise = self.model(x, t)
            x = self.scheduler.ddim_step(t, t_prev, x, pred_noise, eta)

        return ((x.clamp(-1, 1) + 1) / 2).cpu()