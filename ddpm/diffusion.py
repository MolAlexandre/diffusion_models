import torch
import torch.nn as nn
import torch.nn.functional as F
from ddpm.u_net import UNet
from ddpm.noise_scheduler import NoiseScheduler

class DDPM(nn.Module):
    def __init__(self, model:UNet, scheduler: NoiseScheduler, device:str = "cpu"):
        super().__init__()
        self.model= model
        self.scheduler = scheduler
        self.device = device
    
    def compute_loss(self, x0:torch.Tensor):
        """On tire t et ε aléatoirement, on bruite x0 → x_t, puis UNet predit le bruit ε."""
        B = x0.shape[0]
        t = torch.randint(0,len(self.scheduler.betas),(B,),device=self.device)
        noise = torch.randn_like(x0)
        x_t = self.scheduler.q_sample(x0, t, noise)
        pred_noise= self.model(x_t, t)
        return F.mse_loss(pred_noise,noise)
    
    @torch.no_grad()
    def sample(self, n_samples: int, img_shape: tuple, capture_every: int = 10):
        self.model.eval()
        x = torch.randn(n_samples, *img_shape, device=self.device)
        T = len(self.scheduler.betas)
        frames = []

        for t_val in reversed(range(T)):
            t = torch.full((n_samples,), t_val, device=self.device, dtype=torch.long)
            pred_noise = self.model(x, t)
            mean = self.scheduler.p_mean(x, t, pred_noise)
            if t_val > 0:
                # Ajoute le bruit stochastique σ_t * z (sauf au dernier pas)
                std = self.scheduler.p_variance(t, x.shape)
                z = torch.randn_like(x)
                x = mean + std * z
            else:
                # Dernier pas : on retourne directement la moyenne (pas de bruit)
                x = mean

            # Clip dans [-1, 1] puis renormalise en [0, 1] pour visualisation
            if t_val % capture_every == 0 or t_val == 0:
                frames.append(((x.clamp(-1, 1) + 1) / 2).cpu())

        return ((x.clamp(-1, 1) + 1) / 2).cpu(), frames # (n_samples, C, H, W), frames



        
