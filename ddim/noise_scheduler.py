import torch 

class DDIMScheduler:
    def __init__(self, T: int =1000, beta_start: float = 1e-4,beta_end: float = 0.02, device ="cpu"):
        self.T = T
        self.device = device

        self.betas = torch.linspace(beta_start, beta_end, T).to(device)
        self.alphas = 1 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)

    def set_timesteps(self, num_steps: int):
        step_size = self.T // num_steps
        return list(reversed(range(0, self.T, step_size)))
    
    def _extract(self, tensor : torch.Tensor, t: torch.Tensor, shape: tuple):
        out = tensor.gather(dim=0, index=t)
        return out.reshape(shape[0], *((1,) * (len(shape) - 1))) # (B, 1, 1, 1)
    
    def ddim_step(self, t: torch.Tensor, t_prev:torch.Tensor, x_t : torch.Tensor, pred_noise: torch.Tensor, eta: float =0.0, clip: bool = True):
        alpha_bar_t = self._extract(self.alpha_cumprod, t, x_t.shape)
        alpha_bar_t_prev = self._extract(self.alpha_cumprod, t_prev, x_t.shape)

        # prédire x0
        x0_pred = (x_t - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()
        if clip:    # vrai pour des pixels dans [-1, 1], pas pour un latent
            x0_pred = x0_pred.clamp(-1, 1)
            pred_noise = (x_t - alpha_bar_t.sqrt() * x0_pred) / (1 - alpha_bar_t).sqrt()    # le bruit qui va avec ce x0

        # calculer σ_t
        sigma = eta * ((1 - alpha_bar_t_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_t_prev)).sqrt()

        # direction vers x_t
        dir_xt = (1 - alpha_bar_t_prev - sigma ** 2).clamp(min=0).sqrt() * pred_noise

        z = torch.randn_like(x_t) if eta > 0 else torch.zeros_like(x_t)
        return alpha_bar_t_prev.sqrt() * x0_pred + dir_xt + sigma * z