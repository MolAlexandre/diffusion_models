import torch

class NoiseScheduler:
    def __init__(self, T: int =1000, beta_start: float = 1e-4,beta_end: float = 0.02, device ="cpu"):
        
        # Schedule lineaire
        self.betas = torch.linspace(beta_start, beta_end, T).to(device)
        self.alphas = 1 - self.betas

        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)

        self.sqrt_alpha_cumprod = self.alpha_cumprod.sqrt()
        self.sqrt_one_minus_alpha_cumprod = (1-self.alpha_cumprod).sqrt()

        # ᾱ_{t-1} (avec ᾱ_0 = 1 image initial non bruité)
        self.alpha_cumprod_prev = torch.cat([
            torch.tensor([1.0], device=device),
            self.alpha_cumprod[:-1]
        ])

        self.sqrt_ratio_alpha = (1/self.alphas).sqrt()
        self.posterior_mean_coef_noise = (self.betas / (self.alphas.sqrt() * self.sqrt_one_minus_alpha_cumprod))

        self.posterior_variance = self.betas * (1 - self.alpha_cumprod_prev) / (1 - self.alpha_cumprod)
    
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None):
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = self._extract(self.sqrt_alpha_cumprod, t, x0.shape)
        sqrt_1malpha = self._extract(self.sqrt_one_minus_alpha_cumprod, t, x0.shape)
        return sqrt_alpha * x0 + sqrt_1malpha * noise
    

    def p_mean(self, x_t: torch.Tensor, t:torch.Tensor, pred_noise:torch.Tensor):
        sqrt_ratio_a = self._extract(self.sqrt_ratio_alpha, t, x_t.shape)
        posterior_mean_coef_noise = self._extract(self.posterior_mean_coef_noise, t, x_t.shape)
        return sqrt_ratio_a * (x_t - posterior_mean_coef_noise * pred_noise)

    def p_variance(self, t:torch.Tensor, shape: tuple):
        posterior_variance = self._extract(self.posterior_variance, t, shape)
        return posterior_variance.sqrt()
    
    def _extract(self, tensor: torch.Tensor, t: torch.Tensor, shape: tuple):
        out = tensor.gather(dim= 0, index = t) # (B,) associé l'indice à sa valeur (similaire à tensor[t])
        return out.reshape(shape[0], *((1,) * (len(shape) - 1)))  # (B, 1, 1, 1)) pour le broadcasting avex x
