import torch
import torch.nn as nn


class EMA:
    """Moyenne glissante des poids : θ_ema ← m θ_ema + (1 - m) θ. On entraîne θ, on génère avec θ_ema."""
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.num_updates = 0
        self.shadow = {name: w.detach().clone() for name, w in model.state_dict().items()}

    @torch.no_grad()
    def update(self):
        """À appeler après chaque optimizer.step()."""
        self.num_updates += 1
        # m petit au début, sinon l'EMA reste longtemps collée aux poids de départ
        m = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))

        for name, p in self.model.named_parameters():
            self.shadow[name].lerp_(p, 1 - m)
        for name, b in self.model.named_buffers():  # un buffer n'est pas appris : on le recopie
            if name in self.shadow:
                self.shadow[name].copy_(b)

    def state_dict(self) -> dict:
        """Même format que model.state_dict() : les scripts d'inférence le lisent sans rien changer."""
        return self.shadow

    def copy_to(self, model: nn.Module):
        model.load_state_dict(self.shadow)
