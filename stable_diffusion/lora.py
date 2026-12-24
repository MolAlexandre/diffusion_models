import torch
import torch.nn as nn
import torch.nn.functional as F

ATTENTION_LAYERS = ("to_q", "to_k", "to_v", "to_out")   # les quatre projections de chaque Attention


class LoRALinear(nn.Module):
    """W + scale · B A : W est gelé, B n'a que r colonnes et A que r lignes."""
    def __init__(self, base: nn.Linear, rank: int = 4, scale: float = 1.0):
        super().__init__()
        self.base = base
        self.scale = scale
        kw = dict(device=base.weight.device, dtype=base.weight.dtype)
        self.A = nn.Parameter(torch.randn(rank, base.in_features, **kw) / rank)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, **kw))   # B à zéro : au premier pas, rien ne change

    def forward(self, x: torch.Tensor):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """Ajoute B A dans W : la génération ne coûte rien de plus."""
        self.base.weight += self.scale * self.B @ self.A
        return self.base


def lora_layers(model: nn.Module) -> dict[str, LoRALinear]:
    return {name: m for name, m in model.named_modules() if isinstance(m, LoRALinear)}


def add_lora(model: nn.Module, rank: int = 4, scale: float = 1.0, targets: tuple = ATTENTION_LAYERS):
    """Gèle tout le modèle, puis enveloppe ses projections d'attention. Seuls A et B apprennent."""
    model.requires_grad_(False)
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if name in targets and isinstance(layer, nn.Linear):
                setattr(parent, name, LoRALinear(layer, rank, scale))
    if not lora_layers(model):
        raise ValueError(f"Aucune couche {targets} dans ce modèle")


def merge_lora(model: nn.Module):
    """Le modèle retrouve ses nn.Linear d'origine, avec la correction dedans."""
    for name, layer in lora_layers(model).items():
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, layer.merge())


def save_lora(model: nn.Module, path: str):
    """Seulement A et B : quelques Mo, à côté d'un modèle qui n'a pas bougé."""
    state = {name: {"A": m.A.detach().cpu(), "B": m.B.detach().cpu()} for name, m in lora_layers(model).items()}
    torch.save(state, path)


def load_lora(model: nn.Module, path: str, scale: float = 1.0):
    """À appeler sur le modèle de base. scale dose le style : 0 rend le modèle de départ."""
    state = torch.load(path, map_location="cpu")
    rank = next(iter(state.values()))["A"].shape[0]
    add_lora(model, rank, scale)
    layers = lora_layers(model)
    if layers.keys() != state.keys():
        raise ValueError(f"{path} ne correspond pas aux couches de ce modèle")
    with torch.no_grad():
        for name, layer in layers.items():
            layer.A.copy_(state[name]["A"])
            layer.B.copy_(state[name]["B"])
