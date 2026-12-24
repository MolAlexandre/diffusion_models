import json
import mmap
import os

import torch
import torch.nn as nn

from stable_diffusion.text.tokenizer import Tokenizer
from stable_diffusion.utils.attention import Attention

# Les tailles publiées : CLIPTextEncoder(**CLIP_SIZES["vit_l_14"])
CLIP_SIZES = {
    "vit_l_14": dict(vocab_size=49408, max_len=77, dim=768, num_layers=12, num_heads=12, end_id=49407, quick_gelu=True),  # SD 1.x
    "big_g_14": dict(vocab_size=49408, max_len=77, dim=1280, num_layers=32, num_heads=20, end_id=49407, proj_dim=1280),   # le second de SDXL
}


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)  # approximation de GELU, celle des poids ViT-L/14 d'OpenAI


class CLIPBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, quick_gelu: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, bias=True, causal=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            QuickGELU() if quick_gelu else nn.GELU(),
            nn.Linear(4 * dim, dim)
        )

    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.norm1(x))  # pré-normalisation : le chemin direct n'est jamais normalisé
        x = x + self.mlp(self.norm2(x))
        return x


class CLIPTextEncoder(nn.Module):
    """Le transformer de texte de CLIP. ids (B, L) → la séquence (B, L, D) et un vecteur pour toute la phrase (B, D)."""
    def __init__(self, vocab_size: int, max_len: int = 16, dim: int = 256, num_layers: int = 4, num_heads: int = 4,
                 end_id: int = 2, quick_gelu: bool = False, proj_dim: int | None = None, penultimate: bool = False):
        super().__init__()
        self.dim = dim                                              # largeur d'un token de la séquence
        self.dim_pooled = dim if proj_dim is None else proj_dim     # largeur du vecteur global
        self.end_id = end_id
        self.penultimate = penultimate  # SDXL lit la séquence une couche avant la fin

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.zeros(max_len, dim))  # positions apprises, pas des sinusoïdes
        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb, std=0.01)

        self.blocks = nn.ModuleList([CLIPBlock(dim, num_heads, quick_gelu) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, proj_dim, bias=False) if proj_dim is not None else nn.Identity()

    def forward(self, ids: torch.Tensor):
        x = self.token_emb(ids) + self.pos_emb[:ids.shape[1]]  # (B, L, D)
        for block in self.blocks:
            before_last = x
            x = block(x)
        x = self.final_norm(x)

        # Avec le masque causal, le token de fin est le premier à avoir lu toute la phrase
        end = (ids == self.end_id).int().argmax(dim=1)  # (B,) : le premier, car CLIP remplit aussi avec ce token
        pooled = self.proj(x[torch.arange(len(ids), device=ids.device), end])  # (B, D)

        return (before_last if self.penultimate else x), pooled

    def load_clip_weights(self, path: str):
        """Poids publiés au format Hugging Face (.safetensors, .bin ou .pt), lus sur le disque."""
        state = read_safetensors(path) if path.endswith(".safetensors") else torch.load(path, map_location="cpu", weights_only=True)
        names = {
            "text_model.embeddings.token_embedding.": "token_emb.",
            "text_model.embeddings.position_embedding.weight": "pos_emb",
            "text_model.final_layer_norm.": "final_norm.",
            "text_projection.": "proj.",
            "text_model.encoder.layers.": "blocks.",
            ".self_attn.q_proj.": ".attn.to_q.",
            ".self_attn.k_proj.": ".attn.to_k.",
            ".self_attn.v_proj.": ".attn.to_v.",
            ".self_attn.out_proj.": ".attn.to_out.",
            ".layer_norm1.": ".norm1.",
            ".layer_norm2.": ".norm2.",
            ".mlp.fc1.": ".mlp.0.",
            ".mlp.fc2.": ".mlp.2.",
        }
        mine = self.state_dict()
        weights = {}
        for name, w in state.items():
            for theirs, ours in names.items():
                name = name.replace(theirs, ours)
            if name in mine:  # laisse de côté l'encodeur d'image, présent dans le même fichier
                weights[name] = w.float()
        self.load_state_dict(weights)  # strict : un poids manquant est une erreur


def read_safetensors(path: str) -> dict[str, torch.Tensor]:
    """Le format : 8 octets pour la taille de l'en-tête, l'en-tête en JSON, puis les nombres bout à bout."""
    dtypes = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I64": torch.int64}
    with open(path, "rb") as f:
        header_size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_size))
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)  # rien n'est lu avant qu'on ait besoin du tenseur
    header.pop("__metadata__", None)

    state = {}
    for name, info in header.items():
        dtype, (start, end) = dtypes[info["dtype"]], info["data_offsets"]
        w = torch.frombuffer(data, dtype=dtype, count=(end - start) // dtype.itemsize, offset=8 + header_size + start)
        state[name] = w.reshape(info["shape"])
    return state


def build_text_encoder(cfg: dict, tokenizer: Tokenizer) -> CLIPTextEncoder:
    """
    cfg = config["text_encoder"]. Deux cas :
      - clip_dir donné : les tailles et les poids publiés de clip_name, à geler (freeze: true) ou à affiner ;
      - clip_dir: null : un petit text encoder, qui apprend en même temps que le modèle d'images.
    """
    if cfg["clip_dir"] is not None:
        text_encoder = CLIPTextEncoder(**CLIP_SIZES[cfg["clip_name"]])
        files = [os.path.join(cfg["clip_dir"], name) for name in ("model.safetensors", "pytorch_model.bin")]
        path = next((f for f in files if os.path.exists(f)), files[0])
        text_encoder.load_clip_weights(path)
        print(f"Poids CLIP chargés : {path}")
    else:
        if cfg["freeze"]:
            raise ValueError("text_encoder.freeze demande des poids déjà appris : renseigner text_encoder.clip_dir")
        text_encoder = CLIPTextEncoder(
            vocab_size=len(tokenizer),
            max_len=cfg["max_len"],
            dim=cfg["dim"],
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
            end_id=tokenizer.end_id,
            proj_dim=cfg["proj_dim"],
        )

    if cfg["freeze"]:
        text_encoder.eval().requires_grad_(False)
    return text_encoder
