import json
import os
import re

import torch

from stable_diffusion.text.captions import all_captions


class Tokenizer:
    """Un mot = un token. Le vocabulaire vient des légendes d'entraînement."""
    SPECIAL = ["<pad>", "<start>", "<end>", "<unk>"]

    def __init__(self, captions: list[str], max_len: int = 16):
        self.max_len = max_len
        words = sorted({w for c in captions for w in self.split(c)})  # trié : même vocabulaire à chaque lancement
        self.vocab = self.SPECIAL + words
        self.word_to_id = {w: i for i, w in enumerate(self.vocab)}
        self.pad_id, self.start_id, self.end_id, self.unk_id = range(4)

    @staticmethod
    def split(text: str) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def __len__(self):
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        return [self.word_to_id.get(w, self.unk_id) for w in self.split(text)]

    def __call__(self, textes: list[str]) -> torch.Tensor:
        out = torch.full((len(textes), self.max_len), self.pad_id, dtype=torch.long)
        for i, text in enumerate(textes):
            ids = [self.start_id] + self.encode(text)[:self.max_len - 2] + [self.end_id]  # trop long : on coupe
            out[i, :len(ids)] = torch.tensor(ids)
        return out  # (B, L)


class CLIPTokenizer(Tokenizer):
    """
    Le tokenizer de CLIP (BPE), à partir de ses fichiers vocab.json et merges.txt.
    Un mot part de ses octets, puis on fusionne les paires de morceaux, de la plus fréquente à la plus rare.
    Il va avec les poids publiés : leurs embeddings suivent cette numérotation.
    """
    def __init__(self, vocab_path: str, merges_path: str, max_len: int = 77, pad_id: int | None = None):
        self.max_len = max_len
        with open(vocab_path, encoding="utf-8") as f:
            self.word_to_id = json.load(f)
        with open(merges_path, encoding="utf-8") as f:
            merges = [tuple(line.split()) for line in f if len(line.split()) == 2 and not line.startswith("#version")]
        self.rank = {pair: i for i, pair in enumerate(merges)}

        self.vocab = list(self.word_to_id)
        self.start_id = self.word_to_id["<|startoftext|>"]
        self.end_id = self.word_to_id["<|endoftext|>"]
        self.pad_id = self.end_id if pad_id is None else pad_id     # ViT-L/14 remplit avec le token de fin, bigG avec 0
        self.unk_id = self.end_id
        self.byte_to_char = self.build_byte_table()

    @staticmethod
    def build_byte_table() -> dict[int, str]:
        # Chaque octet reçoit un caractère visible : le vocabulaire est un fichier texte
        visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
        table = {b: chr(b) for b in visible}
        for i, b in enumerate(b for b in range(256) if b not in visible):
            table[b] = chr(256 + i)
        return table

    @staticmethod
    def split(text: str) -> list[str]:
        # lettres | un chiffre | ponctuation, comme le motif de CLIP
        return re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|(?:[^\w\s]|_)+", text.lower())

    def bpe(self, word: str) -> list[str]:
        parts = [self.byte_to_char[b] for b in word.encode("utf-8")]
        parts[-1] += "</w>"  # marque la fin du mot : "cat</w>" n'est pas le début de "category"
        while len(parts) > 1:
            pair = min(zip(parts, parts[1:]), key=lambda p: self.rank.get(p, float("inf")))
            if pair not in self.rank:
                break
            merged, i = [], 0
            while i < len(parts):
                if tuple(parts[i:i + 2]) == pair:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        return parts

    def encode(self, text: str) -> list[int]:
        return [self.word_to_id.get(p, self.unk_id) for w in self.split(text) for p in self.bpe(w)]


def build_tokenizer(cfg: dict) -> Tokenizer:
    """cfg = config["text_encoder"]. Avec un clip_dir, le tokenizer de CLIP ; sinon celui des légendes."""
    if cfg["clip_dir"] is not None:
        return CLIPTokenizer(
            vocab_path=os.path.join(cfg["clip_dir"], "vocab.json"),
            merges_path=os.path.join(cfg["clip_dir"], "merges.txt"),
            pad_id=0 if cfg["clip_name"] == "big_g_14" else None,
        )
    return Tokenizer(all_captions(), max_len=cfg["max_len"])
