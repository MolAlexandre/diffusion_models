import torch

DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

# Plusieurs tournures pour un même chiffre : le modèle doit lire le mot utile, pas réciter une phrase
TEMPLATES = [
    "a handwritten {}",
    "the digit {}",
    "a drawing of the number {}",
    "the number {} written by hand",
    "a white {} on a black background",
]

# Un mot que le modèle de base ne rencontre jamais : libre pour nommer un nouveau style (stable_diffusion/train_lora.py)
RARE_WORD = "sks"


def mnist_captions(labels, template: int | None = None) -> list[str]:
    """labels (B,) → B légendes. template=None : tournure tirée au hasard, sinon toujours la même."""
    captions = []
    for label in labels:
        i = torch.randint(len(TEMPLATES), (1,)).item() if template is None else template
        captions.append(TEMPLATES[i].format(DIGITS[int(label)]))
    return captions


def style_captions(labels, template: int | None = None) -> list[str]:
    """La même légende, plus le nom du style à apprendre : « the digit four in sks style »."""
    return [f"{c} in {RARE_WORD} style" for c in mnist_captions(labels, template)]


def all_captions() -> list[str]:
    """Toutes les phrases possibles : c'est sur elles que l'on construit le vocabulaire."""
    phrases = [t.format(d) for t in TEMPLATES for d in DIGITS]
    return phrases + [f"{p} in {RARE_WORD} style" for p in phrases]
