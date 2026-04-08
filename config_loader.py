import yaml
import torch

def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        cfg["device"] = "cpu"
    return cfg