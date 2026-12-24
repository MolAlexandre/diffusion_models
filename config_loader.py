import yaml
import torch

def apply_test_cpu(cfg: dict) -> dict:
    """Mode test : quelques batches sur CPU, juste pour voir si un script tourne de bout en bout."""
    cfg["device"] = "cpu"
    for section in cfg.values():
        if not isinstance(section, dict):
            continue
        if "epochs" in section:
            section["epochs"] = 1
        if "batch_size" in section:
            section["batch_size"] = min(section["batch_size"], 4)
        if "num_workers" in section:
            section["num_workers"] = 0
        if "num_steps" in section:
            section["num_steps"] = min(section["num_steps"], 10)
    cfg["data"]["max_batches"] = 2

    # Un test n'écrase jamais les vrais poids : save_model/ddpm.pth → save_model/test_cpu/ddpm.pth
    paths = cfg["paths"]
    save_dir, test_dir = paths["save_dir"], paths["save_dir"] + "/test_cpu"
    for key, path in paths.items():
        if key.endswith("_ckpt"):
            paths[key] = path.replace(save_dir, test_dir, 1)
    paths["save_dir"] = test_dir
    return cfg

def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("test_cpu", False):
        cfg = apply_test_cpu(cfg)
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        cfg["device"] = "cpu"
    return cfg
