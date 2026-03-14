from dataclasses import dataclass, field
from typing import List
import torch


@dataclass
class UNetConfig:
    in_ch:     int        = 3
    out_ch:    int        = 3
    channels:  List[int]  = field(default_factory=lambda: [64, 128, 256, 512])
    has_attn:  List[bool] = field(default_factory=lambda: [False, True, True, True])
    dim_time:  int        = 128
    groups:    int        = 8
    num_heads: int        = 4
    time_embedding: bool = True
    skip_connection: bool = True


@dataclass
class SchedulerConfig:
    T:          int   = 500
    beta_start: float = 1e-4
    beta_end:   float = 0.02


@dataclass
class DataConfig:
    dataset:      str = "CIFAR10"
    data_dir:     str = "./data"
    img_size:     int = 32
    img_channels: int = 3
    batch_size:   int = 64
    num_workers:  int = 4


@dataclass
class TrainConfig:
    epochs:         int   = 10
    lr:             float = 2e-4
    grad_clip:      float = 1.0
    ema_decay:      float = 0.9999
    save_every:     int   = 5
    sample_every:   int   = 5
    n_samples:      int   = 4
    checkpoint_dir: str   = "./checkpoints"
    log_dir:        str   = "./runs"
    output_dir:     str   = "./output"


@dataclass
class Config:
    unet:      UNetConfig      = field(default_factory=UNetConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data:      DataConfig      = field(default_factory=DataConfig)
    train:     TrainConfig     = field(default_factory=TrainConfig)
    device:    str             = "cuda" if torch.cuda.is_available() else "cpu"
    seed:      int             = 42


CIFAR10_CONFIG = Config(
    unet=UNetConfig(
        channels = [64, 128, 256],  
        has_attn = [False, True, True],
        dim_time = 128,
    ),
    scheduler=SchedulerConfig(T=200), 
    data=DataConfig(
        dataset    = "CIFAR10",
        img_size   = 32,
        batch_size = 128,
    ),
    train=TrainConfig(
        epochs       = 5,
        sample_every = 5,
        save_every   = 5,
        n_samples    = 1,
    ),
)