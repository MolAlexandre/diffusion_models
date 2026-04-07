import torch
import kornia

def canny_filter(imgs: torch.Tensor) -> torch.Tensor:
    """ imgs : (B, 3, H, W) ∈ [-1, 1] → (B, 1, H, W) ∈ [-1, 1] """
    imgs_01 = imgs * 0.5 + 0.5   
    gray = kornia.color.rgb_to_grayscale(imgs_01)
    _, edges = kornia.filters.canny(gray) 
    return edges * 2.0 - 1.0