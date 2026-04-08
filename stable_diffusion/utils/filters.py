import torch
import kornia

def canny_filter(imgs: torch.Tensor) -> torch.Tensor:
    """ imgs : (B, 1 ou 3, H, W) ∈ [-1, 1] → (B, 1, H, W) ∈ [-1, 1] """
    imgs_01 = imgs * 0.5 + 0.5
    if imgs_01.shape[1] == 3:
        gray = kornia.color.rgb_to_grayscale(imgs_01)
    else:
        gray = imgs_01  # déjà en niveaux de gris
    _, edges = kornia.filters.canny(gray)
    return edges * 2.0 - 1.0