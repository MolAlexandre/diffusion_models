import torch
import torch.nn as nn 
import torch.nn.functional as F
from stable_diffusion.autoencoder.vae import Encoder, Decoder

class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size:int , embedding_dim:int , beta:float ):
        super().__init__()
        self.K = codebook_size
        self.d = embedding_dim
        self.beta = beta

        self.codebook = nn.Embedding(codebook_size, embedding_dim)
    
    def forward(self, z_e: torch.Tensor):
        B, d , H, W = z_e.shape
        z_e_flat = z_e.permute(0,2,3,1).reshape(-1,d) # (B, d, H, W) → (N, d) le batch et la position spatiale ne jouent aucun rôle pour le codebook, chaque N vecteur est traité indépendamment.
        distances = torch.cdist(z_e_flat, self.codebook.weight)

        indices = torch.argmin(distances, dim=1) # sur une ligne on regarde dans d la dim=1 colonne la valeur la plus petite. (N,)
        z_q_flat = self.codebook(indices) # on récupère les lignes d'indices (N,) et on obtient une matrice (N,d)
        z_q = z_q_flat.reshape(B,H,W,d).permute(0,3,1,2)

        codebook_loss = F.mse_loss(z_q, z_e.detach())
        commitment_loss = F.mse_loss(z_e, z_q.detach())
        vq_loss = codebook_loss + self.beta * commitment_loss

        z_q = z_e + (z_q - z_e).detach() # forward z_q, backward coupe le graphe (z_q - z_e), gradient de la loss remonte uniquement via z_e comme si c'était une identité.

        indices = indices.reshape(B, H, W)

        return z_q, vq_loss, indices
    


class VQVAE(nn.Module):
    def __init__(self, img_ch:int =3, latent_ch: int = 4,
                 channels=[64, 128, 256, 256], 
                 has_attn=[False,False,False,False],
                 groups:int = 32,
                 dim_time:int = 256,
                 use_vqvae:bool = True,
                 codebook_size:int = 8192,
                 embedding_dim:int = 4,
                 beta:float = 0.25):
        super().__init__()
        self.encoder = Encoder(img_ch, latent_ch, channels, has_attn, groups, dim_time, use_vqvae)
        self.decoder= Decoder(img_ch, latent_ch, channels, has_attn,groups,dim_time)
        self.quantizer = VectorQuantizer(codebook_size, embedding_dim, beta)
        self.pre_quant_conv = nn.Conv2d(latent_ch, embedding_dim, kernel_size=1)
        self.post_quant_conv = nn.Conv2d(embedding_dim, latent_ch, kernel_size=1)


    # expose le dernier layer du decodeur pour le calcul du poids adaptatif. on remonte les parametres en ordre inverse et on prend le premier Conv2d trouve
    def get_last_layer(self) -> nn.Parameter:
        for module in reversed(list(self.decoder.modules())):
            if isinstance(module, nn.Conv2d):
                return module.weight
        raise ValueError("Aucun Conv2d trouve dans le Decoder.")
    
    def encode(self, x:torch.Tensor):
        z_e, _,_ = self.encoder(x)
        z_e = self.pre_quant_conv(z_e)
        z_q, vq_loss, indices = self.quantizer(z_e)
        z_q = self.post_quant_conv(z_q)
        return z_q, vq_loss, indices
    
    def decode(self, z_q:torch.Tensor):
        return self.decoder(z_q)

    def forward(self,x: torch.Tensor):
        z_q, vq_loss, indices = self.encode(x)
        x_pred = self.decode(z_q)
        return x_pred, vq_loss, indices
