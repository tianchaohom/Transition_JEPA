import torch
import torch.nn as nn
import torch.nn.functional as F

class Quantizer(nn.Module):

    def __init__(self, num_codes: int, embedding_dim: int, temperature: float=1.0):
        super().__init__()
        self.num_codes = num_codes
        self.embedding_dim = embedding_dim
        self.temperature = temperature
        self.embedding = nn.Embedding(num_codes, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z: torch.Tensor):
        z_norm = F.normalize(z, dim=-1)
        codebook = F.normalize(self.embedding.weight, dim=-1)
        sim = torch.einsum('bnd,kd->bnk', z_norm, codebook)
        dists = 1.0 - sim
        probs = F.softmax(-dists / self.temperature, dim=-1)
        z_q = torch.einsum('bnk,kd->bnd', probs, codebook)
        return (probs, z_q)
