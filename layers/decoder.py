import torch.nn as nn

class Decoder(nn.Module):

    def __init__(self, latent_dim, out_channels, patch_len):
        super().__init__()
        self.out_channels = out_channels
        self.patch_len = patch_len
        self.net = nn.Sequential(nn.Linear(latent_dim, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.1), nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, out_channels * patch_len))
        self.residual_proj = nn.Linear(latent_dim, out_channels * patch_len)

    def forward(self, x):
        B, N, D = x.shape
        x_flat = x.view(B * N, D)
        out_flat = self.net(x_flat)
        residual = self.residual_proj(x_flat)
        out_flat = out_flat + residual
        out = out_flat.view(B, N, self.out_channels, self.patch_len)
        return out
