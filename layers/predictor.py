import torch
import torch.nn as nn
LATENT_DIM = 256

class TransformerPredictor(nn.Module):

    def __init__(self, num_codes=128, nhead=4, num_layers=2, hidden_dim=128, dropout=0.1, num_patches=5, latent_dim=256):
        super().__init__()
        self.num_codes = num_codes
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Sequential(nn.Linear(num_codes, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(inplace=False), nn.Dropout(dropout))
        self.pos_emb = nn.Parameter(torch.randn(1, num_patches, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim * 2, dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.var_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=nhead, dropout=dropout, batch_first=True)
        self.var_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(inplace=False), nn.Dropout(dropout), nn.Linear(hidden_dim, num_codes))
        self.latent_proj = nn.Linear(hidden_dim, latent_dim)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, p: torch.Tensor):
        B, N, K = p.shape
        x = self.input_proj(p)
        x = x + self.pos_emb[:, :N, :]
        x = self.transformer(x)
        logits = self.output_proj(x)
        latent_pred = self.latent_proj(x)
        return (logits, latent_pred)

class CoarsePredictor(nn.Module):

    def __init__(self, num_codes=128, nhead=4, num_layers=2, hidden_dim=128, dropout=0.1, num_patches=5, latent_dim=256):
        super().__init__()
        self.num_codes = num_codes
        self.hidden_dim = hidden_dim
        self.num_patches = num_patches
        self.input_proj = nn.Sequential(nn.Linear(num_codes, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(inplace=False), nn.Dropout(dropout))
        self.pos_emb = nn.Parameter(torch.randn(1, num_patches, hidden_dim))
        self.query_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim * 2, dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cross_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=nhead, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(inplace=False), nn.Dropout(dropout), nn.Linear(hidden_dim, num_codes))
        self.latent_proj = nn.Linear(hidden_dim, latent_dim)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, p: torch.Tensor):
        B, N, K = p.shape
        x = self.input_proj(p)
        x = x + self.pos_emb[:, :N, :]
        x = self.transformer(x)
        query = self.query_token.expand(B, -1, -1)
        x_coarse, _ = self.cross_attention(query, x, x)
        x_coarse = self.cross_norm(x_coarse)
        logits = self.output_proj(x_coarse)
        latent_pred = self.latent_proj(x_coarse)
        return (logits, latent_pred)
