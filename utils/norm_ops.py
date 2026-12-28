import torch
import torch.nn as nn

def instance_normalize(batch: torch.Tensor):
    mean = batch.mean(dim=(1, 2), keepdim=True)
    std = batch.std(dim=(1, 2), keepdim=True) + 1e-06
    normalized = (batch - mean) / std
    return (normalized, mean, std)

@torch.no_grad()
def update_ema(model_online: nn.Module, model_ema: nn.Module, decay: float):
    for p_online, p_ema in zip(model_online.parameters(), model_ema.parameters()):
        p_ema.data.mul_(decay).add_(p_online.data, alpha=1 - decay)

def coarse_scale_to_patch(x_input: torch.Tensor, num_patches: int=5, patch_len: int=20, add_patch_dim: bool=False):
    B, P, L, C = x_input.shape
    x_flat = x_input.view(B, P * L, C)
    x_grouped = x_flat.view(B, L, P, C)
    new_patch = x_grouped.mean(dim=2)
    if add_patch_dim:
        new_patch = new_patch.unsqueeze(1)
    return new_patch
