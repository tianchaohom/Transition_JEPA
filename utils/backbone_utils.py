import torch
import torch.nn.functional as F
from utils.losses import entropy_losses, kl_loss_coarse, kl_loss_fine, mse_alignment_loss, vq_losses
from utils.norm_ops import coarse_scale_to_patch, instance_normalize

def revin_affine_norm(win, aff_w, aff_b):
    mu = win.mean(dim=(1, 2), keepdim=True)
    std = torch.sqrt(win.var(dim=(1, 2), keepdim=True, unbiased=False) + 1e-05)
    w = aff_w.view(1, 1, 1, -1).expand(win.shape[0], 1, 1, -1)
    b = aff_b.view(1, 1, 1, -1).expand(win.shape[0], 1, 1, -1)
    norm = (win - mu) / std * w + b
    return (norm, (mu, std, w, b))

def revin_affine_denorm(rec, meta, channels):
    mu, std, w, b = meta
    mu_u = mu.permute(0, 3, 1, 2).reshape(-1, 1, 1, 1)
    std_u = std.permute(0, 3, 1, 2).reshape(-1, 1, 1, 1)
    w_u = w.permute(0, 3, 1, 2).reshape(-1, 1, 1, 1)
    b_u = b.permute(0, 3, 1, 2).reshape(-1, 1, 1, 1)
    out_uni = (rec - b_u) / w_u * std_u + mu_u
    b_total, pn, _, ln = out_uni.shape
    bsz = b_total // channels
    return out_uni.view(bsz, channels, pn, ln).permute(0, 2, 3, 1)

def to_channel_patches(win):
    bsz, pn, ln, ch = win.shape
    return win.permute(0, 3, 1, 2).reshape(bsz * ch, pn, ln, 1)

def pretrain_loss(encoder, quantizer, predictor, coarse, decoder, enc_t, q_t, past_mc, future_mc, aff_w, aff_b):
    ch = past_mc.shape[-1]
    past_norm_mc, meta = revin_affine_norm(past_mc, aff_w, aff_b)
    future_norm_mc, _ = revin_affine_norm(future_mc, aff_w, aff_b)
    past_uni = to_channel_patches(past_norm_mc)
    future_uni = to_channel_patches(future_norm_mc)
    h_past = encoder(past_uni)
    p_past, z_past = quantizer(h_past)
    rec = decoder(z_past)
    loss_rec = F.mse_loss(revin_affine_denorm(rec, meta, ch), past_mc)
    logits, z_pred = predictor(p_past)
    h_future = enc_t(future_uni)
    p_future, z_future = q_t(h_future)
    loss_fine = kl_loss_fine(logits, p_future, 0.8)
    future_coarse = coarse_scale_to_patch(future_uni, add_patch_dim=True)
    p_future_coarse, _ = q_t(enc_t(instance_normalize(future_coarse)[0]))
    logits_coarse, _ = coarse(p_past)
    loss_coarse = kl_loss_coarse(logits_coarse, p_future_coarse, 0.8)
    loss_mse = mse_alignment_loss(z_pred, z_future)
    loss_q, loss_commit = vq_losses(h_past, z_past)
    loss_es, loss_eb = entropy_losses(p_past)
    return loss_fine + 0.5 * loss_coarse + 0.1 * loss_mse + loss_q + 0.25 * loss_commit + 0.005 * loss_es + 0.01 * loss_eb + 0.1 * loss_rec

@torch.no_grad()
def extract_channel_features(x, encoder, quantizer, predictor, aff_w, aff_b):
    batch, patches, length, channels = x.shape
    flat = x.permute(0, 3, 1, 2).reshape(batch * channels, patches, length, 1)
    mean = flat.mean(dim=(1, 2), keepdim=True)
    std = torch.sqrt(flat.var(dim=(1, 2), keepdim=True, unbiased=False) + 1e-05)
    w_u = aff_w.to(flat.device).repeat(batch).view(batch * channels, 1, 1, 1)
    b_u = aff_b.to(flat.device).repeat(batch).view(batch * channels, 1, 1, 1)
    normalized = (flat - mean) / std * w_u + b_u
    probabilities, _ = quantizer(encoder(normalized))
    future_logits, _ = predictor(probabilities)
    future = torch.softmax(future_logits, dim=-1)
    codes = probabilities.shape[-1]
    return {'probabilities': probabilities.reshape(batch, channels, patches, codes), 'future': future.reshape(batch, channels, patches, codes)}
