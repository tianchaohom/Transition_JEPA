import torch
from torch import nn

class CausalWindowGraph(nn.Module):

    def __init__(self, num_features, self_loop=0.1, rho_clip=0.995, eps=1e-06):
        super().__init__()
        self.num_features = int(num_features)
        self.self_loop = float(self_loop)
        self.rho_clip = float(rho_clip)
        self.eps = float(eps)

    def forward(self, x):
        b, length, channels = x.shape
        u = x[:, :-1, :].transpose(1, 2)
        v = x[:, 1:, :].transpose(1, 2)
        t = u.size(-1)
        u_c = u - u.mean(dim=-1, keepdim=True)
        v_c = v - v.mean(dim=-1, keepdim=True)
        var_u = (u_c * u_c).sum(dim=-1) / t
        var_v = (v_c * v_c).sum(dim=-1) / t
        cov_uu = torch.bmm(u_c, u_c.transpose(1, 2)) / t
        cov_vu = torch.bmm(v_c, u_c.transpose(1, 2)) / t
        std_uu = torch.sqrt((var_u.unsqueeze(1) + self.eps) * (var_u.unsqueeze(2) + self.eps))
        std_vu = torch.sqrt((var_v.unsqueeze(2) + self.eps) * (var_u.unsqueeze(1) + self.eps))
        eye = torch.eye(channels, device=x.device, dtype=x.dtype).unsqueeze(0)
        r_uu = (cov_uu / std_uu).clamp(-self.rho_clip, self.rho_clip) * (1 - eye) + eye
        r_vu = (cov_vu / std_vu).clamp(-self.rho_clip, self.rho_clip)
        b_self = torch.diagonal(r_vu, dim1=1, dim2=2).unsqueeze(-1)
        num = r_vu - b_self * r_uu
        den = torch.sqrt((1.0 - b_self.pow(2)).clamp_min(0.001) * (1.0 - r_uu.pow(2)).clamp_min(0.001))
        pi = (num / den).clamp(-self.rho_clip, self.rho_clip) * (1 - eye)
        w = -0.5 * torch.log1p(-pi.pow(2).clamp(0.0, 1.0 - 0.0001)) * (1 - eye)
        row_sum = w.sum(dim=-1, keepdim=True)
        wbar = torch.where(row_sum > self.eps, w / row_sum.clamp_min(self.eps), eye.expand(b, -1, -1))
        return (1.0 - self.self_loop) * wbar + self.self_loop * eye
