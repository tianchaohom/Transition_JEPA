import math
import torch
from torch import nn

def js_simplex(p, q, eps=1e-08):
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    m = 0.5 * (p + q)
    return 0.5 * ((p * (p.log() - m.log())).sum(dim=-1) + (q * (q.log() - m.log())).sum(dim=-1))

class ProjectedKAN(nn.Module):

    def __init__(self, d_in, n_basis=16, hidden=16, grid_min=-3.0, grid_max=3.0, sigma=0.5):
        super().__init__()
        self.d_in = int(d_in)
        self.n_basis = int(n_basis)
        self.hidden = int(hidden)
        self.sigma = float(sigma)
        self.ln = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, hidden)
        self.register_buffer('centers', torch.linspace(grid_min, grid_max, n_basis))
        self.theta = nn.Parameter(torch.randn(hidden, n_basis) * 0.1)
        self.w_lin = nn.Parameter(torch.zeros(d_in))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, u):
        v = self.ln(u)
        h = 3.0 * torch.tanh(self.proj(v))
        g = torch.exp(-(h.unsqueeze(-1) - self.centers).pow(2) / (2.0 * self.sigma ** 2))
        phi = g / (g.sum(dim=-1, keepdim=True) + 1e-08)
        basis_sum = (phi * self.theta).sum(dim=-1).sum(dim=-1)
        return self.bias + (v * self.w_lin).sum(dim=-1) + basis_sum

class Model(nn.Module):

    def __init__(self, args=None):
        super().__init__()
        self.num_codes = int(getattr(args, 'num_codes', 64))
        window = int(getattr(args, 'seq_len', 100))
        patch_len = int(getattr(args, 'patch_len', 20))
        self.patches = window // patch_len
        self.alpha_graph = float(getattr(args, 'alpha_graph', 0.5))
        n_basis = int(getattr(args, 'n_basis', 16))
        k = self.num_codes
        p = self.patches
        d = 2 * k + 2 * p + 17
        self.risk_dim = d
        self.register_buffer('feat_mean', torch.zeros(1, 1, d))
        self.register_buffer('feat_std', torch.ones(1, 1, d))
        self.risk = ProjectedKAN(d, n_basis=n_basis, hidden=16)

    def raw_features(self, features, graph, raw, prev_raw):
        current = features['probabilities']
        future = features['future']
        previous = features['previous_probabilities']
        cur_mean = current.mean(dim=2)
        fut_mean = future.mean(dim=2)
        r = raw
        pr = prev_raw
        a = self.alpha_graph
        parts = [(1.0 - a) * cur_mean + a * torch.bmm(graph, cur_mean), fut_mean]
        jsd_prev = js_simplex(current, previous)
        parts.append(jsd_prev)
        delta = r - pr
        parts.extend([delta.abs().mean(dim=1).unsqueeze(-1), delta.std(dim=1).unsqueeze(-1), delta[:, -1].abs().unsqueeze(-1), delta.square().mean(dim=1).sqrt().unsqueeze(-1)])
        parts.append(js_simplex(current, future))
        parts.extend([graph.square().sum(dim=2).unsqueeze(-1), graph.mean(dim=1).unsqueeze(-1)])
        diff = r[:, 1:] - r[:, :-1]
        parts.extend([r.mean(dim=1).unsqueeze(-1), r.std(dim=1).unsqueeze(-1), r[:, -1].unsqueeze(-1), diff.square().mean(dim=1).sqrt().unsqueeze(-1)])
        tvec = torch.linspace(0.0, 1.0, r.size(1), device=r.device, dtype=r.dtype)
        tcenter = tvec - tvec.mean()
        slope = (r * tcenter.view(1, -1, 1)).sum(dim=1) / (tcenter.pow(2).sum() + 1e-08) / float(r.size(1))
        rmc = r - r.mean(dim=1, keepdim=True)
        prmc = pr - pr.mean(dim=1, keepdim=True)
        corr_pr = (rmc * prmc).sum(dim=1) / (rmc.square().sum(dim=1).sqrt() * prmc.square().sum(dim=1).sqrt() + 1e-06)
        latent_step = (current[:, :, 1:] - current[:, :, :-1]).abs().sum(dim=-1).mean(dim=2)
        parts.extend([r.min(dim=1).values.unsqueeze(-1), r.max(dim=1).values.unsqueeze(-1), r.median(dim=1).values.unsqueeze(-1), slope.unsqueeze(-1), corr_pr.unsqueeze(-1), (r - pr).abs().max(dim=1).values.unsqueeze(-1), latent_step.unsqueeze(-1)])
        return torch.cat(parts, dim=-1)

    def normalize_features(self, f):
        return (f - self.feat_mean) / self.feat_std

    def forward(self, features, graph, raw, prev_raw):
        f_raw = self.raw_features(features, graph, raw, prev_raw)
        channel_logits = self.risk(self.normalize_features(f_raw))
        risk_logits = torch.logsumexp(channel_logits, dim=1) - math.log(channel_logits.size(1))
        return {'risk_logits': risk_logits, 'risk': torch.sigmoid(risk_logits), 'channel_logits': channel_logits, 'channel_risk': torch.sigmoid(channel_logits)}
