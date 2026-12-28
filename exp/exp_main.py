import copy
import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from data_provider.data_factory import ensure_patch_cache, pretrain_loaders
from data_provider.data_loader import TransitionPatchDataset
from exp.exp_basic import Exp_Basic
from layers.causal_graph import CausalWindowGraph
from layers.decoder import Decoder
from layers.encoder import Encoder
from layers.predictor import CoarsePredictor, TransformerPredictor
from layers.quantizer import Quantizer
from utils.backbone_utils import extract_channel_features, pretrain_loss
from utils.metrics import metrics_from_scores
from utils.norm_ops import update_ema

class Exp_Main(Exp_Basic):

    def __init__(self, args):
        super().__init__(args)
        self.backbone_dir = os.path.join(self.args.checkpoints, 'backbone')
        self.head_dir = os.path.join(self.args.checkpoints, 'readout')
        self.result_dir = os.path.join(self.args.results, self.args.model)
        self.feature_dir = os.path.join(self.args.cache_dir, 'features')
        for d in (self.backbone_dir, self.head_dir, self.result_dir, self.feature_dir):
            os.makedirs(d, exist_ok=True)

    def _backbone_ckpt(self, seed):
        return os.path.join(self.backbone_dir, f'{self.args.data}_s{seed}.pth')

    def _head_ckpt(self, seed):
        return os.path.join(self.head_dir, f'{self.args.data}_s{seed}.pth')

    def _result_json(self, seed):
        return os.path.join(self.result_dir, f'{self.args.data}_s{seed}.json')

    def _build_encoder_decoder_pair(self, device):
        args = self.args
        n_codes = args.num_codes
        n_patches = args.seq_len // args.patch_len
        encoder = Encoder(n_patches, args.patch_len, 128, 64, 32, 2, 4, 2, 1).to(device)
        quantizer = Quantizer(n_codes, 128).to(device)
        predictor = TransformerPredictor(num_codes=n_codes, nhead=4, num_layers=2, hidden_dim=128, num_patches=n_patches, latent_dim=128).to(device)
        coarse = CoarsePredictor(num_codes=n_codes, nhead=4, num_layers=2, hidden_dim=128, num_patches=n_patches, latent_dim=128).to(device)
        decoder = Decoder(128, 1, args.patch_len).to(device)
        enc_t = copy.deepcopy(encoder).eval()
        q_t = copy.deepcopy(quantizer).eval()
        for model in (enc_t, q_t):
            for p in model.parameters():
                p.requires_grad_(False)
        return (encoder, quantizer, predictor, coarse, decoder, enc_t, q_t)

    def pretrain_backbone(self, train_npz, seed):
        ckpt_path = self._backbone_ckpt(seed)
        if os.path.exists(ckpt_path):
            return torch.load(ckpt_path, map_location='cpu', weights_only=True)
        device = self.device
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.cuda.manual_seed_all(seed)
        train_loader, val_loader = pretrain_loaders(train_npz, self.args.batch_size, self.args.num_workers)
        encoder, quantizer, predictor, coarse, decoder, enc_t, q_t = self._build_encoder_decoder_pair(device)
        n_ch = int(np.load(train_npz, mmap_mode='r')['x_patches'].shape[-1])
        aff_w = torch.ones(n_ch, device=device, requires_grad=True)
        aff_b = torch.zeros(n_ch, device=device, requires_grad=True)
        params = list(encoder.parameters()) + list(quantizer.parameters()) + list(predictor.parameters()) + list(coarse.parameters()) + list(decoder.parameters()) + [aff_w, aff_b]
        opt = torch.optim.Adam(params, lr=self.args.pretrain_lr)
        best_val = float('inf')
        best_state = None
        for ep in range(self.args.pretrain_epochs):
            for m in (encoder, quantizer, predictor, coarse, decoder):
                m.train()
            for px, py in train_loader:
                px, py = (px.to(device), py.to(device))
                opt.zero_grad(set_to_none=True)
                loss = pretrain_loss(encoder, quantizer, predictor, coarse, decoder, enc_t, q_t, px, py, aff_w, aff_b)
                loss.backward()
                opt.step()
                update_ema(encoder, enc_t, 0.996)
                update_ema(quantizer, q_t, 0.996)
            for m in (encoder, quantizer, predictor, coarse, decoder, enc_t, q_t):
                m.eval()
            va_losses = []
            with torch.no_grad():
                for px, py in val_loader:
                    px, py = (px.to(device), py.to(device))
                    va_losses.append(float(pretrain_loss(encoder, quantizer, predictor, coarse, decoder, enc_t, q_t, px, py, aff_w, aff_b)))
            val_loss = float(np.mean(va_losses))
            print(f'[pretrain {self.args.data} s{seed}] epoch {ep + 1}/{self.args.pretrain_epochs} val_loss={val_loss:.6f}', flush=True)
            if val_loss < best_val:
                best_val = val_loss
                best_state = {'encoder_online': {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}, 'quantizer_online': {k: v.detach().cpu().clone() for k, v in quantizer.state_dict().items()}, 'predictor_online': {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}, 'affine_w': aff_w.detach().cpu().clone(), 'affine_b': aff_b.detach().cpu().clone()}
        torch.save(best_state, ckpt_path)
        del encoder, quantizer, predictor, coarse, decoder, enc_t, q_t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return best_state

    def _load_frozen_backbone(self, state):
        device = self.device
        n_patches = self.args.seq_len // self.args.patch_len
        encoder = Encoder(n_patches, self.args.patch_len, 128, 64, 32, 2, 4, 2, 1).to(device)
        quantizer = Quantizer(self.args.num_codes, 128).to(device)
        predictor = TransformerPredictor(num_codes=self.args.num_codes, nhead=4, num_layers=2, hidden_dim=128, num_patches=n_patches, latent_dim=128).to(device)
        encoder.load_state_dict(state['encoder_online'])
        quantizer.load_state_dict(state['quantizer_online'])
        predictor.load_state_dict(state['predictor_online'])
        for m in (encoder, quantizer, predictor):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        return (encoder, quantizer, predictor)

    def _load_or_build_features(self, test_npz, state, seed):
        fp = os.path.join(self.feature_dir, f'{self.args.data}_s{seed}.pt')
        if os.path.exists(fp):
            return torch.load(fp, map_location='cpu', weights_only=True)
        dataset = TransitionPatchDataset(test_npz)
        encoder, quantizer, predictor = self._load_frozen_backbone(state)
        aff_w, aff_b = (state['affine_w'], state['affine_b'])
        device = self.device
        n_ch = dataset.x_patches.shape[-1]
        prob_l, fut_l, raw_l, lab_l = ([], [], [], [])
        with torch.no_grad():
            for st in range(0, len(dataset), 256):
                xb = dataset.x_patches[st:st + 256].float().to(device)
                feats = extract_channel_features(xb, encoder, quantizer, predictor, aff_w, aff_b)
                prob_l.append(feats['probabilities'].cpu())
                fut_l.append(feats['future'].cpu())
                raw_l.append(dataset.x_patches[st:st + 256].float().reshape(xb.size(0), -1, n_ch))
                lab_l.append(dataset.y_label[st:st + 256].max(dim=1).values.float())
        del encoder, quantizer, predictor
        full = {'probabilities': torch.cat(prob_l, dim=0), 'future': torch.cat(fut_l, dim=0), 'raw': torch.cat(raw_l, dim=0), 'label': torch.cat(lab_l, dim=0)}
        torch.save(full, fp)
        return full

    def _build_split_caches(self, full, dataset):
        n = len(dataset)
        tr = int(n * 0.6)
        va = tr + int(n * 0.2)
        idxs = [list(range(0, tr - 1)), list(range(tr, va - 1)), list(range(va, n))]
        gap = self.args.gap
        n_total = full['label'].size(0)
        ar = np.arange(n_total)
        prev_map = np.where(ar < gap, ar, ar - gap)
        cg = CausalWindowGraph(int(full['raw'].shape[-1]))
        out = []
        for idx in idxs:
            sl = torch.tensor(idx, dtype=torch.long)
            psl = torch.tensor(prev_map[idx], dtype=torch.long)
            d = {k: v.index_select(0, sl) for k, v in full.items()}
            d['previous_probabilities'] = full['probabilities'].index_select(0, psl)
            d['previous_raw'] = full['raw'].index_select(0, psl)
            gs = []
            with torch.no_grad():
                raws = d['raw']
                for st in range(0, raws.size(0), 256):
                    gs.append(cg(raws[st:st + 256]).cpu())
            d['graph'] = torch.cat(gs, dim=0)
            out.append(d)
        return out

    def _predict_normalized(self, head, f_norm, device):
        head.eval()
        sc, chs = ([], [])
        with torch.no_grad():
            for s in range(0, f_norm.size(0), 256):
                lg = head.risk(f_norm[s:s + 256])
                rl = torch.logsumexp(lg, dim=1) - math.log(lg.size(1))
                sc.append(torch.sigmoid(rl).numpy())
                chs.append(torch.sigmoid(lg).numpy())
        return (np.concatenate(sc), np.concatenate(chs))

    def _fit_readout(self, head, caches):
        device = torch.device('cpu')
        head.to(device)
        f_tr_raw, f_va_raw, f_te_raw = [self._raw_cube(head, c) for c in caches]
        flat_tr = f_tr_raw.reshape(-1, f_tr_raw.size(-1))
        mean = flat_tr.mean(dim=0).view(1, 1, -1)
        std = flat_tr.std(dim=0, unbiased=False).clamp_min(1e-05).view(1, 1, -1)
        head.feat_mean.copy_(mean)
        head.feat_std.copy_(std)
        ftr = head.normalize_features(f_tr_raw)
        fva = head.normalize_features(f_va_raw)
        fte = head.normalize_features(f_te_raw)
        y_tr = caches[0]['label']
        y_va = caches[1]['label']
        n_tr = y_tr.numel()
        positives = float(y_tr.sum().item())
        pos_w = torch.tensor(min(15.0, (n_tr - positives) / max(positives, 1.0)), dtype=torch.float32)
        opt = torch.optim.AdamW(head.risk.parameters(), lr=self.args.learning_rate, weight_decay=self.args.weight_decay)
        best_auc = -np.inf
        best_state = copy.deepcopy(head.risk.state_dict())
        stale = 0
        best_ep = 0
        for ep in range(self.args.train_epochs):
            head.risk.train()
            perm = torch.randperm(n_tr)
            for s in range(0, n_tr, self.args.batch_size):
                idx = perm[s:s + self.args.batch_size]
                logits = head.risk(ftr[idx])
                rl = torch.logsumexp(logits, dim=1) - math.log(logits.size(1))
                loss = F.binary_cross_entropy_with_logits(rl, y_tr[idx], pos_weight=pos_w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.risk.parameters(), 1.0)
                opt.step()
            vs, _ = self._predict_normalized(head, fva, device)
            va = roc_auc_score(y_va.numpy(), vs)
            if va > best_auc:
                best_auc = float(va)
                best_state = copy.deepcopy(head.risk.state_dict())
                stale = 0
                best_ep = ep + 1
            else:
                stale += 1
            if stale >= self.args.patience:
                break
        head.risk.load_state_dict(best_state)
        vs, _ = self._predict_normalized(head, fva, device)
        ts, tch = self._predict_normalized(head, fte, device)
        res = {'val_labels': y_va.numpy(), 'val_scores': vs, 'test_labels': caches[2]['label'].numpy(), 'test_scores': ts, 'test_channel_scores': tch}
        return (res, best_auc, best_ep)

    def _raw_cube(self, head, cache, chunk=128):
        out = []
        n = cache['label'].numel()
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            feats = {'probabilities': cache['probabilities'][s:e], 'future': cache['future'][s:e], 'previous_probabilities': cache['previous_probabilities'][s:e]}
            out.append(head.raw_features(feats, cache['graph'][s:e], cache['raw'][s:e], cache['previous_raw'][s:e]).cpu())
        return torch.cat(out, dim=0)

    def train(self):
        args = self.args
        train_npz, test_npz = ensure_patch_cache(args.data, args.root_path, args.cache_dir, args.seq_len, args.horizon, args.patch_len)
        dataset = TransitionPatchDataset(test_npz)
        all_rows = []
        for i in range(args.itr):
            seed = args.seed + i
            state = self.pretrain_backbone(train_npz, seed)
            full = self._load_or_build_features(test_npz, state, seed)
            caches = self._build_split_caches(full, dataset)
            torch.manual_seed(seed + 77)
            torch.cuda.manual_seed_all(seed + 77)
            self.model = self._build_model()
            res, best_val_auc, best_ep = self._fit_readout(self.model, caches)
            m = metrics_from_scores(res['val_labels'], res['val_scores'], res['test_labels'], res['test_scores'], window=args.seq_len)
            row = {'dataset': args.data, 'seed': seed, 'model': args.model, 'val_auc': float(best_val_auc), 'best_epoch': int(best_ep), 'params': int(sum((p.numel() for p in self.model.parameters() if p.requires_grad))), **m}
            torch.save({'model': self.model.state_dict()}, self._head_ckpt(seed))
            np.savez(self._result_json(seed)[:-5] + '.npz', **res)
            with open(self._result_json(seed), 'w') as f:
                json.dump(row, f, indent=2)
            print(json.dumps(row), flush=True)
            all_rows.append(row)
        return all_rows

    def test(self):
        args = self.args
        _, test_npz = ensure_patch_cache(args.data, args.root_path, args.cache_dir, args.seq_len, args.horizon, args.patch_len)
        dataset = TransitionPatchDataset(test_npz)
        all_rows = []
        for i in range(args.itr):
            seed = args.seed + i
            ckpt = torch.load(self._head_ckpt(seed), map_location='cpu', weights_only=True)
            head = self._build_model()
            head.load_state_dict(ckpt['model'])
            head.eval()
            state = self.pretrain_backbone(os.path.join(args.cache_dir, f'{args.data}_train.npz'), seed)
            full = self._load_or_build_features(test_npz, state, seed)
            caches = self._build_split_caches(full, dataset)
            vl, vs, _ = self._eval_head_forward(head, caches[1])
            tl, ts, _ = self._eval_head_forward(head, caches[2])
            m = metrics_from_scores(vl, vs, tl, ts, window=args.seq_len)
            row = {'dataset': args.data, 'seed': seed, **m}
            print(json.dumps(row), flush=True)
            all_rows.append(row)
        return all_rows

    def _eval_head_forward(self, head, cache, batch_size=256):
        labels, scores = ([], [])
        for s in range(0, cache['label'].shape[0], batch_size):
            e = min(cache['label'].shape[0], s + batch_size)
            feats = {'probabilities': cache['probabilities'][s:e], 'future': cache['future'][s:e], 'previous_probabilities': cache['previous_probabilities'][s:e]}
            with torch.no_grad():
                out = head(feats, cache['graph'][s:e], cache['raw'][s:e], cache['previous_raw'][s:e])
            labels.extend(cache['label'][s:e].numpy())
            scores.extend(out['risk'].numpy())
        return (np.asarray(labels), np.asarray(scores), None)
