import argparse
import os
import random
import numpy as np
import torch
from exp.exp_main import Exp_Main

def parse_args():
    parser = argparse.ArgumentParser(description='Transition-JEPA anomaly prediction')
    parser.add_argument('--is_training', type=int, default=1)
    parser.add_argument('--model', type=str, default='Transition_JEPA')
    parser.add_argument('--data', type=str, default='PSM', choices=['PSM', 'MSL', 'SMAP', 'SMD', 'SWaT'])
    parser.add_argument('--root_path', type=str, default='./dataset')
    parser.add_argument('--cache_dir', type=str, default='./data_cache')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints')
    parser.add_argument('--results', type=str, default='./results')
    parser.add_argument('--seq_len', type=int, default=100)
    parser.add_argument('--patch_len', type=int, default=20)
    parser.add_argument('--horizon', type=int, default=100)
    parser.add_argument('--num_codes', type=int, default=64)
    parser.add_argument('--n_basis', type=int, default=16)
    parser.add_argument('--alpha_graph', type=float, default=0.5)
    parser.add_argument('--gap', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--pretrain_epochs', type=int, default=10)
    parser.add_argument('--train_epochs', type=int, default=25)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--pretrain_lr', type=float, default=0.0005)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=5e-05)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--itr', type=int, default=3)
    parser.add_argument('--use_gpu', type=bool, default=True)
    parser.add_argument('--gpu', type=int, default=0)
    return parser.parse_args()

def main():
    args = parse_args()
    if args.seq_len % args.patch_len != 0:
        raise ValueError('seq_len must be divisible by patch_len')
    torch.set_num_threads(int(os.environ.get('TJ_THREADS', '4')))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    exp = Exp_Main(args)
    if args.is_training:
        rows = exp.train()
    else:
        rows = exp.test()
    if rows:
        mean_row = {k: float(np.mean([r[k] for r in rows])) for k in ('auc', 'ap', 'pf1', 'ef1') if k in rows[0]}
        print('SUMMARY ' + args.data + ' ' + str(mean_row), flush=True)
if __name__ == '__main__':
    main()
