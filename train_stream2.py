"""
Training script for GeoAlign Stream 2:
Intrinsic Structure Mining Stream (ISMS) via manifold-constrained whitening.
"""

import argparse
import json
import os
import os.path as osp
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from models.unsupervised_fusion import ISMS
from utils.unsupervised_losses import ISMSLoss


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_concat_layers(feat_root: str, layers: list):
    """Load and concatenate L2-normalized multi-layer features (matching evaluate.py)."""
    sat_list, dro_list = [], []
    sat_id, dro_id = None, None
    for layer in layers:
        layer_dir = osp.join(feat_root, str(layer))
        s_f = torch.load(osp.join(layer_dir, 'sat_feat'), map_location='cpu', weights_only=False).float()
        d_f = torch.load(osp.join(layer_dir, 'dro_feat'), map_location='cpu', weights_only=False).float()
        if sat_id is None:
            sat_id = torch.load(osp.join(layer_dir, 'sat_id'), map_location='cpu', weights_only=False)
            dro_id = torch.load(osp.join(layer_dir, 'dro_id'), map_location='cpu', weights_only=False)
        sat_list.append(F.normalize(s_f, dim=-1))
        dro_list.append(F.normalize(d_f, dim=-1))
    return torch.cat(sat_list, dim=-1), torch.cat(dro_list, dim=-1), sat_id, dro_id


def compute_mAP_standard(index, good_index, junk_index):
    ap = 0.0
    cmc = np.zeros(len(index), dtype=np.int32)
    if good_index.size == 0:
        cmc[0] = -1
        return ap, cmc
    mask = np.isin(index, junk_index, invert=True)
    index = index[mask]
    ngood = len(good_index)
    mask = np.isin(index, good_index)
    rows_good = np.argwhere(mask).flatten()
    if rows_good.size == 0:
        return 0.0, cmc
    cmc[rows_good[0]:] = 1
    for i in range(ngood):
        ap += (i + 1.0) / (rows_good[i] + 1.0)
    ap /= ngood
    return ap, cmc


@torch.no_grad()
def eval_isms_d2s(isms: ISMS, sat_cat: torch.Tensor, dro_cat: torch.Tensor, sat_id: torch.Tensor, dro_id: torch.Tensor, device, batch_size: int = 256):
    isms.eval()

    def encode(data):
        outs = []
        for i in range(0, data.shape[0], batch_size):
            batch = data[i:i + batch_size].to(device)
            z, _ = isms(batch)
            outs.append(F.normalize(z, dim=-1).cpu())
        return torch.cat(outs, dim=0)

    g_feat = encode(sat_cat).to(device)
    q_feat = encode(dro_cat).to(device)
    gl = sat_id.cpu().numpy()
    ql = dro_id.cpu().numpy()

    sim = (q_feat @ g_feat.T).cpu().numpy()
    cmc_sum = np.zeros(len(gl), dtype=np.float64)
    ap_sum = 0.0
    valid = 0
    for i in range(len(ql)):
        index = np.argsort(sim[i])[::-1]
        good_index = np.argwhere(gl == ql[i]).flatten()
        junk_index = np.argwhere(gl == -1).flatten()
        ap_tmp, cmc_tmp = compute_mAP_standard(index, good_index, junk_index)
        if cmc_tmp[0] != -1:
            cmc_sum += cmc_tmp
            ap_sum += ap_tmp
            valid += 1
    denom = max(1, valid)
    cmc = cmc_sum / denom
    return dict(
        top1=float(cmc[0]),
        top5=float(cmc[4] if len(cmc) > 4 else cmc[-1]),
        top10=float(cmc[9] if len(cmc) > 9 else cmc[-1]),
        ap=float(ap_sum / denom),
    )


def parse():
    parser = argparse.ArgumentParser(description='GeoAlign Stream 2 (ISMS) Training')
    parser.add_argument('--train_feat_root', default='./feats/dinov3_vith16plus', type=str)
    parser.add_argument('--test_feat_root', default='./feats_test/dinov3_vith16plus', type=str)
    parser.add_argument('--layers', type=int, nargs='+', default=[26, 28])
    parser.add_argument('--latent_dim', type=int, default=1280)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--recon_w', type=float, default=1.0)
    parser.add_argument('--cos_w', type=float, default=0.0)
    parser.add_argument('--ortho_w', type=float, default=1.0)
    parser.add_argument('--indep_w', type=float, default=0.1)
    parser.add_argument('--ica_w', type=float, default=0.05)
    parser.add_argument('--sat_ratio', type=float, default=0.5, help='Fraction of satellite samples per balanced batch')
    parser.add_argument('--eval_every', type=int, default=10)
    parser.add_argument('--save_path', default='./outputs/base_stream2/isms_model_26_28.pth', type=str)
    parser.add_argument('--gpu', default='0', type=str)
    parser.add_argument('--seed', type=int, default=1)
    return parser.parse_args()


def main():
    args = parse()
    set_all_seeds(args.seed)

    if torch.cuda.is_available():
        gpu_str = str(args.gpu).strip()
        if ',' in gpu_str or gpu_str == '':
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu_str
            device = torch.device('cuda:0')
        else:
            device = torch.device(f'cuda:{int(gpu_str)}')
    else:
        device = torch.device('cpu')

    save_dir = osp.dirname(osp.abspath(args.save_path))
    os.makedirs(save_dir, exist_ok=True)
    print(f"========== GeoAlign Stream 2 (ISMS) Training ==========")
    print(f"Device: {device} | Layers: {args.layers} | Latent Dim: {args.latent_dim} | Save: {args.save_path}")

    sat_train, dro_train, _, _ = load_concat_layers(args.train_feat_root, args.layers)
    n_sat, input_dim = sat_train.shape
    n_dro = dro_train.shape[0]
    print(f"Loaded train features: sat={sat_train.shape}, dro={dro_train.shape}")

    has_test = all(osp.exists(osp.join(args.test_feat_root, str(l), 'sat_feat')) for l in args.layers)
    sat_test = dro_test = sat_test_id = dro_test_id = None
    if has_test:
        sat_test, dro_test, sat_test_id, dro_test_id = load_concat_layers(args.test_feat_root, args.layers)
        print(f"Loaded test features:  sat={sat_test.shape}, dro={dro_test.shape}")

    # Keep feature pools on GPU when small enough (massive speedup on RTX 5070)
    sat_pool = sat_train.to(device)
    dro_pool = dro_train.to(device)

    isms = ISMS(input_dim=input_dim, latent_dim=args.latent_dim).to(device)
    criterion = ISMSLoss(recon_w=args.recon_w, cos_w=args.cos_w, ortho_w=args.ortho_w, indep_w=args.indep_w, ica_w=args.ica_w)
    optimizer = torch.optim.AdamW(isms.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    bs_sat = max(2, int(round(args.batch_size * args.sat_ratio)))
    bs_dro = max(2, args.batch_size - bs_sat)
    steps_per_epoch = max(1, (n_dro + bs_dro - 1) // bs_dro)
    print(f"View-balanced batch: sat={bs_sat}, dro={bs_dro}, steps/epoch={steps_per_epoch}")

    history = {
        'device': str(device),
        'layers': args.layers,
        'input_dim': input_dim,
        'latent_dim': args.latent_dim,
        'epochs': [],
        'evals': [],
    }

    t_start = time.time()
    for epoch in range(args.epochs):
        isms.train()
        dro_perm = torch.randperm(n_dro, device=device)
        agg = {}

        for step in range(steps_per_epoch):
            d_start = step * bs_dro
            d_idx = dro_perm[d_start:d_start + bs_dro]
            if d_idx.shape[0] < bs_dro:
                extra = torch.randint(0, n_dro, (bs_dro - d_idx.shape[0],), device=device)
                d_idx = torch.cat([d_idx, extra], dim=0)
            s_idx = torch.randint(0, n_sat, (bs_sat,), device=device)

            x = torch.cat([sat_pool[s_idx], dro_pool[d_idx]], dim=0)
            optimizer.zero_grad(set_to_none=True)
            z, recon = isms(x)
            loss, m = criterion(isms, x, z, recon)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(isms.parameters(), max_norm=10.0)
            optimizer.step()

            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v

        scheduler.step()
        ep_m = {k: v / steps_per_epoch for k, v in agg.items()}
        ep_m['epoch'] = epoch + 1
        ep_m['lr'] = scheduler.get_last_lr()[0]
        history['epochs'].append(ep_m)

        if (epoch + 1) == 1 or (epoch + 1) % max(1, args.epochs // 10) == 0 or (epoch + 1) == args.epochs:
            print(
                f"Epoch[{epoch+1:03d}/{args.epochs}] lr:{ep_m['lr']:.6f} "
                f"total:{ep_m['total']:.5f} recon:{ep_m['loss_recon']:.5f} "
                f"ortho:{ep_m['loss_ortho']:.5f} (err:{ep_m['ortho_err']:.5f}) "
                f"indep:{ep_m['loss_indep']:.5f} (|c|:{ep_m['off_diag_abs']:.4f})"
            )

        if has_test and (((epoch + 1) % args.eval_every == 0) or (epoch + 1) == args.epochs):
            ev = eval_isms_d2s(isms, sat_test, dro_test, sat_test_id, dro_test_id, device)
            ev['epoch'] = epoch + 1
            history['evals'].append(ev)
            print(f"  [Eval ISMS-Only D2S Ep {epoch+1:03d}] top-1: {ev['top1']:.2%} | top-5: {ev['top5']:.2%} | top-10: {ev['top10']:.2%} | AP: {ev['ap']:.2%}")

    # Save raw state_dict to match official isms_model_26_28.pth format
    torch.save(isms.state_dict(), args.save_path)
    elapsed = time.time() - t_start
    history['elapsed_sec'] = round(elapsed, 2)
    metrics_path = osp.join(save_dir, 'metrics_stream2.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    print(f"========== Finished Stream 2 in {elapsed:.1f}s ==========")
    print(f"Model saved to:   {args.save_path}")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == '__main__':
    main()
