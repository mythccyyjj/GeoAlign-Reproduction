"""
Training script for GeoAlign Stream 1:
Asymmetric Geometry-Rectified Adapter (AGRA / AutoEnc_MoE) with OTCA + DAMO.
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
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torch.utils.data as tdata
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

sys.path.insert(0, os.getcwd())
import data.dataset  # noqa: F401  (registers datasets)
import utils.losses  # noqa: F401  (registers losses)
from models import *  # noqa: F401,F403  (registers models)
from utils.utils import DATASET, LOSS, MODEL, Logger, Recorder, move_to, update_args


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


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
def eval_stream1_d2s(model, feat_dir: str, device, zero_shot: bool = False, batch_size: int = 256):
    """Evaluate D2S retrieval matching evaluate.py's exact protocol."""
    sat_feat = torch.load(osp.join(feat_dir, 'sat_feat'), map_location='cpu', weights_only=False).float()
    sat_id = torch.load(osp.join(feat_dir, 'sat_id'), map_location='cpu', weights_only=False)
    dro_feat = torch.load(osp.join(feat_dir, 'dro_feat'), map_location='cpu', weights_only=False).float()
    dro_id = torch.load(osp.join(feat_dir, 'dro_id'), map_location='cpu', weights_only=False)

    def encode(feats: torch.Tensor, view_mode: str):
        if zero_shot:
            return F.normalize(feats, dim=-1)
        outs = []
        for i in range(0, feats.shape[0], batch_size):
            batch = feats[i:i + batch_size].to(device)
            base = model.shared_enc(batch)
            if view_mode == 'dro':
                delta, _, _ = model.moe_layer(base)
                out = base + delta
            else:
                out = base
            outs.append(F.normalize(out, dim=-1).cpu())
        return torch.cat(outs, dim=0)

    if model is not None:
        model.eval()
    g_feat = encode(sat_feat, 'sat').to(device)
    q_feat = encode(dro_feat, 'dro').to(device)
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
    top1 = float(cmc[0])
    top5 = float(cmc[4] if len(cmc) > 4 else cmc[-1])
    top10 = float(cmc[9] if len(cmc) > 9 else cmc[-1])
    ap = float(ap_sum / denom)
    return dict(top1=top1, top5=top5, top10=top10, ap=ap)


def parse():
    parser = argparse.ArgumentParser(description='GeoAlign Stream 1 Training (AutoEnc_MoE + OTCA + DAMO)')
    parser.add_argument('cfg', nargs='?', default='configs/base_stream1.yml', type=str, help='YAML config path')
    parser.add_argument('--gpu', '-g', default='0', type=str, help='GPU index')
    parser.add_argument('--result_path', default='outputs', type=str, help='Output directory root')
    parser.add_argument('--exp_name', default=None, type=str, help='Experiment subfolder name')
    parser.add_argument('--resume', default=None, type=str, help='Checkpoint path to resume from')
    parser.add_argument('--epochs', type=int, default=None, help='Override train.epochs')
    parser.add_argument('--eval_epoch', type=int, default=None, help='Override train.eval_epoch')
    parser.add_argument('--save_epoch', type=int, default=None, help='Override train.save_epoch')
    parser.add_argument('--batch_size', type=int, default=None, help='Override train.batch_size')
    parser.add_argument('--workers', type=int, default=None, help='Override DataLoader workers')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    args = parser.parse_args()
    opt = update_args(args)
    return opt


def main():
    opt = parse()
    set_all_seeds(opt.seed)

    # Apply CLI overrides cleanly
    if opt.epochs is not None:
        opt.train.epochs = int(opt.epochs)
    if opt.eval_epoch is not None:
        opt.train.eval_epoch = int(opt.eval_epoch)
    if opt.save_epoch is not None:
        opt.train.save_epoch = int(opt.save_epoch)
    if opt.batch_size is not None:
        opt.train.batch_size = int(opt.batch_size)
    if opt.workers is not None:
        opt.workers = int(opt.workers)
    elif os.name == 'nt':
        opt.workers = 0

    # Device setup
    if torch.cuda.is_available():
        gpu_str = str(opt.gpu).strip()
        if ',' in gpu_str or gpu_str == '':
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu_str
            device = torch.device('cuda:0')
        else:
            device = torch.device(f'cuda:{int(gpu_str)}')
    else:
        device = torch.device('cpu')
    cudnn.benchmark = True

    exp_name = opt.exp_name if opt.exp_name else osp.splitext(osp.basename(opt.cfg))[0]
    save_dir = osp.join(opt.result_path, exp_name)
    os.makedirs(save_dir, exist_ok=True)
    log_file = osp.join(save_dir, f"Train_Stream1_{time.strftime('%Y%m%d_%H%M%S')}.log")
    logger = Logger(log_file)
    sys.stdout = logger

    try:
        print(f"========== GeoAlign Stream 1 Training ==========")
        print(f"Device: {device} | Exp: {exp_name} | Seed: {opt.seed}")
        print(f"Args: {opt}")

        # Dataset & DataLoader
        print("==> Loading training features...")
        trainset = DATASET[opt.train.dataset](**opt.train)
        n_train = len(trainset)
        effective_bs = min(int(opt.train.batch_size), n_train)
        if effective_bs != int(opt.train.batch_size):
            print(f"[Info] Clamped batch_size from {opt.train.batch_size} to {effective_bs} (dataset size={n_train})")
            opt.train.batch_size = effective_bs
        if int(opt.model.query_num) > effective_bs:
            opt.model.query_num = max(1, effective_bs - 1)
            print(f"[Info] Clamped model.query_num to {opt.model.query_num}")
        drop_last = n_train > effective_bs

        trainloader = tdata.DataLoader(
            trainset,
            batch_size=effective_bs,
            shuffle=True,
            num_workers=opt.workers,
            drop_last=drop_last,
            pin_memory=(device.type == 'cuda'),
        )
        print(f"  -> Train sat scenes: {n_train}, drone IDs: {len(trainset.dro_id_list)}, batch_size: {effective_bs}, steps/epoch: {len(trainloader)}")

        eval_feat_dir = osp.join(opt.eval.data_path, opt.eval.feat) if opt.eval.data_path else opt.eval.feat
        if not osp.exists(eval_feat_dir):
            eval_feat_dir = osp.join(os.getcwd(), opt.eval.feat)
        has_eval = osp.exists(osp.join(eval_feat_dir, 'sat_feat')) and osp.exists(osp.join(eval_feat_dir, 'dro_feat'))

        # Build model
        print("==> Building AutoEnc_MoE model...")
        model = MODEL[opt.model.name](**opt.model)
        start_epoch = 0
        if opt.resume and osp.isfile(opt.resume):
            print(f"  -> Resuming from {opt.resume}")
            ckpt = torch.load(opt.resume, map_location='cpu', weights_only=False)
            if isinstance(ckpt, dict) and 'epoch' in ckpt:
                start_epoch = int(ckpt['epoch'])
            model.load_state_dict(ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt)

        # CRITICAL FIX: AutoEnc_MoE stores logit_scale in a plain dict,
        # so model.to(device) does NOT move those Parameters to CUDA!
        model.to(device)
        for k in list(model.logit_scale.keys()):
            model.logit_scale[k] = torch.nn.Parameter(model.logit_scale[k].data.to(device))

        optimizer = model.build_opt(opt)

        # Cosine LR scheduler with linear warmup
        train_steps = len(trainloader) * int(opt.train.epochs)
        warmup_steps = len(trainloader) * int(opt.train.warm_epochs)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_training_steps=max(1, train_steps),
            num_warmup_steps=min(warmup_steps, max(1, train_steps - 1)),
        )

        # Recorder & criterion
        recorder = Recorder({'Loss': 'f'})
        criterion = LOSS[opt.train.loss[0]](opt.train.loss_w[0], opt, recorder, device)

        history = {
            'exp_name': exp_name,
            'device': str(device),
            'zero_shot': None,
            'best_top1': -1.0,
            'best_epoch': -1,
            'epochs': [],
            'evals': [],
        }

        if has_eval:
            zs = eval_stream1_d2s(None, eval_feat_dir, device, zero_shot=True, batch_size=opt.eval.batch_size)
            history['zero_shot'] = zs
            print(f"[Zero-Shot D2S] top-1: {zs['top1']:.2%} | top-5: {zs['top5']:.2%} | top-10: {zs['top10']:.2%} | AP: {zs['ap']:.2%}")
        else:
            print(f"[Warning] Eval features not found at {eval_feat_dir}; skipping inline evaluation.")

        print(f"==> Start Training ({start_epoch} -> {opt.train.epochs} epochs)...")
        t_start = time.time()
        best_top1 = -1.0
        for epoch in range(start_epoch, int(opt.train.epochs)):
            model.train()
            recorder.reset()
            opt.train.this_epoch = epoch
            expert_load_sum = None

            for batch_idx, batch in enumerate(trainloader):
                optimizer.zero_grad(set_to_none=True)
                batch = move_to(batch, device)
                batch = model(batch)
                loss = criterion(batch, model.logit_scale, opt)

                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"[Error] NaN/Inf loss detected at epoch {epoch}, batch {batch_idx}")
                    return

                loss.backward()
                if opt.train.clip_grad:
                    torch.nn.utils.clip_grad_value_(model.parameters(), float(opt.train.clip_grad))
                optimizer.step()
                scheduler.step()

                recorder.update('Loss', loss.item(), effective_bs, type='f')
                if 'expert_loads' in batch and batch['expert_loads'] is not None:
                    el = batch['expert_loads'].detach().cpu().float()
                    expert_load_sum = el if expert_load_sum is None else (expert_load_sum + el)

            lr_now = scheduler.get_last_lr()[0]
            load_str = ''
            expert_loads_list = None
            if expert_load_sum is not None:
                total_assign = max(1.0, float(expert_load_sum.sum().item()))
                frac = (expert_load_sum / total_assign).tolist()
                expert_loads_list = [round(x, 4) for x in frac]
                load_str = ' loads:' + '[' + ','.join(f'{x:.2f}' for x in frac) + ']'

            ep_metrics = {
                'epoch': epoch + 1,
                'lr': lr_now,
                'expert_loads': expert_loads_list,
            }
            for k, v in recorder.meter_dict.items():
                ep_metrics[k] = float(v['meter'].avg)
            history['epochs'].append(ep_metrics)

            if (epoch + 1) == 1 or (epoch + 1) % max(1, int(opt.train.epochs) // 15) == 0 or (epoch + 1) % int(opt.train.eval_epoch) == 0 or (epoch + 1) == int(opt.train.epochs):
                msg = f"Epoch[{epoch+1:03d}/{opt.train.epochs}] lr:{lr_now:.6f} " + ' '.join(recorder.display()) + load_str
                print(msg)

            # Save checkpoint
            if ((epoch + 1) % int(opt.train.save_epoch) == 0) or ((epoch + 1) == int(opt.train.epochs)):
                ckpt_path = osp.join(save_dir, f'{epoch + 1}_param.t')
                torch.save({'model': model.state_dict(), 'epoch': epoch + 1}, ckpt_path)
                print(f"  -> Saved checkpoint: {ckpt_path}")

            # Evaluate
            if has_eval and (((epoch + 1) % int(opt.train.eval_epoch) == 0) or ((epoch + 1) == int(opt.train.epochs))):
                ev = eval_stream1_d2s(model, eval_feat_dir, device, zero_shot=False, batch_size=opt.eval.batch_size)
                ev['epoch'] = epoch + 1
                history['evals'].append(ev)
                print(f"  [Eval D2S Ep {epoch+1:03d}] top-1: {ev['top1']:.2%} | top-5: {ev['top5']:.2%} | top-10: {ev['top10']:.2%} | AP: {ev['ap']:.2%}")
                if ev['top1'] >= best_top1:
                    best_top1 = ev['top1']
                    history['best_top1'] = best_top1
                    history['best_epoch'] = epoch + 1
                    best_path = osp.join(save_dir, 'best_param.t')
                    torch.save({'model': model.state_dict(), 'epoch': epoch + 1, 'eval': ev}, best_path)

        elapsed = time.time() - t_start
        history['elapsed_sec'] = round(elapsed, 2)
        metrics_path = osp.join(save_dir, 'metrics_stream1.json')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)
        print(f"========== Finished Stream 1 in {elapsed:.1f}s | Best R@1: {history['best_top1']:.2%} (Ep {history['best_epoch']}) ==========")
        print(f"Metrics saved to: {metrics_path}")
    finally:
        sys.stdout = logger.console
        logger.file.close()


if __name__ == '__main__':
    main()
