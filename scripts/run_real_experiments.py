"""
Run rigorous unsupervised from-scratch self-training experiments on REAL
University-1652 DINOv3 (dinov3_vith16plus) features:

  Protocol B1 (Strict Disjoint Unseen-Scene Split, ZERO scene leakage):
    - Sort the 701 unique drone scene IDs in feats_test.
    - Even indices -> 351 train IDs (sat + dro only from these 351 scenes).
    - Odd indices  -> 350 unseen test IDs (dro queries + 350 matching sat
                      + 250 distractors = 600 gallery satellite images).
    - Train Stream 1 (AutoEnc_MoE, 300 ep) + Stream 2 (ISMS, 80 ep) from scratch
      using ZERO ground-truth labels, then evaluate on the 350 unseen scenes.

  Protocol B2 (Full 701-Scene Unsupervised Transductive Self-Training):
    - Train Stream 1 (AutoEnc_MoE, 300 ep, batch_size=701, query_num=700)
      + Stream 2 (ISMS, 80 ep, batch_size=512) from scratch on unlabeled
      feats_test features (matching official hyperparameters).
    - Evaluate on full real D2S (37,855 queries x 951 gallery).

No ground-truth labels are ever used in backprop or pseudo-label selection.
"""

import json
import os
import os.path as osp
import re
import shutil
import subprocess
import sys
import torch
import yaml

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
FEATS_D2S = osp.join(REPO_ROOT, 'feats_test', 'dinov3_vith16plus')
OUT_SELF = osp.join(REPO_ROOT, 'outputs_self_trained')
SPLIT_TMP = osp.join(REPO_ROOT, '_exp_b1_split')
RESULTS_DIR = osp.join(REPO_ROOT, 'results')


def load_view(layer_dir: str, view: str):
    feat = torch.load(osp.join(layer_dir, f'{view}_feat'), map_location='cpu', weights_only=False)
    ids = torch.load(osp.join(layer_dir, f'{view}_id'), map_location='cpu', weights_only=False)
    names = torch.load(osp.join(layer_dir, f'{view}_name'), map_location='cpu', weights_only=False)
    return feat, ids, names


def save_view(layer_dir: str, view: str, feat, ids, names):
    os.makedirs(layer_dir, exist_ok=True)
    torch.save(feat, osp.join(layer_dir, f'{view}_feat'))
    torch.save(ids, osp.join(layer_dir, f'{view}_id'))
    torch.save(names, osp.join(layer_dir, f'{view}_name'))


def run_cmd(cmd: list, label: str):
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True)
    if proc.stdout:
        print(proc.stdout.rstrip(), flush=True)
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr.rstrip(), file=sys.stderr, flush=True)
        raise RuntimeError(f"Step '{label}' failed with exit code {proc.returncode}")
    return proc.stdout


def parse_eval_metrics(stdout: str):
    def grab(pat):
        m = re.search(pat, stdout)
        return float(m.group(1)) / 100.0 if m else None
    return {
        'top1': grab(r'top-1:\s+([0-9.]+)%'),
        'top5': grab(r'top-5:\s+([0-9.]+)%'),
        'top10': grab(r'top-10:\s+([0-9.]+)%'),
        'ap': grab(r'AP:\s+([0-9.]+)%'),
    }


def build_b1_split():
    if osp.exists(SPLIT_TMP):
        shutil.rmtree(SPLIT_TMP)
    _, dro_ids_28, _ = load_view(osp.join(FEATS_D2S, '28'), 'dro')
    unique_dro_ids = sorted(torch.unique(dro_ids_28).tolist())
    train_id_set = set(unique_dro_ids[0::2])  # 351 IDs
    test_id_set = set(unique_dro_ids[1::2])   # 350 IDs
    all_dro_id_set = set(unique_dro_ids)
    print(f"[B1 Split] Total unique dro IDs={len(unique_dro_ids)} | train={len(train_id_set)} | unseen_test={len(test_id_set)}", flush=True)

    for layer in ['26', '28']:
        src_dir = osp.join(FEATS_D2S, layer)
        s_feat, s_id, s_name = load_view(src_dir, 'sat')
        d_feat, d_id, d_name = load_view(src_dir, 'dro')

        s_train_idx = [i for i, x in enumerate(s_id.tolist()) if x in train_id_set]
        d_train_idx = [i for i, x in enumerate(d_id.tolist()) if x in train_id_set]
        # Unseen test gallery = 350 unseen matching sat + all 250 distractors (IDs not in all_dro_id_set)
        s_test_idx = [i for i, x in enumerate(s_id.tolist()) if (x in test_id_set) or (x not in all_dro_id_set)]
        d_test_idx = [i for i, x in enumerate(d_id.tolist()) if x in test_id_set]

        tr_dir = osp.join(SPLIT_TMP, 'train', 'dinov3_vith16plus', layer)
        te_dir = osp.join(SPLIT_TMP, 'test', 'dinov3_vith16plus', layer)
        save_view(tr_dir, 'sat', s_feat[s_train_idx], s_id[s_train_idx], [s_name[i] for i in s_train_idx])
        save_view(tr_dir, 'dro', d_feat[d_train_idx], d_id[d_train_idx], [d_name[i] for i in d_train_idx])
        save_view(te_dir, 'sat', s_feat[s_test_idx], s_id[s_test_idx], [s_name[i] for i in s_test_idx])
        save_view(te_dir, 'dro', d_feat[d_test_idx], d_id[d_test_idx], [d_name[i] for i in d_test_idx])
        if layer == '28':
            print(f"  -> Layer 28: train sat={len(s_train_idx)}, dro={len(d_train_idx)} | test sat={len(s_test_idx)}, dro={len(d_test_idx)}", flush=True)


def run_b1(py: str):
    build_b1_split()
    b1_tr_root = osp.join(SPLIT_TMP, 'train', 'dinov3_vith16plus')
    b1_te_root = osp.join(SPLIT_TMP, 'test', 'dinov3_vith16plus')

    with open(osp.join(REPO_ROOT, 'configs', 'base_stream1.yml'), 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['model']['query_num'] = 350
    cfg['train']['data_path'] = osp.join(SPLIT_TMP, 'train')
    cfg['train']['feat'] = 'dinov3_vith16plus/28'
    cfg['train']['batch_size'] = 351
    cfg['train']['epochs'] = 300
    cfg['train']['eval_epoch'] = 50
    cfg['train']['save_epoch'] = 300
    cfg['train']['remove_junk'] = True
    cfg['eval']['data_path'] = osp.join(SPLIT_TMP, 'test')
    cfg['eval']['feat'] = 'dinov3_vith16plus/28'
    cfg_path = osp.join(SPLIT_TMP, 'b1_stream1.yml')
    with open(cfg_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    b1_s1_dir = osp.join(OUT_SELF, 'b1_stream1')
    b1_s2_path = osp.join(OUT_SELF, 'b1_stream2', 'isms_model_26_28.pth')
    os.makedirs(b1_s1_dir, exist_ok=True)
    os.makedirs(osp.dirname(b1_s2_path), exist_ok=True)

    res = {}
    out = run_cmd([py, 'evaluate.py', '--zero_shot', '--mode', 'D2S', '--feat_root', b1_te_root, '--gpu', '0'], 'B1 Zero-Shot D2S')
    res['zero_shot'] = parse_eval_metrics(out)

    run_cmd([py, 'train_stream1.py', cfg_path, '--result_path', OUT_SELF, '--exp_name', 'b1_stream1', '--gpu', '0'], 'B1 Train Stream 1 (300 ep)')
    run_cmd([
        py, 'train_stream2.py',
        '--train_feat_root', b1_tr_root,
        '--test_feat_root', b1_te_root,
        '--layers', '26', '28',
        '--latent_dim', '1280',
        '--epochs', '80',
        '--batch_size', '512',
        '--eval_every', '20',
        '--save_path', b1_s2_path,
        '--gpu', '0',
    ], 'B1 Train Stream 2 ISMS (80 ep)')

    s1_ckpt = osp.join(b1_s1_dir, '300_param.t')
    out = run_cmd([py, 'evaluate.py', '--no_fusion', '--mode', 'D2S', '--feat_root', b1_te_root, '--moe_config', cfg_path, '--moe_weight', s1_ckpt, '--gpu', '0'], 'B1 Eval Stream1-Only')
    res['stream1_only'] = parse_eval_metrics(out)
    out = run_cmd([py, 'evaluate.py', '--isms_only', '--mode', 'D2S', '--feat_root', b1_te_root, '--isms_path', b1_s2_path, '--gpu', '0'], 'B1 Eval ISMS-Only')
    res['isms_only'] = parse_eval_metrics(out)
    out = run_cmd([py, 'evaluate.py', '--mode', 'D2S', '--feat_root', b1_te_root, '--moe_config', cfg_path, '--moe_weight', s1_ckpt, '--isms_path', b1_s2_path, '--gpu', '0'], 'B1 Eval Full Fusion')
    res['fusion'] = parse_eval_metrics(out)

    # Save copy of config & clean temp split
    shutil.copy2(cfg_path, osp.join(b1_s1_dir, 'b1_stream1.yml'))
    shutil.rmtree(SPLIT_TMP, ignore_errors=True)
    return res


def run_b2(py: str):
    with open(osp.join(REPO_ROOT, 'configs', 'base_stream1.yml'), 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['model']['query_num'] = 700
    cfg['train']['data_path'] = './'
    cfg['train']['feat'] = 'feats_test/dinov3_vith16plus/28'
    cfg['train']['batch_size'] = 701
    cfg['train']['epochs'] = 300
    cfg['train']['eval_epoch'] = 50
    cfg['train']['save_epoch'] = 300
    cfg['train']['remove_junk'] = True
    cfg['eval']['data_path'] = ''
    cfg['eval']['feat'] = 'feats_test/dinov3_vith16plus/28'

    b2_s1_dir = osp.join(OUT_SELF, 'b2_stream1')
    b2_s2_path = osp.join(OUT_SELF, 'b2_stream2', 'isms_model_26_28.pth')
    os.makedirs(b2_s1_dir, exist_ok=True)
    os.makedirs(osp.dirname(b2_s2_path), exist_ok=True)
    cfg_path = osp.join(b2_s1_dir, 'b2_stream1.yml')
    with open(cfg_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    res = {}
    run_cmd([py, 'train_stream1.py', cfg_path, '--result_path', OUT_SELF, '--exp_name', 'b2_stream1', '--gpu', '0'], 'B2 Train Stream 1 (300 ep)')
    run_cmd([
        py, 'train_stream2.py',
        '--train_feat_root', FEATS_D2S,
        '--test_feat_root', FEATS_D2S,
        '--layers', '26', '28',
        '--latent_dim', '1280',
        '--epochs', '80',
        '--batch_size', '512',
        '--eval_every', '20',
        '--save_path', b2_s2_path,
        '--gpu', '0',
    ], 'B2 Train Stream 2 ISMS (80 ep)')

    s1_ckpt = osp.join(b2_s1_dir, '300_param.t')
    out = run_cmd([py, 'evaluate.py', '--no_fusion', '--mode', 'D2S', '--feat_root', FEATS_D2S, '--moe_config', cfg_path, '--moe_weight', s1_ckpt, '--gpu', '0'], 'B2 Eval Stream1-Only')
    res['stream1_only'] = parse_eval_metrics(out)
    out = run_cmd([py, 'evaluate.py', '--isms_only', '--mode', 'D2S', '--feat_root', FEATS_D2S, '--isms_path', b2_s2_path, '--gpu', '0'], 'B2 Eval ISMS-Only')
    res['isms_only'] = parse_eval_metrics(out)
    out = run_cmd([py, 'evaluate.py', '--mode', 'D2S', '--feat_root', FEATS_D2S, '--moe_config', cfg_path, '--moe_weight', s1_ckpt, '--isms_path', b2_s2_path, '--gpu', '0'], 'B2 Eval Full Fusion')
    res['fusion'] = parse_eval_metrics(out)
    return res


def main():
    os.makedirs(OUT_SELF, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    py = sys.executable

    summary = {}
    summary['B1_disjoint_351_350'] = run_b1(py)
    summary['B2_full_701_transductive'] = run_b2(py)

    # Copy metrics JSON files into results/
    for src, dst_name in [
        (osp.join(OUT_SELF, 'b1_stream1', 'metrics_stream1.json'), 'b1_metrics_stream1.json'),
        (osp.join(OUT_SELF, 'b1_stream2', 'metrics_stream2.json'), 'b1_metrics_stream2.json'),
        (osp.join(OUT_SELF, 'b2_stream1', 'metrics_stream1.json'), 'b2_metrics_stream1.json'),
        (osp.join(OUT_SELF, 'b2_stream2', 'metrics_stream2.json'), 'b2_metrics_stream2.json'),
    ]:
        if osp.exists(src):
            shutil.copy2(src, osp.join(RESULTS_DIR, dst_name))

    summary_path = osp.join(RESULTS_DIR, 'real_u1652_d2s_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print("\n=== REAL U1652 EXPERIMENTS SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
