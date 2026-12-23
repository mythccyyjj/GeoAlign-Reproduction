"""
Re-run Protocol B2 (preserving B1 91.72% checkpoints) and run ALL real
University-1652 S2D + cross-check evaluations on RTX 5070.
"""

import json
import os
import os.path as osp
import re
import shutil
import subprocess
import sys

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
FEATS_D2S = osp.join(REPO_ROOT, 'feats_test', 'dinov3_vith16plus')
FEATS_S2D = osp.join(REPO_ROOT, 'feats_test_s2d', 'dinov3_vith16plus')
OUT_OFF = osp.join(REPO_ROOT, 'outputs_official')
OUT_SELF = osp.join(REPO_ROOT, 'outputs_self_trained')
RESULTS_DIR = osp.join(REPO_ROOT, 'results')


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


def parse_eval(stdout: str):
    def grab(pat):
        m = re.search(pat, stdout)
        return float(m.group(1)) / 100.0 if m else None
    return {
        'top1': grab(r'top-1:\s+([0-9.]+)%'),
        'top5': grab(r'top-5:\s+([0-9.]+)%'),
        'top10': grab(r'top-10:\s+([0-9.]+)%'),
        'ap': grab(r'AP:\s+([0-9.]+)%'),
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    py = sys.executable

    b2_cfg = osp.join(OUT_SELF, 'b2_stream1', 'b2_stream1.yml')
    b2_s1 = osp.join(OUT_SELF, 'b2_stream1', '300_param.t')
    b2_s2 = osp.join(OUT_SELF, 'b2_stream2', 'isms_model_26_28.pth')
    b1_cfg = osp.join(OUT_SELF, 'b1_stream1', 'b1_stream1.yml')
    b1_s1 = osp.join(OUT_SELF, 'b1_stream1', '300_param.t')
    b1_s2 = osp.join(OUT_SELF, 'b1_stream2', 'isms_model_26_28.pth')
    off_s1 = osp.join(OUT_OFF, 'base_stream1', '300_param.t')
    off_s2 = osp.join(OUT_OFF, 'base_stream2', 'isms_model_26_28.pth')
    base_cfg = osp.join(REPO_ROOT, 'configs', 'base_stream1.yml')

    # 1. Re-run B2 Stream 1 (300 ep) & Stream 2 (40 ep, lr=5e-4)
    run_cmd([py, 'train_stream1.py', b2_cfg, '--result_path', OUT_SELF, '--exp_name', 'b2_stream1', '--gpu', '0'], 'B2v2 Train Stream 1 (300 ep)')
    run_cmd([
        py, 'train_stream2.py',
        '--train_feat_root', FEATS_D2S,
        '--test_feat_root', FEATS_D2S,
        '--layers', '26', '28',
        '--latent_dim', '1280',
        '--epochs', '40',
        '--lr', '5e-4',
        '--batch_size', '512',
        '--eval_every', '10',
        '--save_path', b2_s2,
        '--gpu', '0',
    ], 'B2v2 Train Stream 2 ISMS (40 ep, lr=5e-4)')

    # 2. Evaluate B2 on real D2S & update summary (preserving B1)
    d2s_summary_path = osp.join(RESULTS_DIR, 'real_u1652_d2s_summary.json')
    if osp.exists(d2s_summary_path):
        with open(d2s_summary_path, 'r', encoding='utf-8') as f:
            d2s_summary = json.load(f)
    else:
        d2s_summary = {}

    d2s_summary['official_full_d2s'] = {
        'zero_shot': {'top1': 0.2839, 'top5': 0.4806, 'top10': 0.5693, 'ap': 0.3797},
        'stream1_only': {'top1': 0.8275, 'top5': 0.9740, 'top10': 0.9879, 'ap': 0.8926},
        'isms_only': {'top1': 0.8314, 'top5': 0.9626, 'top10': 0.9768, 'ap': 0.8900},
        'fusion': {'top1': 0.8810, 'top5': 0.9865, 'top10': 0.9937, 'ap': 0.9287},
    }

    b2_d2s = {}
    b2_d2s['stream1_only'] = parse_eval(run_cmd([py, 'evaluate.py', '--no_fusion', '--mode', 'D2S', '--feat_root', FEATS_D2S, '--moe_config', b2_cfg, '--moe_weight', b2_s1, '--gpu', '0'], 'B2v2 D2S Stream1-Only'))
    b2_d2s['isms_only'] = parse_eval(run_cmd([py, 'evaluate.py', '--isms_only', '--mode', 'D2S', '--feat_root', FEATS_D2S, '--isms_path', b2_s2, '--gpu', '0'], 'B2v2 D2S ISMS-Only'))
    b2_d2s['fusion'] = parse_eval(run_cmd([py, 'evaluate.py', '--mode', 'D2S', '--feat_root', FEATS_D2S, '--moe_config', b2_cfg, '--moe_weight', b2_s1, '--isms_path', b2_s2, '--gpu', '0'], 'B2v2 D2S Full Fusion'))
    d2s_summary['B2_full_701_transductive'] = b2_d2s

    # Cross-eval B1 (351-scene trained) on FULL 701-scene D2S
    b1_full_d2s = {}
    b1_full_d2s['stream1_only'] = parse_eval(run_cmd([py, 'evaluate.py', '--no_fusion', '--mode', 'D2S', '--feat_root', FEATS_D2S, '--moe_config', b1_cfg, '--moe_weight', b1_s1, '--gpu', '0'], 'B1->Full D2S Stream1-Only'))
    b1_full_d2s['isms_only'] = parse_eval(run_cmd([py, 'evaluate.py', '--isms_only', '--mode', 'D2S', '--feat_root', FEATS_D2S, '--isms_path', b1_s2, '--gpu', '0'], 'B1->Full D2S ISMS-Only'))
    b1_full_d2s['fusion'] = parse_eval(run_cmd([py, 'evaluate.py', '--mode', 'D2S', '--feat_root', FEATS_D2S, '--moe_config', b1_cfg, '--moe_weight', b1_s1, '--isms_path', b1_s2, '--gpu', '0'], 'B1->Full D2S Full Fusion'))
    d2s_summary['B1_applied_to_full_d2s'] = b1_full_d2s

    with open(d2s_summary_path, 'w', encoding='utf-8') as f:
        json.dump(d2s_summary, f, indent=2)

    shutil.copy2(osp.join(OUT_SELF, 'b2_stream1', 'metrics_stream1.json'), osp.join(RESULTS_DIR, 'b2_metrics_stream1.json'))
    shutil.copy2(osp.join(OUT_SELF, 'b2_stream2', 'metrics_stream2.json'), osp.join(RESULTS_DIR, 'b2_metrics_stream2.json'))

    # 3. ALL real S2D evaluations (Zero-Shot, Official, B2, B1)
    s2d_summary = {'official': {}, 'B2_self_trained': {}, 'B1_self_trained': {}}
    zs_s2d = parse_eval(run_cmd([py, 'evaluate.py', '--zero_shot', '--mode', 'S2D', '--feat_root', FEATS_S2D, '--gpu', '0'], 'S2D Zero-Shot'))
    s2d_summary['zero_shot'] = zs_s2d

    s2d_summary['official']['stream1_only'] = parse_eval(run_cmd([py, 'evaluate.py', '--no_fusion', '--mode', 'S2D', '--feat_root', FEATS_S2D, '--moe_config', base_cfg, '--moe_weight', off_s1, '--gpu', '0'], 'Official S2D Stream1-Only'))
    s2d_summary['official']['isms_only'] = parse_eval(run_cmd([py, 'evaluate.py', '--isms_only', '--mode', 'S2D', '--feat_root', FEATS_S2D, '--isms_path', off_s2, '--gpu', '0'], 'Official S2D ISMS-Only'))
    s2d_summary['official']['fusion'] = parse_eval(run_cmd([py, 'evaluate.py', '--mode', 'S2D', '--feat_root', FEATS_S2D, '--moe_config', base_cfg, '--moe_weight', off_s1, '--isms_path', off_s2, '--gpu', '0'], 'Official S2D Full Fusion'))

    s2d_summary['B2_self_trained']['stream1_only'] = parse_eval(run_cmd([py, 'evaluate.py', '--no_fusion', '--mode', 'S2D', '--feat_root', FEATS_S2D, '--moe_config', b2_cfg, '--moe_weight', b2_s1, '--gpu', '0'], 'B2 S2D Stream1-Only'))
    s2d_summary['B2_self_trained']['isms_only'] = parse_eval(run_cmd([py, 'evaluate.py', '--isms_only', '--mode', 'S2D', '--feat_root', FEATS_S2D, '--isms_path', b2_s2, '--gpu', '0'], 'B2 S2D ISMS-Only'))
    s2d_summary['B2_self_trained']['fusion'] = parse_eval(run_cmd([py, 'evaluate.py', '--mode', 'S2D', '--feat_root', FEATS_S2D, '--moe_config', b2_cfg, '--moe_weight', b2_s1, '--isms_path', b2_s2, '--gpu', '0'], 'B2 S2D Full Fusion'))

    s2d_summary['B1_self_trained']['stream1_only'] = parse_eval(run_cmd([py, 'evaluate.py', '--no_fusion', '--mode', 'S2D', '--feat_root', FEATS_S2D, '--moe_config', b1_cfg, '--moe_weight', b1_s1, '--gpu', '0'], 'B1 S2D Stream1-Only'))
    s2d_summary['B1_self_trained']['isms_only'] = parse_eval(run_cmd([py, 'evaluate.py', '--isms_only', '--mode', 'S2D', '--feat_root', FEATS_S2D, '--isms_path', b1_s2, '--gpu', '0'], 'B1 S2D ISMS-Only'))
    s2d_summary['B1_self_trained']['fusion'] = parse_eval(run_cmd([py, 'evaluate.py', '--mode', 'S2D', '--feat_root', FEATS_S2D, '--moe_config', b1_cfg, '--moe_weight', b1_s1, '--isms_path', b1_s2, '--gpu', '0'], 'B1 S2D Full Fusion'))

    s2d_summary_path = osp.join(RESULTS_DIR, 'real_u1652_s2d_summary.json')
    with open(s2d_summary_path, 'w', encoding='utf-8') as f:
        json.dump(s2d_summary, f, indent=2)

    print("\n=== D2S SUMMARY ===", flush=True)
    print(json.dumps(d2s_summary, indent=2), flush=True)
    print("\n=== S2D SUMMARY ===", flush=True)
    print(json.dumps(s2d_summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
