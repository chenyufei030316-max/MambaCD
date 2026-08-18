import argparse
import csv
import os
import sys
import time

sys.path.append('/ssd4Tb/chenyf')

import cv2
import numpy as np
import torch

from MambaCD.changedetection.configs.config import get_config
from MambaCD.changedetection.models.ChangeMambaBCD import ChangeMambaBCD
from MambaCD.changedetection.datasets.imutils import normalize_img


def build_model(cfg_path, device):
    args = argparse.Namespace(cfg=cfg_path, opts=None)
    config = get_config(args)
    model = ChangeMambaBCD(
        pretrained=None,
        patch_size=config.MODEL.VSSM.PATCH_SIZE,
        in_chans=config.MODEL.VSSM.IN_CHANS,
        num_classes=config.MODEL.NUM_CLASSES,
        depths=config.MODEL.VSSM.DEPTHS,
        dims=config.MODEL.VSSM.EMBED_DIM,
        ssm_d_state=config.MODEL.VSSM.SSM_D_STATE,
        ssm_ratio=config.MODEL.VSSM.SSM_RATIO,
        ssm_rank_ratio=config.MODEL.VSSM.SSM_RANK_RATIO,
        ssm_dt_rank=("auto" if config.MODEL.VSSM.SSM_DT_RANK == "auto" else int(config.MODEL.VSSM.SSM_DT_RANK)),
        ssm_act_layer=config.MODEL.VSSM.SSM_ACT_LAYER,
        ssm_conv=config.MODEL.VSSM.SSM_CONV,
        ssm_conv_bias=config.MODEL.VSSM.SSM_CONV_BIAS,
        ssm_drop_rate=config.MODEL.VSSM.SSM_DROP_RATE,
        ssm_init=config.MODEL.VSSM.SSM_INIT,
        forward_type=config.MODEL.VSSM.SSM_FORWARDTYPE,
        mlp_ratio=config.MODEL.VSSM.MLP_RATIO,
        mlp_act_layer=config.MODEL.VSSM.MLP_ACT_LAYER,
        mlp_drop_rate=config.MODEL.VSSM.MLP_DROP_RATE,
        drop_path_rate=config.MODEL.DROP_PATH_RATE,
        patch_norm=config.MODEL.VSSM.PATCH_NORM,
        norm_layer=config.MODEL.VSSM.NORM_LAYER,
        downsample_version=config.MODEL.VSSM.DOWNSAMPLE,
        patchembed_version=config.MODEL.VSSM.PATCHEMBED,
        gmlp=config.MODEL.VSSM.GMLP,
        use_checkpoint=config.TRAIN.USE_CHECKPOINT,
    )
    model = model.to(device)
    return model


def load_checkpoint(model, ckpt_path, device):
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()


def preprocess_pair(a_path, b_path, img_size, mean, std, device):
    a_img = cv2.imread(a_path)
    b_img = cv2.imread(b_path)
    a_img = cv2.cvtColor(a_img, cv2.COLOR_BGR2RGB)
    b_img = cv2.cvtColor(b_img, cv2.COLOR_BGR2RGB)
    a_img = cv2.resize(a_img, (img_size, img_size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    b_img = cv2.resize(b_img, (img_size, img_size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    a_img = normalize_img(a_img, mean=mean, std=std)
    b_img = normalize_img(b_img, mean=mean, std=std)
    a_img = np.transpose(a_img, (2, 0, 1))
    b_img = np.transpose(b_img, (2, 0, 1))
    a_t = torch.from_numpy(a_img).unsqueeze(0).float().to(device)
    b_t = torch.from_numpy(b_img).unsqueeze(0).float().to(device)
    return a_t, b_t


def run_inference(model, a_path, b_path, img_size, mean, std, device):
    a_t, b_t = preprocess_pair(a_path, b_path, img_size, mean, std, device)
    with torch.no_grad():
        output = model(a_t, b_t)
        probs = torch.softmax(output, dim=1)[0, 1]
        pred = torch.argmax(output, dim=1)
    changed_pixels = int((pred > 0).sum().item())
    total_pixels = int(pred.numel())
    max_prob = float(probs.max().item())
    mean_prob = float(probs.mean().item())
    return changed_pixels, total_pixels, max_prob, mean_prob


def list_pairs(root, label):
    a_dir = os.path.join(root, 'A')
    b_dir = os.path.join(root, 'B')
    pairs = []
    for fn in sorted(os.listdir(a_dir)):
        a_path = os.path.join(a_dir, fn)
        b_fn = fn.replace('_2019_', '_2024_')
        b_path = os.path.join(b_dir, b_fn)
        if os.path.isfile(a_path) and os.path.isfile(b_path):
            pairs.append((fn, a_path, b_path, label))
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cfg')
    parser.add_argument('checkpoint')
    parser.add_argument('--norm-mean', required=True, help='comma-separated mean, e.g. "118.03,112.55,82.12"')
    parser.add_argument('--norm-std', required=True, help='comma-separated std')
    parser.add_argument('--img-size', type=int, default=256)
    parser.add_argument('--test-root', default='/ssd4Tb/chenyf/Test/RGB')
    parser.add_argument('--out-csv', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()

    mean = [float(x) for x in args.norm_mean.split(',')]
    std = [float(x) for x in args.norm_std.split(',')]

    model = build_model(args.cfg, args.device)
    load_checkpoint(model, args.checkpoint, args.device)

    tp_pairs = list_pairs(os.path.join(args.test_root, 'positive'), 1)
    tn_pairs = list_pairs(os.path.join(args.test_root, 'negative'), 0)
    if args.limit:
        half = args.limit // 2
        tp_pairs = tp_pairs[:half]
        tn_pairs = tn_pairs[:half]
    pairs = tp_pairs + tn_pairs
    print(f'total pairs: {len(pairs)} (TP={len(tp_pairs)}, TN={len(tn_pairs)})')

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    t0 = time.time()
    with open(args.out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'true_label', 'changed_pixels', 'total_pixels', 'pred_label', 'max_prob', 'mean_prob'])
        for i, (fn, a_path, b_path, true_label) in enumerate(pairs):
            changed_pixels, total_pixels, max_prob, mean_prob = run_inference(
                model, a_path, b_path, args.img_size, mean, std, args.device)
            pred_label = 1 if changed_pixels > 0 else 0
            writer.writerow([fn, true_label, changed_pixels, total_pixels, pred_label, max_prob, mean_prob])
            if (i + 1) % 200 == 0:
                f.flush()
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (len(pairs) - i - 1) / rate
                print(f'{i+1}/{len(pairs)} done, {rate:.2f} img/s, eta {eta/60:.1f} min')
    print('DONE', args.out_csv)


if __name__ == '__main__':
    main()
