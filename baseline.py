"""Baseline: embedding pretrained, KHÔNG fine-tune.

Ví dụ:
  # CUB-200-2011 (như cũ)
  python baseline.py --root /path/to/CUB_200_2011

  # DeepFashion-InShop (ResNet-50 ở size 320, DINOv2-S ở size 322)
  python baseline.py --dataset inshop \
      --root /kaggle/input/.../deepfashion-inshop-clothes-retrieval \
      --partition_file /kaggle/input/.../list_eval_partition.txt \
      --backbones resnet50 --size 320 --out /kaggle/working/results/baseline_inshop_r50.json

  python baseline.py --dataset inshop \
      --root /kaggle/input/.../deepfashion-inshop-clothes-retrieval \
      --partition_file /kaggle/input/.../list_eval_partition.txt \
      --backbones dinov2_vits14 --size 322 --out /kaggle/working/results/baseline_inshop_dino.json
"""
import argparse
import json
from pathlib import Path

import torch

from data import CUBDataset, InShopDataset, build_transform, make_test_loader
from evaluate import evaluate, evaluate_inshop
from models import Embedder

BACKBONES = {
    "resnet50": "resnet50",
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cub", "inshop"], default="cub")
    ap.add_argument("--root", required=True)
    ap.add_argument("--partition_file", default=None,
                    help="đường dẫn file list_eval_partition.txt (dùng khi --dataset inshop)")
    ap.add_argument("--backbones", nargs="+",
                    default=["resnet50", "vit_small_patch14_dinov2.lvd142m"])
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--size_w", type=int, default=None,
                    help="chiều rộng ảnh nếu dùng khung chữ nhật (H=--size, W=--size_w); None = ảnh vuông")
    ap.add_argument("--test_resize", choices=["crop", "full", "pad"], default="crop")
    ap.add_argument("--out", default="results/baseline.json")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = (a.size, a.size_w) if (a.size_w and a.size_w != a.size) else a.size
    tf = build_transform(False, img_size, test_resize=a.test_resize)

    if a.dataset == "cub":
        ds = CUBDataset(a.root, "test", tf)
        print(f"[cub] test: {len(ds)} ảnh, {len(set(ds.labels))} lớp | device: {device}")
        loader = make_test_loader(ds, a.bs, a.workers)
        q_loader = g_loader = None
    else:
        q_ds = InShopDataset(a.root, "query", partition_file=a.partition_file, transform=tf)
        g_ds = InShopDataset(a.root, "gallery", partition_file=a.partition_file, transform=tf)
        print(f"[inshop] query: {len(q_ds)} ảnh ({len(set(q_ds.labels))} lớp) | "
              f"gallery: {len(g_ds)} ảnh ({len(set(g_ds.labels))} lớp) | device: {device}")
        loader = None
        q_loader = make_test_loader(q_ds, a.bs, a.workers)
        g_loader = make_test_loader(g_ds, a.bs, a.workers)

    results = {}
    for name in a.backbones:
        timm_name = BACKBONES.get(name, name)
        model = Embedder(timm_name, dim=None, pretrained=True, img_size=img_size).to(device)
        if a.dataset == "cub":
            r = evaluate(model, loader, device)
        else:
            r = evaluate_inshop(model, q_loader, g_loader, device)
        results[timm_name] = r
        print(timm_name, {k: round(v, 2) for k, v in r.items()})
        del model
        torch.cuda.empty_cache()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))
    print("saved ->", a.out)


if __name__ == "__main__":
    main()