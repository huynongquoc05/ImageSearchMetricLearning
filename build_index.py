"""Dựng FAISS IndexFlatIP và đo tốc độ suy luận bằng cách tái sử dụng pipeline sẵn có.

CUB (local):
    python build_index.py --dataset cub --ckpt Cub_DS_results/checkpoints/dino_pa_final.pt \
        --root CUB_200_2011 --out_dir artifacts/cub

DeepFashion-InShop (Kaggle):
    python build_index.py --dataset inshop --ckpt <path>/inshop_dino_pa_rect_final.pt \
        --root <path>/img_highres --partition_file <path>/list_eval_partition.txt \
        --out_dir /kaggle/working/artifacts/inshop
"""

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import torch

from data import CUBDataset, InShopDataset, build_transform, make_test_loader
from evaluate import extract
from models import Embedder


def load_model(ckpt_path: Path, device: torch.device):
    """Nạp Embedder đúng cấu hình đã lưu trong checkpoint .pt."""
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")

    cfg = ckpt.get("args", {})
    cfg = vars(cfg) if hasattr(cfg, "__dict__") else dict(cfg)
    size, size_w = int(cfg.get("size", 224)), cfg.get("size_w")
    img_size = (size, int(size_w)) if size_w else size

    bb = cfg.get("backbone_timm") or cfg["backbone"]
    extra = {"pool": cfg["pool"]} if cfg.get("pool") else {}
    model = Embedder(bb, dim=cfg.get("dim"), pretrained=False, img_size=img_size, **extra)

    sd = {k.removeprefix("module."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval(), cfg, img_size


def pack_items(ds, root: Path, dataset: str) -> list[dict]:
    """Chuyển danh sách đường dẫn/nhãn của Dataset thành metadata nhẹ cho FAISS và UI."""
    root_abs = root.resolve()
    items = []
    for p, y in zip(ds.paths, ds.labels):
        p = Path(p)
        rel = p.resolve().relative_to(root_abs).as_posix()
        name = (
            p.parent.name.split(".", 1)[-1].replace("_", " ")
            if dataset == "cub"
            else f"{p.parts[-3]}/{p.parts[-2]}"
        )
        items.append({"rel_path": rel, "label": int(y), "label_name": name})
    return items


@torch.inference_mode()
def bench_latency(model, index: faiss.Index, q_feats: np.ndarray, img_size) -> dict:
    """Đo tốc độ encode 1 ảnh trên CPU và tốc độ truy vấn FAISS IndexFlatIP."""
    h, w = img_size if isinstance(img_size, tuple) else (img_size, img_size)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, h, w)

    for _ in range(3):
        model_cpu(dummy)
    t0 = time.perf_counter()
    for _ in range(15):
        model_cpu(dummy)
    cpu_encode_ms = ((time.perf_counter() - t0) / 15) * 1000

    n_q = min(500, len(q_feats))
    for i in range(10):
        index.search(q_feats[i : i + 1], 10)
    t0 = time.perf_counter()
    for i in range(n_q):
        index.search(q_feats[i : i + 1], 10)
    faiss_query_ms = ((time.perf_counter() - t0) / n_q) * 1000

    return {"cpu_encode_ms": round(cpu_encode_ms, 2), "faiss_query_ms": round(faiss_query_ms, 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Dựng FAISS IndexFlatIP cho CUB / DeepFashion-InShop.")
    ap.add_argument("--dataset", choices=["cub", "inshop"], required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--partition_file", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    if a.dataset == "inshop" and a.partition_file is None:
        ap.error("Cần truyền --partition_file khi dùng --dataset inshop.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, img_size = load_model(a.ckpt, device)
    tf = build_transform(False, img_size, test_resize=cfg.get("test_resize") or "crop")

    if a.dataset == "cub":
        gal_ds = CUBDataset(a.root, "test", tf)
        q_ds = None
    else:
        q_ds = InShopDataset(a.root, "query", transform=tf, partition_file=a.partition_file)
        gal_ds = InShopDataset(a.root, "gallery", transform=tf, partition_file=a.partition_file)

    # Trích đặc trưng L2-normalized bằng hàm extract() sẵn có của evaluate.py
    g_feats, g_lbls = extract(model, make_test_loader(gal_ds, a.bs, a.workers), device)
    g_np = np.ascontiguousarray(g_feats.numpy(), dtype=np.float32)

    index = faiss.IndexFlatIP(g_np.shape[1])
    index.add(g_np)

    # Kiểm tra nhanh R@1 trên FAISS để chắc chắn không lệch cấu hình
    if q_ds is not None:
        q_feats, q_lbls = extract(model, make_test_loader(q_ds, a.bs, a.workers), device)
        q_np = np.ascontiguousarray(q_feats.numpy(), dtype=np.float32)
        _, idx = index.search(q_np, 1)
        r1 = float((g_lbls.numpy()[idx[:, 0]] == q_lbls.numpy()).mean() * 100)
    else:
        q_np = g_np
        _, idx = index.search(q_np, 2)
        top1 = np.where(idx[:, 0] == np.arange(len(q_np)), idx[:, 1], idx[:, 0])
        r1 = float((g_lbls.numpy()[top1] == g_lbls.numpy()).mean() * 100)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = a.out_dir / "index.faiss"
    faiss.write_index(index, str(idx_path))
    np.save(a.out_dir / "gallery_feats.npy", g_np)

    if q_ds is not None:
        np.save(a.out_dir / "query_feats.npy", q_np)
        (a.out_dir / "query_meta.json").write_text(
            json.dumps(pack_items(q_ds, a.root, a.dataset), ensure_ascii=False), encoding="utf-8"
        )

    bench = bench_latency(model, index, q_np, img_size)
    bench["index_size_mb"] = round(idx_path.stat().st_size / 1024**2, 2)

    meta = {
        "dataset": a.dataset,
        "ckpt_name": a.ckpt.name,
        "image_root": str(a.root),
        "img_size": img_size,
        "test_resize": cfg.get("test_resize") or "crop",
        "faiss_sanity_r1": round(r1, 2),
        "benchmark": bench,
        "gallery": pack_items(gal_ds, a.root, a.dataset),
    }
    (a.out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{a.dataset.upper()}] gallery={len(gal_ds)} | R@1={r1:.2f}% | bench={bench}")


if __name__ == "__main__":
    main()