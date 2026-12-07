"""Xuất 2 hình minh họa chủ lực cho README.md:
1. Biểu đồ cột tổng kết Baseline vs Fine-tuned (từ cub_summary.json & dfi_summary.json).
2. Lưới ảnh Query + Top-5 gồm 3 ca đúng & 2 ca sai (từ artifacts do build_index.py tạo).

Ví dụ:
    python make_visuals.py --cub_summary cub_summary.json --dfi_summary dfi_summary.json
    python make_visuals.py --index_dir artifacts/cub --image_root CUB_200_2011 \
        --grid_out docs/assets/cub_top5_examples.png
"""

import argparse
import json
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps


def plot_benchmark(cub_path: Path, dfi_path: Path, out_path: Path) -> None:
    """Vẽ biểu đồ cột so sánh Baseline vs Fine-tuned (R@1 & mAP@R) trên cả 2 bộ dữ liệu."""
    cub = json.loads(cub_path.read_text(encoding="utf-8"))
    dfi = json.loads(dfi_path.read_text(encoding="utf-8"))

    panels = [
        (
            "CUB-200-2011 (100 Unseen Species)",
            [
                ("R50\nBaseline", cub["baseline"]["resnet50"]),
                ("R50 + PA\nFinal", cub["r50_pa_final"]["test"]),
                ("DINOv2-S\nBaseline", cub["baseline_dino_322"]["vit_small_patch14_dinov2.lvd142m"]),
                ("DINOv2-S + PA\nFinal", cub["dino_pa_final"]["test"]),
            ],
        ),
        (
            "DeepFashion-InShop (3,985 Unseen SKUs)",
            [
                ("R50\nBaseline", dfi["baseline_inshop_r50_rect"]["resnet50"]),
                ("R50 + PA\nFinal", dfi["inshop_r50_pa_416x288_final_ab"]["test"]),
                ("DINOv2-S\nBaseline", dfi["baseline_inshop_dino_rect"]["vit_small_patch14_dinov2.lvd142m"]),
                ("DINOv2-S + PA\nFinal", dfi["inshop_dino_pa_rect_final"]["test"]),
            ],
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, (title, entries) in zip(axes, panels):
        x = np.arange(len(entries))
        for offset, key, label, color in [(-0.18, "R@1", "Recall@1 (%)", "#2563eb"), (0.18, "mAP@R", "mAP@R (%)", "#f59e0b")]:
            vals = [e[1][key] for e in entries]
            bars = ax.bar(x + offset, vals, width=0.35, label=label, color=color, edgecolor="white")
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set(title=title, xticks=x, xticklabels=[e[0] for e in entries], ylim=(0, 105))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Score (%)", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved chart -> {out_path}")


def _load_pad(path: Path, box: tuple[int, int]) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.pad(im.convert("RGB"), box, method=Image.Resampling.BICUBIC, color=(248, 250, 252))


def _pick_distinct(cands: list[int], labels: np.ndarray, n: int, rng) -> list[int]:
    """Chọn n ảnh thuộc các lớp khác nhau để lưới ví dụ đa dạng."""
    picked, seen = [], set()
    for i in rng.permutation(cands).tolist():
        if int(labels[i]) not in seen:
            picked.append(i)
            seen.add(int(labels[i]))
            if len(picked) == n:
                break
    return picked


def plot_top5_grid(index_dir: Path, image_root: Path | None, out_path: Path, n_ok: int, n_err: int, seed: int) -> None:
    """Vẽ lưới ảnh Query + Top-5 (viền xanh = đúng lớp, viền đỏ = nhầm lớp)."""
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    ds, root = meta["dataset"], image_root or Path(meta["image_root"])
    index = faiss.read_index(str(index_dir / "index.faiss"))
    g_items = meta["gallery"]
    g_lbls = np.array([x["label"] for x in g_items])

    exclude_self = not (ds == "inshop" and (index_dir / "query_feats.npy").exists())
    q_feats = np.load(index_dir / ("gallery_feats.npy" if exclude_self else "query_feats.npy"))
    q_items = g_items if exclude_self else json.loads((index_dir / "query_meta.json").read_text(encoding="utf-8"))
    q_lbls = np.array([x["label"] for x in q_items])

    scores, ids = index.search(q_feats, 6 if exclude_self else 5)

    def top5(qi: int):
        pairs = [(int(i), float(s)) for i, s in zip(ids[qi], scores[qi]) if not (exclude_self and i == qi)]
        return pairs[:5]

    good, hard_err, any_err = [], [], []
    for qi in range(len(q_items)):
        p = top5(qi)
        hits = [g_lbls[i] == q_lbls[qi] for i, _ in p]
        if hits[0] and sum(hits) >= (4 if ds == "cub" else 2):
            good.append(qi)
        elif not hits[0]:
            (hard_err if p[0][1] >= 0.55 else any_err).append(qi)

    rng = np.random.default_rng(seed)
    rows = _pick_distinct(good, q_lbls, n_ok, rng) + _pick_distinct(hard_err or any_err, q_lbls, n_err, rng)

    box = (220, 310) if ds == "inshop" else (240, 240)
    row_h = 3.0 if ds == "inshop" else 2.5
    fig, axes = plt.subplots(len(rows), 6, figsize=(13.5, row_h * len(rows) + 0.6))
    axes = np.atleast_2d(axes)

    for r, qi in enumerate(rows):
        q = q_items[qi]
        ax_q = axes[r, 0]
        ax_q.imshow(_load_pad(root / q["rel_path"], box))
        ax_q.set_title(f"Query\n{q['label_name'][:20]}", fontsize=8.5, fontweight="bold", color="#1e3a8a")
        for sp in ax_q.spines.values():
            sp.set(edgecolor="#2563eb", linewidth=3)
        ax_q.set(xticks=[], yticks=[])

        for c, (gi, sc) in enumerate(top5(qi), start=1):
            g = g_items[gi]
            ok = g_lbls[gi] == q_lbls[qi]
            ax = axes[r, c]
            ax.imshow(_load_pad(root / g["rel_path"], box))
            ax.set_title(f"#{c} ({sc:.2f})\n{g['label_name'][:20]}", fontsize=8, color="#14532d" if ok else "#7f1d1d")
            for sp in ax.spines.values():
                sp.set(edgecolor="#16a34a" if ok else "#dc2626", linewidth=3)
            ax.set(xticks=[], yticks=[])

    fig.suptitle(f"{ds.upper()} — Top-5 Retrieval (Green = Match, Red = Mismatch)", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved grid ({len(rows)} rows) -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Xuất biểu đồ tổng kết và lưới ảnh Top-5.")
    ap.add_argument("--cub_summary", type=Path)
    ap.add_argument("--dfi_summary", type=Path)
    ap.add_argument("--chart_out", type=Path, default=Path("docs/assets/benchmark_summary.png"))
    ap.add_argument("--index_dir", type=Path)
    ap.add_argument("--image_root", type=Path)
    ap.add_argument("--grid_out", type=Path, default=Path("docs/assets/top5_examples.png"))
    ap.add_argument("--n_correct", type=int, default=3)
    ap.add_argument("--n_wrong", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.cub_summary and a.dfi_summary:
        plot_benchmark(a.cub_summary, a.dfi_summary, a.chart_out)
    if a.index_dir:
        plot_top5_grid(a.index_dir, a.image_root, a.grid_out, a.n_correct, a.n_wrong, a.seed)


if __name__ == "__main__":
    main()