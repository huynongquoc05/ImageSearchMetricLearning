"""Giao diện Gradio tìm kiếm ảnh bằng FAISS + DINOv2-Small (chạy Local & Kaggle).

Tái sử dụng trực tiếp `load_model` (build_index.py) và `build_transform` (data.py).
Tự động phát hiện và bật tab CUB-200 / DeepFashion-InShop theo các artifact sẵn có.

Local (CUB):
    python app.py

Kaggle (DeepFashion hoặc cả 2 bộ, mở qua Cloudflare Tunnel cổng 7860):
    python app.py \
        --inshop_ckpt <path>/inshop_dino_pa_rect_final.pt \
        --inshop_index /kaggle/working/artifacts/inshop \
        --inshop_root /kaggle/input/datasets/hserdaraltan/deepfashion-inshop-clothes-retrieval/img_highres
"""

import argparse
import json
import time
from pathlib import Path

import faiss
import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from build_index import load_model
from data import build_transform


class SearchEngine:
    """Bọc gọn Embedder + FAISS IndexFlatIP + metadata cho một miền dữ liệu."""

    def __init__(
        self,
        ckpt_path: Path,
        index_dir: Path,
        image_root: Path | None,
        device: torch.device,
        n_examples: int = 5,
    ):
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        self.dataset = meta["dataset"]
        self.root = (image_root or Path(meta["image_root"])).resolve()
        self.gallery = meta["gallery"]
        self.index = faiss.read_index(str(index_dir / "index.faiss"))
        self.ckpt_name = ckpt_path.name
        self.r1 = meta.get("faiss_sanity_r1")
        self.device = device

        # Tái sử dụng đúng hàm nạp model và transform đã dùng lúc build index
        self.model, cfg, img_size = load_model(ckpt_path, device)
        test_resize = meta.get("test_resize") or cfg.get("test_resize") or "crop"
        self.tf = build_transform(False, img_size, test_resize=test_resize)
        self.examples = self._pick_examples(index_dir, n_examples)

    def _pick_examples(self, index_dir: Path, n: int) -> list[str]:
        """Chọn sẵn n ảnh ví dụ đại diện thuộc các lớp khác nhau cho gr.Examples."""
        q_meta = index_dir / "query_meta.json"
        pool = json.loads(q_meta.read_text(encoding="utf-8")) if q_meta.exists() else self.gallery
        if self.dataset == "inshop":
            # Ưu tiên ảnh chính diện (front) để ảnh mẫu rõ ràng, đẹp mắt
            fronts = [x for x in pool if "front" in x["rel_path"].lower()]
            pool = fronts or pool

        picked, seen = [], set()
        step = max(1, len(pool) // max(n * 4, 1))
        for item in pool[::step] + pool:
            if item["label"] in seen:
                continue
            p = (self.root / item["rel_path"]).resolve()
            if p.exists():
                picked.append(str(p))
                seen.add(item["label"])
                if len(picked) == n:
                    break
        return picked

    @torch.inference_mode()
    def search(self, img: Image.Image | None, top_k: int = 5, exclude_exact: bool = False):
        """Mã hóa ảnh truy vấn, tìm Top-K qua FAISS và đo độ trễ thực tế (ms)."""
        if img is None:
            return [], "Chọn một ảnh ví dụ bên dưới hoặc tải ảnh lên để tìm kiếm."

        t0 = time.perf_counter()
        x = self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        feat = F.normalize(self.model(x).float(), dim=1)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        q_vec = np.ascontiguousarray(feat.cpu().numpy(), dtype=np.float32)
        t1 = time.perf_counter()

        k_fetch = min(int(top_k) + (3 if exclude_exact else 0), self.index.ntotal)
        scores, ids = self.index.search(q_vec, k_fetch)
        t2 = time.perf_counter()

        results = []
        for idx, sc in zip(ids[0], scores[0]):
            if idx < 0 or (exclude_exact and sc >= 0.999):
                continue
            item = self.gallery[int(idx)]
            rank = len(results) + 1
            results.append((str((self.root / item["rel_path"]).resolve()), f"#{rank} | {item['label_name']} ({sc:.3f})"))
            if rank == int(top_k):
                break

        enc_ms, faiss_ms = (t1 - t0) * 1000, (t2 - t1) * 1000
        r1_txt = f" | **Test R@1:** `{self.r1:.2f}%`" if self.r1 is not None else ""
        status = (
            f"**Model:** `{self.ckpt_name}` ({self.device.type.upper()}) | "
            f"**Kho ảnh:** `{self.index.ntotal:,}`{r1_txt} | "
            f"**Encode:** `{enc_ms:.1f} ms` | **FAISS:** `{faiss_ms:.2f} ms`"
        )
        return results, status


def build_tab(title: str, engine: SearchEngine) -> None:
    """Tạo giao diện cho một tab tìm kiếm kèm thanh Top-K và danh sách ảnh mẫu."""
    with gr.Tab(title):
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="pil", label="Ảnh truy vấn", height=320)
                top_k = gr.Slider(1, 15, value=5, step=1, label="Top-K kết quả")
                exclude_exact = gr.Checkbox(
                    value=(engine.dataset == "cub"),
                    label="Ẩn ảnh trùng y hệt (cosine ≥ 0.999)",
                )
                btn = gr.Button("Tìm kiếm", variant="primary")
            with gr.Column(scale=2):
                status = gr.Markdown("Chọn ảnh mẫu bên dưới hoặc tải ảnh lên để tìm kiếm.")
                gallery = gr.Gallery(
                    label="Kết quả tương tự nhất",
                    columns=5,
                    object_fit="contain",
                    height=420,
                )

        if engine.examples:
            gr.Examples(
                examples=[[p] for p in engine.examples],
                inputs=[inp],
                label="Ảnh ví dụ (bấm để tìm ngay)",
                examples_per_page=len(engine.examples),
            )

        # Bấm nút, đổi ảnh mẫu, kéo Top-K hoặc bật/tắt lọc trùng đều tự cập nhật mượt mà
        for trigger in (btn.click, inp.change, top_k.change, exclude_exact.change):
            trigger(fn=engine.search, inputs=[inp, top_k, exclude_exact], outputs=[gallery, status])


def main() -> None:
    ap = argparse.ArgumentParser(description="Chạy ứng dụng Gradio tìm kiếm ảnh bằng FAISS.")
    ap.add_argument("--cub_ckpt", type=Path, default=Path("Cub_DS_results/checkpoints/dino_pa_final.pt"))
    ap.add_argument("--cub_index", type=Path, default=Path("artifacts/cub"))
    ap.add_argument("--cub_root", type=Path, default=None, help="Ghi đè đường dẫn ảnh CUB trong meta.json")
    ap.add_argument("--inshop_ckpt", type=Path, default=Path("DFI_ds_results/checkpoints/inshop_dino_pa_rect_final.pt"))
    ap.add_argument("--inshop_index", type=Path, default=Path("artifacts/inshop"))
    ap.add_argument("--inshop_root", type=Path, default=None, help="Ghi đè đường dẫn ảnh InShop trong meta.json")
    ap.add_argument("--examples", type=int, default=5, help="Số ảnh ví dụ mỗi tab")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [
        ("Chim (CUB-200-2011)", a.cub_ckpt, a.cub_index, a.cub_root),
        ("Thời trang (DeepFashion-InShop)", a.inshop_ckpt, a.inshop_index, a.inshop_root),
    ]

    engines = []
    for title, ckpt, idx_dir, root in specs:
        if ckpt.exists() and (idx_dir / "index.faiss").exists() and (idx_dir / "meta.json").exists():
            print(f"[Load] {title} <- {ckpt.name} + {idx_dir}")
            engines.append((title, SearchEngine(ckpt, idx_dir, root, device, a.examples)))

    if not engines:
        raise SystemExit(
            "Không tìm thấy bộ checkpoint + index.faiss nào hợp lệ. "
            "Hãy chạy build_index.py trước hoặc truyền đúng --cub_* / --inshop_*."
        )

    with gr.Blocks(title="Image Search — Deep Metric Learning") as demo:
        gr.Markdown("## Image Search — DINOv2-Small + Proxy-Anchor + FAISS")
        for title, eng in engines:
            build_tab(title, eng)

    # Cấp quyền đọc thư mục ảnh gốc (bắt buộc khi chạy trên Kaggle với /kaggle/input/...)
    allowed = [str(eng.root) for _, eng in engines]
    demo.launch(server_name=a.host, server_port=a.port, share=a.share, allowed_paths=allowed)


if __name__ == "__main__":
    main()