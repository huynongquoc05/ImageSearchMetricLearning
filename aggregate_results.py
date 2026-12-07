"""Tổng hợp các file kết quả JSON của CUB-200-2011 và DeepFashion-InShop.

Chiến lược xử lý:
1. Duyệt toàn bộ file *.json trong từng thư mục results, bỏ qua các file smoke.
2. Nhóm baseline: giữ nguyên toàn bộ nội dung từ điển trong file JSON gốc.
3. Nhóm fine-tune: đối chiếu tên file với danh sách câu lệnh đã chạy, chỉ giữ lại
   các thuộc tính trong `args` xuất hiện dưới dạng tham số `--<param>` của câu
   lệnh tương ứng (trừ các tham số đường dẫn/định danh trong EXCLUDE_ARGS), sau
   đó giữ tiếp các khóa kết quả `test` và `test_flip_tta`.
4. Xuất ra 2 file JSON tổng (đặt các mục baseline trước, fine-tune sau).

Cách chạy (từ thư mục gốc dự án ImageSearchMetricLearning):
    python aggregate_results.py
"""

import argparse
import json
import re
import shlex
from pathlib import Path
from typing import Any


# Các tham số mang tính đường dẫn/định danh hệ thống không cần đưa vào cấu hình.
# Có thể để set() rỗng nếu muốn giữ toàn bộ tham số có mặt trong câu lệnh.
EXCLUDE_ARGS = {"root", "out_dir", "partition_file", "name"}

# Các khóa cấp cao nhất cần giữ thêm từ file JSON fine-tune.
# Có thể bổ sung "best_epoch" hoặc "train_minutes" nếu cần.
RESULT_KEYS = ("test", "test_flip_tta")


# =============================================================================
# Danh sách câu lệnh đã chạy cho từng bộ dữ liệu
# =============================================================================

CUB_COMMANDS = [
    r"""!python baseline.py \
        --root /kaggle/input/datasets/wenewone/cub2002011/CUB_200_2011 \
        --out /kaggle/working/baseline.json""",
    r"""!python baseline.py --root /kaggle/input/datasets/wenewone/cub2002011/CUB_200_2011 \
        --backbones resnet50 --size 320 --out /kaggle/working/results/baseline_r50_320.json""",
    r"""!python baseline.py --root /kaggle/input/datasets/wenewone/cub2002011/CUB_200_2011 \
        --backbones vit_small_patch14_dinov2.lvd142m --size 322 \
        --out /kaggle/working/results/baseline_dino_322.json""",
    r"""!python -u train.py --root {R} --out_dir {O} --name r50_ms_f1 --backbone resnet50 --loss ms \
        --freeze_bn --pool avgmax --dim 512 --lr_bb 3e-5 --lr_head 1e-3 \
        --p 32 --k 4 --epochs 15 --size 320 --multi_gpu""",
    r"""!python -u train.py --root {R} --out_dir {O} --name r50_pa_f1 --backbone resnet50 --loss proxy_anchor \
        --freeze_bn --pool avgmax --dim 512 --lr_bb 3e-5 --lr_head 1e-3 --lr_proxy 1e-2 \
        --p 32 --k 4 --epochs 15 --size 320 --multi_gpu""",
    r"""!python -u train.py --root {R} --out_dir {O} --name dino_ms_f1 --backbone dinov2_vits14 --loss ms \
        --dim 256 --lr_bb 5e-6 --lr_head 1e-3 --p 32 --k 4 --epochs 12 --size 322 \
        --scale_min 0.5 --color_jitter 0.1 --multi_gpu""",
    r"""!python -u train.py --root {R} --out_dir {O} --name dino_pa_f1 --backbone dinov2_vits14 --loss proxy_anchor \
        --dim 256 --lr_bb 5e-6 --lr_head 1e-3 --lr_proxy 5e-3 --p 32 --k 4 --epochs 12 --size 322 \
        --scale_min 0.5 --color_jitter 0.1 --multi_gpu""",
    r"""!python train.py \
        --root /kaggle/input/datasets/wenewone/cub2002011/CUB_200_2011 \
        --out_dir /kaggle/working \
        --name r50_pa_final \
        --backbone resnet50 --loss proxy_anchor \
        --freeze_bn --pool avgmax --dim 512 \
        --lr_bb 3e-5 --lr_head 1e-3 --lr_proxy 1e-2 \
        --p 32 --k 4 --epochs 15 --size 320 --val_classes 0 --multi_gpu""",
    r"""!python train.py \
        --root /kaggle/input/datasets/wenewone/cub2002011/CUB_200_2011 \
        --out_dir /kaggle/working \
        --name dino_pa_final \
        --backbone dinov2_vits14 --loss proxy_anchor \
        --dim 256 --lr_bb 5e-6 --lr_head 1e-3 --lr_proxy 5e-3 \
        --p 32 --k 4 --epochs 12 --size 322 \
        --scale_min 0.5 --color_jitter 0.1 --val_classes 0 --multi_gpu""",
]

DFI_COMMANDS = [
    r"""!python baseline.py --dataset inshop \
        --root {FAST_ROOT} --partition_file {PART_FILE} \
        --backbones resnet50 --size 384 --size_w 256 --test_resize pad \
        --out {OUT_DIR}/results/baseline_inshop_r50_rect.json""",
    r"""!python baseline.py --dataset inshop \
        --root {FAST_ROOT} --partition_file {PART_FILE} \
        --backbones dinov2_vits14 --size 392 --size_w 266 --test_resize pad \
        --out {OUT_DIR}/results/baseline_inshop_dino_rect.json""",
    r"""!python train.py --dataset inshop \
        --root {FAST_ROOT} --partition_file {PART_FILE} \
        --out_dir {OUT_DIR} --name inshop_r50_pa_416x288_final_ab \
        --backbone resnet50 --loss proxy_anchor --freeze_bn --pool avgmax \
        --dim 512 --freeze_bb_epochs 2 \
        --lr_bb 6e-5 --lr_head 1e-3 --lr_proxy 1e-2 \
        --warmup 2 --p 64 --k 2 --epochs 32 \
        --size 416 --size_w 288 --test_resize full \
        --scale_min 0.45 --color_jitter 0.1 --val_classes 0 --multi_gpu""",
    r"""!python train.py --dataset inshop \
        --root {FAST_ROOT} --partition_file {PART_FILE} \
        --out_dir {OUT_DIR} --name inshop_dino_pa_rect_final \
        --backbone dinov2_vits14 --loss proxy_anchor \
        --dim 256 --lr_bb 3.5e-6 --lr_head 2e-4 --lr_proxy 2.5e-3 \
        --warmup 3 --p 64 --k 2 --epochs 14 \
        --size 392 --size_w 266 --test_resize pad \
        --scale_min 0.5 --color_jitter 0.05 --val_classes 0 --multi_gpu""",
    # Lưu ý: nếu bạn có câu lệnh gốc cho `inshop_r50_pa_rect_final.json`,
    # hãy dán thêm vào danh sách DFI_COMMANDS này để lọc đúng tham số của lệnh đó.
]


# =============================================================================
# Các hàm phân tích câu lệnh & tổng hợp JSON
# =============================================================================

def parse_command(cmd: str) -> dict[str, Any]:
    """Tách tên run (--name / --out) và danh sách cờ tham số (--flag) từ câu lệnh."""
    # Gộp các dòng nối bằng dấu `\` và bỏ tiền tố `!` của Jupyter/Kaggle
    cleaned = re.sub(r"\\\s*\n", " ", cmd).strip()
    cleaned = cleaned.lstrip("!").strip()

    try:
        tokens = shlex.split(cleaned)
    except ValueError:
        tokens = cleaned.split()

    flags: list[str] = []
    run_name: str | None = None
    out_stem: str | None = None

    for idx, tok in enumerate(tokens):
        if not tok.startswith("--") or tok == "--":
            continue

        # Hỗ trợ cả dạng `--flag val` lẫn `--flag=val`
        raw_flag = tok[2:]
        inline_val = None
        if "=" in raw_flag:
            raw_flag, inline_val = raw_flag.split("=", 1)

        flag = raw_flag.replace("-", "_")
        if flag not in flags:
            flags.append(flag)

        # Lấy giá trị đi kèm của --name hoặc --out để đối chiếu chính xác với tên file
        val = inline_val
        if val is None and idx + 1 < len(tokens) and not tokens[idx + 1].startswith("--"):
            val = tokens[idx + 1]

        if flag == "name" and val:
            run_name = val.strip()
        elif flag == "out" and val:
            out_stem = Path(val).stem.strip()

    return {
        "raw": cleaned,
        "run_name": run_name,
        "out_stem": out_stem,
        "flags": flags,
    }


def match_command(file_stem: str, parsed_commands: list[dict[str, Any]]) -> tuple[int, dict[str, Any] | None]:
    """Tìm câu lệnh tương ứng với tên file (trả về thứ tự lệnh và metadata)."""
    target = file_stem.strip()

    # Ưu tiên 1: khớp chính xác theo --name hoặc tên file của --out
    for idx, cmd_info in enumerate(parsed_commands):
        if cmd_info["run_name"] == target or cmd_info["out_stem"] == target:
            return idx, cmd_info

    # Ưu tiên 2: khớp theo ranh giới từ trong chuỗi lệnh gốc
    pattern = re.compile(rf"(?<![\w-]){re.escape(target)}(?![\w-])")
    for idx, cmd_info in enumerate(parsed_commands):
        if pattern.search(cmd_info["raw"]):
            return idx, cmd_info

    return len(parsed_commands), None


def is_smoke_file(path: Path, data: Any) -> bool:
    """Kiểm tra xem file JSON có phải là lượt chạy thử nghiệm (smoke) hay không."""
    if "smoke" in path.name.lower():
        return True
    if isinstance(data, dict):
        args = data.get("args")
        if isinstance(args, dict) and args.get("smoke") is True:
            return True
    return False


def is_baseline_file(path: Path, data: Any) -> bool:
    """Phân biệt file baseline và file fine-tune."""
    if "baseline" in path.stem.lower():
        return True
    # File từ train.py luôn chứa "args" hoặc "history"; baseline chỉ chứa metrics theo backbone
    if isinstance(data, dict) and "args" not in data and "test" not in data:
        return True
    return False


def extract_finetune_entry(
    json_path: Path,
    file_stem: str,
    data: dict[str, Any],
    cmd_info: dict[str, Any] | None,
    exclude_args: set[str],
) -> dict[str, Any]:
    """Trích xuất đường dẫn file gốc, tham số cấu hình trong câu lệnh cùng dữ liệu test/TTA."""
    args_dict = data.get("args", {})
    entry: dict[str, Any] = {"source_file": json_path.as_posix()}

    if isinstance(args_dict, dict):
        if cmd_info is not None:
            # Giữ đúng các khóa trong `args` có mặt trong tham số câu lệnh
            for flag in cmd_info["flags"]:
                if flag in exclude_args:
                    continue
                if flag in args_dict:
                    entry[flag] = args_dict[flag]
        else:
            # Fallback nếu file không có câu lệnh tương ứng: giữ các args không phải đường dẫn
            print(
                f"  [Cảnh báo] Không tìm thấy câu lệnh khớp với '{file_stem}.json' "
                "-> tạm giữ toàn bộ trường trong `args` (trừ EXCLUDE_ARGS)."
            )
            for key, val in args_dict.items():
                if key not in exclude_args:
                    entry[key] = val

    # Gắn các nhóm kết quả kiểm thử (test, test_flip_tta)
    for res_key in RESULT_KEYS:
        if res_key in data:
            entry[res_key] = data[res_key]

    return entry


def aggregate_dataset(
    results_dir: Path,
    commands: list[str],
    out_file: Path,
    exclude_args: set[str],
) -> dict[str, Any]:
    """Quét một thư mục results, tổng hợp baseline + fine-tune và lưu thành file JSON."""
    if not results_dir.exists():
        print(f"[Lỗi] Không tìm thấy thư mục: {results_dir}")
        return {}

    parsed_commands = [parse_command(c) for c in commands]
    baselines: list[tuple[int, str, Any]] = []
    finetunes: list[tuple[int, str, dict[str, Any]]] = []
    skipped_smoke: list[str] = []

    print(f"\n=== Đang tổng hợp: {results_dir} ===")
    for json_path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  [Lỗi đọc file] {json_path.name}: {exc}")
            continue

        if is_smoke_file(json_path, data):
            skipped_smoke.append(json_path.name)
            continue

        # Chuẩn hóa tên khóa (xử lý trường hợp tên file có khoảng trắng như 'baseline .json')
        clean_key = json_path.stem.strip()
        cmd_idx, cmd_info = match_command(clean_key, parsed_commands)

        if is_baseline_file(json_path, data):
            baseline_entry = (
                {"source_file": json_path.as_posix(), **data}
                if isinstance(data, dict)
                else data
            )
            baselines.append((cmd_idx, clean_key, baseline_entry))
            print(f"  [Baseline ] {json_path.name} -> key '{clean_key}'")
        else:
            entry = extract_finetune_entry(json_path, clean_key, data, cmd_info, exclude_args)
            finetunes.append((cmd_idx, clean_key, entry))
            status = "khớp lệnh" if cmd_info else "chưa có lệnh"
            print(f"  [Fine-tune] {json_path.name} -> key '{clean_key}' ({status})")

    # Sắp xếp theo thứ tự câu lệnh đã chạy, sau đó theo tên khóa; đặt baseline trước fine-tune
    baselines.sort(key=lambda item: (item[0], item[1]))
    finetunes.sort(key=lambda item: (item[0], item[1]))

    summary: dict[str, Any] = {}
    for _, key, val in baselines:
        summary[key] = val
    for _, key, val in finetunes:
        summary[key] = val

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"-> Đã lưu {out_file} "
        f"({len(baselines)} baseline, {len(finetunes)} fine-tune, bỏ qua {len(skipped_smoke)} smoke)."
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tổng hợp kết quả JSON của CUB-200-2011 và DeepFashion-InShop."
    )
    parser.add_argument(
        "--cub_dir",
        type=Path,
        default=Path("Cub_DS_results/results"),
        help="Thư mục chứa các file JSON kết quả của CUB.",
    )
    parser.add_argument(
        "--dfi_dir",
        type=Path,
        default=Path("DFI_ds_results/results"),
        help="Thư mục chứa các file JSON kết quả của DeepFashion-InShop.",
    )
    parser.add_argument(
        "--cub_out",
        type=Path,
        default=Path("cub_summary.json"),
        help="Đường dẫn file JSON tổng cho CUB.",
    )
    parser.add_argument(
        "--dfi_out",
        type=Path,
        default=Path("dfi_summary.json"),
        help="Đường dẫn file JSON tổng cho DeepFashion-InShop.",
    )
    parser.add_argument(
        "--keep_paths",
        action="store_true",
        help="Giữ lại cả các tham số đường dẫn/định danh (root, out_dir, partition_file, name).",
    )
    args = parser.parse_args()

    exclude = set() if args.keep_paths else EXCLUDE_ARGS

    aggregate_dataset(args.cub_dir, CUB_COMMANDS, args.cub_out, exclude)
    aggregate_dataset(args.dfi_dir, DFI_COMMANDS, args.dfi_out, exclude)


if __name__ == "__main__":
    main()