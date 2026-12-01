"""Dataset (CUB-200-2011 & DeepFashion-InShop) + P x K sampler.

- CUB-200-2011: lớp 1-100 để train, lớp 101-200 để test (class-disjoint).
- DeepFashion-InShop: đọc file list_eval_partition.txt chuẩn (52,712 ảnh .jpg),
  tách 3 tập train / query / gallery và tự động khớp thư mục img_highres/ hoặc img/.
"""
import copy
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, DataLoader, Sampler
import torchvision.transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


class PadToSize:
    """Resize giữ nguyên tỷ lệ khung hình gốc rồi đệm viền màu trung bình ImageNet
    để vừa khít khung (h, w) mà không bị kéo méo vật thể."""

    def __init__(self, size, fill=(124, 116, 104)):
        self.h, self.w = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        iw, ih = img.size
        scale = min(self.w / iw, self.h / ih)
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        img = img.resize((nw, nh), _BILINEAR)
        canvas = Image.new("RGB", (self.w, self.h), self.fill)
        canvas.paste(img, ((self.w - nw) // 2, (self.h - nh) // 2))
        return canvas


class ResizeCover:
    """Resize giữ nguyên tỷ lệ sao cho ảnh phủ kín khung (h, w) trước khi CenterCrop."""

    def __init__(self, h: int, w: int):
        self.h, self.w = h, w

    def __call__(self, img: Image.Image) -> Image.Image:
        iw, ih = img.size
        scale = max(self.w / iw, self.h / ih)
        nw, nh = max(self.w, int(round(iw * scale))), max(self.h, int(round(ih * scale)))
        return img.resize((nw, nh), _BILINEAR)


def build_transform(train: bool, size=224, scale_min: float = 0.25,
                    color_jitter: float = 0.2, test_resize: str = "crop"):
    """
    size         : int -> ảnh vuông (size, size) như cũ (giữ nguyên 100% hành vi CUB).
                   tuple (h, w) -> ảnh chữ nhật giữ tỷ lệ khung hình, vd (384, 256) / (392, 266).
    train:
      scale_min    : cận dưới của RandomResizedCrop (cũ: 0.5). 0.25 -> augmentation mạnh hơn,
                     giảm overfit vì tập train chỉ ~5.9k ảnh.
      color_jitter : độ mạnh brightness/contrast/saturation (0 = tắt). Không đổi hue,
                     vì màu lông/màu vải là đặc trưng phân biệt quan trọng.
    test:
      test_resize  : "crop" = Resize(256/224) + CenterCrop (mặc định như cũ)
                     "full" = Resize thẳng về (h, w), không cắt rìa
                     "pad"  = Letterbox padding giữ nguyên tuyệt đối tỷ lệ gốc trong khung (h, w)
    """
    assert test_resize in ("crop", "full", "pad")
    is_rect = isinstance(size, (tuple, list)) and int(size[0]) != int(size[1])
    h, w = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))

    if train:
        if is_rect:
            # Căn dải aspect ratio quanh tỷ lệ tự nhiên (w / h) để không kéo méo khung hình đứng
            ar = w / h
            crop = T.RandomResizedCrop((h, w), scale=(scale_min, 1.0),
                                       ratio=(0.75 * ar, (4.0 / 3.0) * ar))
        else:
            crop = T.RandomResizedCrop(h, scale=(scale_min, 1.0))
        tf = [crop, T.RandomHorizontalFlip()]
        if color_jitter > 0:
            tf.append(T.ColorJitter(brightness=color_jitter, contrast=color_jitter,
                                    saturation=color_jitter))
        tf += [T.ToTensor(), T.Normalize(MEAN, STD)]
        return T.Compose(tf)

    if test_resize == "full":
        resize = [T.Resize((h, w))]
    elif test_resize == "pad":
        resize = [PadToSize((h, w))]
    elif is_rect:
        resize = [ResizeCover(int(h * 256 / 224), int(w * 256 / 224)), T.CenterCrop((h, w))]
    else:
        resize = [T.Resize(int(h * 256 / 224)), T.CenterCrop(h)]
    return T.Compose(resize + [T.ToTensor(), T.Normalize(MEAN, STD)])


class CUBDataset(Dataset):
    """root: thư mục CUB_200_2011 (chứa images/, images.txt, image_class_labels.txt)."""

    def __init__(self, root, split: str, transform=None):
        assert split in ("train", "test")
        root = Path(root)
        self.img_dir = root / "images"
        id2path = dict(line.split() for line in (root / "images.txt").read_text().splitlines())
        id2cls = dict(line.split() for line in (root / "image_class_labels.txt").read_text().splitlines())

        self.paths, self.labels = [], []
        for img_id, rel in id2path.items():
            cid = int(id2cls[img_id])  # 1..200
            if split == "train" and cid <= 100:
                self.labels.append(cid - 1)      # 0..99
            elif split == "test" and cid > 100:
                self.labels.append(cid - 101)    # 0..99
            else:
                continue
            self.paths.append(self.img_dir / rel)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")  # một số ảnh CUB là grayscale
        if self.transform:
            img = self.transform(img)
        return img, self.labels[i]


def _resolve_inshop_img_dir(root: Path) -> Path:
    """Tự nhận diện thư mục chứa MEN/ và WOMEN/ (hỗ trợ cả img_highres/ trên Kaggle lẫn img/ gốc)."""
    if (root / "img_highres").is_dir():
        return root / "img_highres"
    if (root / "img").is_dir():
        return root / "img"
    if (root / "MEN").is_dir() or (root / "WOMEN").is_dir():
        return root
    raise FileNotFoundError(
        f"Không tìm thấy thư mục ảnh (img_highres/, img/, hoặc MEN/WOMEN) trong: {root}"
    )


def _resolve_inshop_partition(root: Path, partition_file) -> Path:
    """Tìm file list_eval_partition.txt từ tham số truyền vào hoặc bên trong root."""
    if partition_file is not None:
        p = Path(partition_file)
        if p.is_dir():
            for cand in (p / "list_eval_partition.txt", p / "Eval" / "list_eval_partition.txt"):
                if cand.is_file():
                    return cand
        if p.is_file():
            return p
        raise FileNotFoundError(f"Không tìm thấy file partition tại: {p}")
    for cand in (root / "Eval" / "list_eval_partition.txt", root / "list_eval_partition.txt"):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Không tìm thấy list_eval_partition.txt trong {root}. "
        f"Hãy truyền đường dẫn file qua --partition_file."
    )


class InShopDataset(Dataset):
    """DeepFashion In-Shop Clothes Retrieval (52,712 ảnh .jpg / 7,982 item_id).

    - root          : thư mục chứa img_highres/ (hoặc trỏ thẳng vào img_highres/ hay img/).
    - split         : "train" (25,882 ảnh), "query" (14,218 ảnh), hoặc "gallery" (12,612 ảnh).
    - partition_file: đường dẫn tới list_eval_partition.txt (hoặc thư mục chứa nó).
                      Đọc theo file này sẽ tự động bỏ qua toàn bộ ảnh *_segment.png.
    """

    def __init__(self, root, split: str, partition_file=None, transform=None):
        assert split in ("train", "query", "gallery")
        root = Path(root)
        self.img_dir = _resolve_inshop_img_dir(root)
        part_path = _resolve_inshop_partition(root, partition_file)

        lines = [ln.strip() for ln in part_path.read_text().splitlines() if ln.strip()]
        assert int(lines[0]) == 52712, (
            f"File partition có {lines[0]} ảnh, không phải bản In-Shop chuẩn (52712 ảnh)!"
        )

        # Dùng chung bảng ánh xạ item_id -> label cho cả query và gallery để đảm bảo khớp nhãn 100%
        target_group = {"train"} if split == "train" else {"query", "gallery"}
        group_ids = set()
        records = []
        for line in lines[2:]:
            rel_path, item_id, status = line.split()
            if status in target_group:
                group_ids.add(item_id)
            if status == split:
                sub_rel = rel_path[4:] if rel_path.startswith("img/") else rel_path
                records.append((self.img_dir / sub_rel, item_id))

        id2label = {item_id: idx for idx, item_id in enumerate(sorted(group_ids))}
        self.paths = [p for p, _ in records]
        self.labels = [id2label[item_id] for _, item_id in records]
        self.transform = transform

        assert self.paths and self.paths[0].is_file(), (
            f"Không tìm thấy ảnh mẫu tại {self.paths[0] if self.paths else self.img_dir}. "
            f"Hãy kiểm tra lại đường dẫn --root."
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[i]


class PKBatchSampler(Sampler):
    """Mỗi batch: p lớp ngẫu nhiên, mỗi lớp k ảnh (lấy lặp nếu lớp có ít hơn k ảnh).

    seed: nếu có, dùng bộ sinh số ngẫu nhiên riêng -> tái lập được mà không phụ thuộc
          trạng thái `random` toàn cục. None = dùng `random` toàn cục như cũ.
    """

    def __init__(self, labels, p: int, k: int, num_batches: int = None, seed: int = None):
        self.p, self.k = p, k
        self.rng = random.Random(seed) if seed is not None else random
        self.by_class = defaultdict(list)
        for i, y in enumerate(labels):
            self.by_class[y].append(i)
        self.classes = list(self.by_class)
        assert len(self.classes) >= p, "p lớn hơn số lớp trong dataset"
        self.num_batches = num_batches or len(labels) // (p * k)

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            batch = []
            for c in self.rng.sample(self.classes, self.p):
                idxs = self.by_class[c]
                batch += self.rng.sample(idxs, self.k) if len(idxs) >= self.k \
                    else self.rng.choices(idxs, k=self.k)
            yield batch


def make_train_loader(ds, p: int = 16, k: int = 4, workers: int = 4,
                      num_batches: int = None, seed: int = None):
    """Mỗi batch gồm p lớp, mỗi lớp k ảnh -> batch_size = p * k."""
    return DataLoader(ds, batch_sampler=PKBatchSampler(ds.labels, p, k, num_batches, seed),
                      num_workers=workers, pin_memory=True, persistent_workers=workers > 0)


def subset_by_classes(ds, classes, transform=None):
    """Dataset con chỉ gồm các lớp trong `classes`; nhãn được đánh lại 0..n-1."""
    remap = {c: i for i, c in enumerate(sorted(classes))}
    sub = copy.copy(ds)
    keep = [i for i, y in enumerate(ds.labels) if y in remap]
    sub.paths = [ds.paths[i] for i in keep]
    sub.labels = [remap[ds.labels[i]] for i in keep]
    if transform is not None:
        sub.transform = transform
    return sub


def make_test_loader(ds, bs: int = 64, workers: int = 4):
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0)