import torch
import torch.nn.functional as F
from tqdm import tqdm


def _embed(model, x, device, amp):
    with torch.autocast(device_type=device.type, dtype=torch.float16,
                        enabled=amp and device.type == "cuda"):
        f = model(x)
    return F.normalize(f.float(), dim=1)


@torch.no_grad()
def extract(model, loader, device, amp: bool = True, flip: bool = False):
    """flip=True: TTA, lấy trung bình embedding (đã normalize) của ảnh gốc và ảnh lật ngang."""
    model.eval()
    feats, labels = [], []
    for x, y in tqdm(loader, desc="extract", leave=False):
        x = x.to(device, non_blocking=True)
        f = _embed(model, x, device, amp)
        if flip:
            f = F.normalize(f + _embed(model, x.flip(3), device, amp), dim=1)
        feats.append(f.cpu())
        labels.append(torch.as_tensor(y))
    return torch.cat(feats), torch.cat(labels)


def recall_at_k(feats, labels, ks=(1, 2, 4, 8)):
    """Query = gallery = toàn bộ tập, loại chính ảnh query ra khỏi kết quả."""
    sims = feats @ feats.T
    sims.fill_diagonal_(-float("inf"))
    idx = sims.topk(max(ks), dim=1).indices          # (N, maxK)
    match = labels[idx] == labels[:, None]           # (N, maxK)
    return {f"R@{k}": match[:, :k].any(dim=1).float().mean().item() * 100 for k in ks}


def map_at_r(feats, labels):
    """mAP@R (Musgrave et al. 2020): với mỗi query, R = số ảnh cùng lớp (trừ chính nó);
    lấy top-R kết quả, AP = tổng precision tại các vị trí đúng / R."""
    sims = feats @ feats.T
    sims.fill_diagonal_(-float("inf"))
    R = torch.bincount(labels)[labels] - 1           # (N,)
    max_r = int(R.max())
    idx = sims.topk(max_r, dim=1).indices
    match = (labels[idx] == labels[:, None]).float()  # (N, max_r)
    ranks = torch.arange(1, max_r + 1)
    prec = match.cumsum(dim=1) / ranks
    within_r = (ranks[None, :] <= R[:, None]).float()
    ap = (prec * match * within_r).sum(dim=1) / R.clamp(min=1)
    return ap.mean().item() * 100


def evaluate(model, loader, device, flip: bool = False):
    feats, labels = extract(model, loader, device, flip=flip)
    out = recall_at_k(feats, labels)
    out["mAP@R"] = map_at_r(feats, labels)
    return out


def eval_retrieval_qg(q_feats, q_labels, g_feats, g_labels,
                      ks=(1, 10, 20, 30, 40, 50), chunk_size: int = 1024):
    """Đánh giá tìm kiếm tách riêng Query và Gallery (chuẩn DeepFashion-InShop).

    - Không xóa đường chéo vì Query và Gallery là 2 tập ảnh độc lập.
    - Tính theo từng chunk query để tiết kiệm RAM và chạy nhanh.
    - Trả về R@1, R@10, R@20, R@30, R@40, R@50 và mAP@R (với R = số ảnh cùng item_id trong gallery).
    """
    n_q, n_g = len(q_labels), len(g_labels)
    num_cls = int(max(q_labels.max().item(), g_labels.max().item())) + 1
    g_counts = torch.bincount(g_labels, minlength=num_cls)
    R = g_counts[q_labels]                           # (n_q,)
    max_r = int(R.max().item())
    top_k = min(max(max(ks), max_r), n_g)

    hit_sums = {k: 0.0 for k in ks}
    ap_sum = 0.0
    ranks = torch.arange(1, max_r + 1, dtype=torch.float32)

    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        sims = q_feats[start:end] @ g_feats.T        # (B, n_g)
        idx = sims.topk(top_k, dim=1).indices        # (B, top_k)
        q_y = q_labels[start:end, None]              # (B, 1)
        match = (g_labels[idx] == q_y)               # (B, top_k)

        for k in ks:
            kk = min(k, top_k)
            hit_sums[k] += match[:, :kk].any(dim=1).float().sum().item()

        if max_r > 0:
            m_r = match[:, :max_r].float()
            r_chunk = R[start:end]
            prec = m_r.cumsum(dim=1) / ranks
            within_r = (ranks[None, :] <= r_chunk[:, None]).float()
            ap = (prec * m_r * within_r).sum(dim=1) / r_chunk.clamp(min=1)
            ap_sum += ap.sum().item()

    out = {f"R@{k}": (hit_sums[k] / n_q) * 100 for k in ks}
    out["mAP@R"] = (ap_sum / n_q) * 100
    return out


def evaluate_inshop(model, query_loader, gallery_loader, device,
                    flip: bool = False, ks=(1, 10, 20, 30, 40, 50)):
    """Trích xuất riêng Query & Gallery rồi tính Recall@K chuẩn In-Shop + mAP@R."""
    q_feats, q_labels = extract(model, query_loader, device, flip=flip)
    g_feats, g_labels = extract(model, gallery_loader, device, flip=flip)
    return eval_retrieval_qg(q_feats, q_labels, g_feats, g_labels, ks=ks)