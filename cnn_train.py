"""Học một mạng ResNet-18 nhận ra vật thể từ vùng ảnh đã cắt, rồi ghi xác suất 10 lớp cho mọi vật thể.

    python cnn_train.py CROPS META OUT [--steps N]

Tránh lộ thông tin: tập train được chia đôi theo cảnh. Mạng A học nửa đầu và đoán nửa sau, mạng B làm ngược lại, nên không vật thể
train nào được đoán bởi mạng đã học chính nó. Tập validation được đoán bằng trung bình của hai mạng.
"""
import sys
import argparse
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import torch
import torch.nn.functional as nnf
import torchvision
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("crops")
ap.add_argument("meta")
ap.add_argument("out")
ap.add_argument("--steps", type=int, default=5000)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--minutes", type=float, default=75, help="thời gian học tối đa cho mỗi mạng")
a = ap.parse_args()
K, DEV = 10, "cuda"
torch.backends.cudnn.benchmark = True
MEAN, STD = (torch.tensor(v * 2, device=DEV).view(1, 6, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
os.makedirs(a.out, exist_ok=True)

meta = pd.read_parquet(a.meta)                                          # annotation_token, scene, split, y (-1 nếu không thuộc 10 lớp)
cache = os.path.join(os.path.dirname(sys.prefix), "nuscenes_cnn_cache.arrow")      # bản sao trên ổ SSD, đọc theo kiểu ánh xạ bộ nhớ nên không chiếm RAM
rows = ds.dataset(a.crops, partitioning="hive").scanner(columns=["annotation_token", "jpeg"], batch_size=20000)
with pa.OSFile(cache, "wb") as f, pa.ipc.new_file(f, rows.projected_schema) as w:
    for b in rows.to_batches():
        w.write_batch(b)
t = pa.ipc.open_file(pa.memory_map(cache)).read_all()
meta = meta.set_index("annotation_token").loc[t["annotation_token"].to_pandas()].reset_index()
chunks = t["jpeg"].chunks                                                # để nguyên từng khúc, vì gộp lại sẽ vượt giới hạn 2 GB của Arrow
starts = np.cumsum([0] + [len(c) for c in chunks])
print(f"{len(meta):,} vùng ảnh, {t.nbytes / 1e9:.1f} GB trên ổ SSD", flush=True)
scenes = np.random.default_rng(42).permutation(sorted(meta.loc[meta.split == "train", "scene"].unique()))
fold = pd.Series(np.arange(len(scenes)) % 2, index=scenes).reindex(meta.scene).fillna(2).to_numpy(int)      # 0, 1: train; 2: validation
y = meta.y.to_numpy(int)
pool = ThreadPoolExecutor(6)


def one(i):
    c = int(np.searchsorted(starts, i, side="right")) - 1
    return np.asarray(Image.open(io.BytesIO(chunks[c][int(i - starts[c])].as_py())))


def images(idx):
    x = np.stack(list(pool.map(one, idx)))                              # n x 192 x 96 x 3: khung 3 m ở trên, khung 10 m ở dưới
    return torch.from_numpy(np.concatenate([x[:, :96], x[:, 96:]], axis=3)).permute(0, 3, 1, 2)


def ahead(batches):
    """Giải mã trước vài lô ở luồng nền để GPU không phải chờ."""
    with ThreadPoolExecutor(3) as ex:
        wait = []
        for b in batches:
            wait.append((b, ex.submit(images, b)))
            if len(wait) >= 4:
                b, f = wait.pop(0)
                yield b, f.result()
        for b, f in wait:
            yield b, f.result()


def augment(x):
    n = len(x)
    flip = torch.where(torch.rand(n, device=DEV) < 0.5, -1.0, 1.0)
    zoom = 1 - 0.10 * torch.rand(n, device=DEV)
    th = torch.zeros(n, 2, 3, device=DEV)
    th[:, 0, 0], th[:, 1, 1] = flip * zoom, zoom
    th[:, :, 2] = (torch.rand(n, 2, device=DEV) - 0.5) * 0.12
    x = nnf.grid_sample(x, nnf.affine_grid(th, x.shape, align_corners=False), align_corners=False, padding_mode="reflection")
    return (x * (0.7 + 0.6 * torch.rand(n, 1, 1, 1, device=DEV)) + 0.1 * (torch.rand(n, 1, 1, 1, device=DEV) - 0.5)).clamp(0, 1)


def network():
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    old = m.conv1.weight.data                                             # hai khung vào cùng lúc thành 6 kênh, trọng số có sẵn chia đôi
    m.conv1 = torch.nn.Conv2d(6, 64, 7, 2, 3, bias=False)
    m.conv1.weight.data = torch.cat([old, old], 1) / 2
    m.fc = torch.nn.Linear(m.fc.in_features, K)
    return m.to(DEV, memory_format=torch.channels_last)


def affordable():
    """Đo tốc độ học thật trên vài lô giả, rồi trả về số bước vừa với thời gian cho phép."""
    m = network()
    opt, scale = torch.optim.SGD(m.parameters(), lr=1e-4), torch.amp.GradScaler("cuda")
    x, z = torch.rand(a.batch, 6, 96, 96, device=DEV), torch.randint(0, K, (a.batch,), device=DEV)
    for s in range(25):
        if s == 5:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", torch.float16):
            loss = nnf.cross_entropy(m(x), z)
        opt.zero_grad(set_to_none=True)
        scale.scale(loss).backward()
        scale.step(opt)
        scale.update()
    torch.cuda.synchronize()
    each = (time.time() - t0) / 20
    steps = max(20, min(a.steps, int(a.minutes * 60 / each)))
    print(f"GPU học {a.batch / each:.0f} ảnh/giây, bộ nhớ {torch.cuda.max_memory_allocated() / 1e9:.1f} GB => {steps} bước cho mỗi mạng", flush=True)
    return steps


def train(f):
    path = f"{a.out}/net_{f}.pt"
    m = network()
    if os.path.exists(path):
        m.load_state_dict(torch.load(path, map_location=DEV))
        print(f"mạng {f}: đã có sẵn", flush=True)
        return m
    pick = np.flatnonzero((fold == f) & (y >= 0))
    n = np.bincount(y[pick], minlength=K)
    p = (1 / np.sqrt(np.maximum(n, 1)))[y[pick]]                        # lớp hiếm được rút nhiều hơn, nhưng không cân bằng hoàn toàn
    rng = np.random.default_rng(f)
    draw = rng.choice(pick, size=a.steps * a.batch, p=p / p.sum())
    opt = torch.optim.SGD(m.parameters(), lr=0.02, momentum=0.9, nesterov=True, weight_decay=5e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.02, total_steps=a.steps, pct_start=0.15)
    scale, t0, total = torch.amp.GradScaler("cuda"), time.time(), 0.0
    for s, (b, x) in enumerate(ahead(np.array_split(draw, a.steps)), 1):
        x = augment(x.to(DEV, non_blocking=True).float() / 255)
        with torch.autocast("cuda", torch.float16):
            loss = nnf.cross_entropy(m((x - MEAN) / STD), torch.from_numpy(y[b]).to(DEV), label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        scale.scale(loss).backward()
        scale.step(opt)
        scale.update()
        plan.step()
        total += loss.item()
        if s % max(1, a.steps // 10) == 0:
            print(f"mạng {f}: bước {s}/{a.steps}, loss {total / max(1, a.steps // 10):.3f}, {s * a.batch / (time.time() - t0):.0f} ảnh/giây", flush=True)
            total = 0.0
    torch.save(m.state_dict(), path)
    return m


@torch.inference_mode()
def predict(m, idx):
    m.eval()
    out = np.zeros((len(idx), K), "f4")
    at = 0
    for b, x in ahead(np.array_split(idx, max(1, len(idx) // 512))):
        x = x.to(DEV).float() / 255
        with torch.autocast("cuda", torch.float16):
            z = m((x - MEAN) / STD) + m((x.flip(3) - MEAN) / STD)
        out[at:at + len(b)] = torch.softmax(z.float() / 2, 1).cpu().numpy()
        at += len(b)
    return out


if not all(os.path.exists(f"{a.out}/net_{f}.pt") for f in (0, 1)):
    a.steps = affordable()
    torch.cuda.empty_cache()
prob = np.zeros((len(meta), K), "f4")
for f in (0, 1):
    m = train(f)
    for g, share in ((1 - f, 1.0), (2, 0.5)):
        idx = np.flatnonzero(fold == g)
        if len(idx):
            prob[idx] += share * predict(m, idx)
    del m
    torch.cuda.empty_cache()


def macro(mask):
    c = np.zeros((K, K))
    np.add.at(c, (y[mask], prob[mask].argmax(1)), 1)
    real = c.sum(1)
    return np.mean((2 * np.diag(c) / np.maximum(real + c.sum(0), 1))[real > 0])


print(f"CNN đứng một mình, trên cảnh train chưa học: macro-F1 {macro((fold < 2) & (y >= 0)):.3f}", flush=True)      # không in điểm validation để tránh chọn theo nó
pd.DataFrame(prob, columns=[f"cnn_{i}" for i in range(K)]).assign(annotation_token=meta.annotation_token).to_parquet(f"{a.out}/prob.parquet", index=False)
print("xong", flush=True)
del t, chunks
os.path.exists(cache) and print("bộ đệm:", cache, flush=True)
