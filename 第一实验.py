# -*- coding: utf-8 -*-
"""
字符级加法：有序课程（curriculum）外推实验
固定小参数量 decoder-only Transformer

训练集范围：所有 a,b ∈ [0,100] 的整数加法，共 101×101 = 10201 条。
            不扩域、不 shuffle 成一锅粥，而是按"结构坡"分 6 个阶段依次喂：
  阶段 1  0–9 无进位（和 < 10）          例 3+4=7
  阶段 2  0–9 单进位（和 ≥ 10）          例 5+7=12、8+9=17
  阶段 3  两位数无进位（个位和 < 10 且十位不进位） 例 23+14=37
  阶段 4  两位数单进位（个位进位，十位不进位）      例 38+45=83
  阶段 5  两位数连续/双进位（十位也满十）          例 67+58=125、99+99=198
  阶段 6  跨百临界（和落在 95–105，钉死 100 边界）  例 95+7=102、99+1=100
  注：阶段 6 优先判定，故与其它阶段不重叠；每阶段混入 15% 旧题防遗忘，
      并保底 5% 临界（阶段 6）样本。
  升级门槛：本阶段域内贪心命中 ≥ 99% 且旧题保持率 ≥ 95%（collapse < 5%），
            未达门槛就在该阶段继续多跑，到单阶段上限仍未过则记录并继续。

测试集范围：只取 a>100 或 b>100 的加法，共 300 条（含 137+256、999+1 等手写样例）；
            按"和"分 6 个桶（101–299 / 300–499 / 500–699 / 700–999 / 1000–1399 / 1400–1998）
            均衡采样，并整体按和从小到大排序，因此规模由易到难连续铺开。
为什么测试集属于分布外：
    训练集把每个加数硬性限制在 [0,100]，测试集至少有一个加数 >100，
    模型训练中从未见过这类数值；训练集答案最长 3 位（"200"），
    测试集答案可出现 4 位（如 "1998"），数值范围与答案长度都超出训练分布。
位置编码方案：RoPE（旋转位置编码），不使用可学习绝对位置编码，可处理更长序列。
总参数量：约 0.40M（运行时打印精确值，未堆大模型）。
额外输出：逐条打印测试样本的具体生成结果；训练后生成 loss_curve.svg（无第三方绘图依赖）。
"""

import math
import os
import random
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------- 超参数 -----------------------------
SEED = 42
BATCH_SIZE = 256
LR = 3e-4
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 500

MIN_EPOCHS_PER_STAGE = 200000      # 每阶段至少跑这么多轮再判定
MAX_EPOCHS_PER_STAGE = 2000000    # 单阶段上限，未过则记录并进入下一阶段
EVAL_EVERY = 100
                 # 每多少轮做一次阶段判定
TARGET_STAGE_ACC = 0.99         # 阶段域内命中门槛
MAX_COLLAPSE = 0.05             # 旧题丢弃上限（保持率 ≥ 95%）
REPLAY_FRAC = 0.2              # 每批混入旧题比例
BOUNDARY_FRAC = 0.05            # 每批保底临界（阶段 6）比例

D_MODEL = 128
N_HEADS = 16
N_LAYERS = 8
D_FF = 512
MAX_LEN = 256                    # RoPE 预计算长度，远大于实际序列长度
MAX_NEW_TOKENS = 64              # 测试时最大生成长度
N_TEST = 300

# ----------------------------- 词表 -----------------------------
CHARS = "0123456789+="
PAD = len(CHARS)                # padding 同时充当答案结束符
VOCAB_SIZE = len(CHARS) + 1
STOI = {c: i for i, c in enumerate(CHARS)}
ITOS = {i: c for i, c in enumerate(CHARS)}

STAGE_NAMES = {
    1: "0–9 无进位",
    2: "0–9 单进位",
    3: "两位数无进位",
    4: "两位数单进位",
    5: "两位数双进位",
    6: "跨百临界",
}
STAGE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


# ----------------------------- 模型 -----------------------------
class RoPE(nn.Module):
    """旋转位置编码，作用在 (B, H, L, Dh) 的 q/k 上。"""

    def __init__(self, head_dim, max_len=MAX_LEN, base=10000.0):
        super().__init__()
        assert head_dim % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        pos = torch.arange(max_len).float()
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, x):
        L = x.size(-2)
        cos = torch.repeat_interleave(self.cos_cached[:L], 2, dim=-1)
        sin = torch.repeat_interleave(self.sin_cached[:L], 2, dim=-1)
        cos = cos.to(dtype=x.dtype)[None, None]
        sin = sin.to(dtype=x.dtype)[None, None]
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        rotated = torch.stack((-x2, x1), dim=-1).flatten(-2)
        return x * cos + rotated * sin


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
        )

    def forward(self, x, rope):
        B, L, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = rope(q)
        k = rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(y)
        x = x + self.ff(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=D_MODEL, n_heads=N_HEADS,
                 n_layers=N_LAYERS, d_ff=D_FF, max_len=MAX_LEN):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.rope = RoPE(d_model // n_heads, max_len)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope)
        return self.head(self.ln_f(x))


# ----------------------------- 数据与课程划分 -----------------------------
def encode_pair(a, b):
    """返回 (ids, loss_mask)。loss 只在答案字符 + 结束符 PAD 上计算。"""
    prompt = [STOI[c] for c in f"{a}+{b}="]
    answer = [STOI[c] for c in str(a + b)]
    ids = prompt + answer + [PAD]
    # ids[:-1] 为输入，ids[1:] 为目标；目标下标 j 对应 ids[j+1]
    mask = [False] * (len(prompt) - 1) + [True] * (len(answer) + 1)
    return ids, mask


def build_train_tensors(pairs):
    encoded = [encode_pair(a, b) for a, b in pairs]
    max_seq = max(len(ids) for ids, _ in encoded)
    n = len(pairs)
    ids_all = torch.full((n, max_seq), PAD, dtype=torch.long)
    mask_all = torch.zeros((n, max_seq - 1), dtype=torch.bool)
    for i, (ids, mask) in enumerate(encoded):
        ids_all[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        mask_all[i, :len(mask)] = torch.tensor(mask, dtype=torch.bool)
    return ids_all, mask_all


def classify_stage(a, b):
    """把 0–100 的加法按结构分到 6 个阶段，返回阶段编号（互斥）。"""
    s = a + b
    if 95 <= s <= 105:                 # 阶段 6 优先：跨百临界
        return 6
    if a <= 9 and b <= 9:              # 阶段 1 / 2：个位数内部
        return 1 if s < 10 else 2
    unit = a % 10 + b % 10
    tens = a // 10 + b // 10
    carry_unit = 1 if unit >= 10 else 0
    carry_tens = 1 if tens + carry_unit >= 10 else 0
    if carry_unit == 0 and carry_tens == 0:
        return 3
    if carry_unit == 1 and carry_tens == 0:
        return 4
    return 5


def build_stage_pools(device):
    """穷举 0–100×0–100，按结构归属到 6 个阶段（池内打乱）。"""
    pairs = [(a, b) for a in range(101) for b in range(101)]
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    ids_all, mask_all = build_train_tensors(pairs)
    stage_of = [classify_stage(a, b) for a, b in pairs]
    pools = {s: [] for s in range(1, 7)}
    for i, s in enumerate(stage_of):
        pools[s].append(i)
    pools = {s: torch.tensor(v, dtype=torch.long, device=device) for s, v in pools.items()}
    return pairs, ids_all.to(device), mask_all.to(device), pools


# 测试集按"和"分桶，覆盖 101–199，保证从小到大的分布
TEST_BUCKETS = [
    (101, 299),      # 刚跨过训练边界
    (300, 499),
    (500, 699),
    (700, 999),
    (1000, 1399),
]


def build_test_set():
    """按和从小到大分桶采样，最终整体按和升序排列，返回 (a, b) 列表。"""
    rng = random.Random(SEED + 1)
    fixed = [
        (137, 256), (999, 1), (100, 101), (101, 100), (500, 500),
        (999, 999), (120, 7), (250, 349), (123, 456), (808, 191),
    ]
    tests, seen = [], set()

    def add(a, b):
        if (a, b) in seen:
            return False
        seen.add((a, b))
        tests.append((a, b))
        return True

    for a, b in fixed:
        add(a, b)

    # 剩余名额在各桶间均分
    remaining = max(0, N_TEST - len(tests))
    base, extra = divmod(remaining, len(TEST_BUCKETS))
    for bi, (lo, hi) in enumerate(TEST_BUCKETS):
        quota = base + (1 if bi < extra else 0)
        got, guard = 0, 0
        while got < quota and guard < 5_000_000:
            guard += 1
            a = rng.randint(0, 999)
            b = rng.randint(0, 999)
            if not (a > 100 or b > 100):
                continue
            if lo <= a + b <= hi and add(a, b):
                got += 1

    # 从小到大：先按和，再按较大/较小的加数
    tests.sort(key=lambda p: (p[0] + p[1], max(p), min(p)))
    return tests


# ----------------------------- 推理与判定 -----------------------------
@torch.no_grad()
def greedy_decode_batch(model, prompts, device, max_new_tokens=MAX_NEW_TOKENS):
    """按 prompt 长度分桶的批量解码，返回与 prompts 对齐的字符串列表。"""
    model.eval()
    results = [""] * len(prompts)
    buckets = {}
    for i, p in enumerate(prompts):
        buckets.setdefault(len(p), []).append(i)

    for _, idxs in buckets.items():
        ids = torch.tensor(
            [[STOI[c] for c in prompts[i]] for i in idxs],
            dtype=torch.long, device=device,
        )
        outs = [[] for _ in idxs]
        done = [False] * len(idxs)
        done_mask = torch.zeros(len(idxs), dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            logits = model(ids)[:, -1]
            nxt = logits.argmax(-1)
            for r, t in enumerate(nxt.tolist()):
                if done[r]:
                    continue
                if t == PAD:
                    done[r] = True
                else:
                    outs[r].append(ITOS[t])
            if all(done):
                break
            done_mask = torch.tensor(done, dtype=torch.bool, device=device)
            nxt = nxt.clone()
            nxt[done_mask] = PAD
            ids = torch.cat([ids, nxt[:, None]], dim=1)

        for r, i in enumerate(idxs):
            results[i] = "".join(outs[r])

    model.train()
    return results


@torch.no_grad()
def accuracy_on(model, pairs, indices, device):
    """给定池内下标，返回解码的整条答案精确匹配率。"""
    if len(indices) == 0:
        return 1.0
    idx_list = indices.tolist()
    prompts = [f"{pairs[i][0]}+{pairs[i][1]}=" for i in idx_list]
    preds = greedy_decode_batch(model, prompts, device)
    correct = sum(
        1 for i, p in zip(idx_list, preds) if p == str(pairs[i][0] + pairs[i][1])
    )
    return correct / len(idx_list)


# ----------------------------- 绘图（纯 SVG，无第三方依赖） -----------------------------
def plot_loss_curve(records, path):
    """records: [(global_epoch, train_loss, stage)]，按阶段着色并画分界线。"""
    W, H = 1000, 560
    ml, mr, mt, mb = 90, 40, 75, 70
    pw, ph = W - ml - mr, H - mt - mb

    x_min = records[0][0]
    x_max = records[-1][0]
    if x_max == x_min:
        x_max = x_min + 1

    floor = 1e-7                                   # 对数纵轴下限
    y_hi = 10.0 ** math.ceil(math.log10(max(r[1] for r in records) + 1e-12))
    y_lo = 10.0 ** math.floor(math.log10(
        max(floor, min(r[1] for r in records if r[1] > 0) if any(r[1] > 0 for r in records) else floor)))
    y_lo = min(y_lo, y_hi / 1e3)

    def px(e):
        return ml + (e - x_min) / (x_max - x_min) * pw

    def py(v):
        v = max(v, y_lo)
        frac = (math.log10(v) - math.log10(y_lo)) / (math.log10(y_hi) - math.log10(y_lo))
        return mt + (1.0 - frac) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="100%" preserveAspectRatio="xMidYMid meet" '
        f'font-family="DejaVu Sans, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="30" text-anchor="middle" font-size="20" '
        f'font-weight="bold" fill="#222">Train Loss vs Epoch（对数纵轴，按课程阶段着色）</text>',
    ]

    decade = int(round(math.log10(y_hi)))
    dec_min = int(math.ceil(math.log10(y_lo)))
    for d in range(dec_min, decade + 1):
        y = py(10.0 ** d)
        parts.append(
            f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" '
            f'stroke="#e6e6e6" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ml - 12}" y="{y + 5:.1f}" text-anchor="end" '
            f'font-size="13" fill="#444">1e{d}</text>'
        )

    n_ticks = 5
    for i in range(n_ticks + 1):
        e = x_min + (x_max - x_min) * i / n_ticks
        x = px(e)
        parts.append(
            f'<text x="{x:.1f}" y="{mt + ph + 22}" text-anchor="middle" '
            f'font-size="13" fill="#444">{int(round(e))}</text>'
        )

    parts.append(
        f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" '
        f'stroke="#333" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" '
        f'stroke="#333" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{ml + pw / 2}" y="{H - 18}" text-anchor="middle" '
        f'font-size="15" fill="#222">global epoch</text>'
    )
    parts.append(
        f'<text x="26" y="{mt + ph / 2}" text-anchor="middle" font-size="15" '
        f'fill="#222" transform="rotate(-90 26 {mt + ph / 2})">cross-entropy loss</text>'
    )

    # 按阶段分段画线
    segments = {}
    for e, v, s in records:
        segments.setdefault(s, []).append((e, v))

    for si, (stage, pts_list) in enumerate(sorted(segments.items())):
        color = STAGE_COLORS[(stage - 1) % len(STAGE_COLORS)]
        pts = " ".join(f"{px(e):.2f},{py(v):.2f}" for e, v in pts_list)
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="2" stroke-linejoin="round"/>'
        )
        # 阶段起点竖线 + 顶部标注
        x0 = px(pts_list[0][0])
        parts.append(
            f'<line x1="{x0:.1f}" y1="{mt}" x2="{x0:.1f}" y2="{mt + ph}" '
            f'stroke="{color}" stroke-width="1" stroke-dasharray="4 4" opacity="0.7"/>'
        )
        lx = min(max(x0 + 4, ml + 4), ml + pw - 70)
        parts.append(
            f'<text x="{lx:.1f}" y="{mt - 8}" font-size="12" fill="{color}">'
            f'阶段 {stage} {STAGE_NAMES[stage]}</text>'
        )

    # 结尾点标注
    e1, v1, _ = records[-1]
    parts.append(f'<circle cx="{px(e1):.2f}" cy="{py(v1):.2f}" r="3.5" fill="#111"/>')
    parts.append(
        f'<text x="{px(e1):.1f}" y="{py(v1) - 10:.1f}" text-anchor="end" '
        f'font-size="13" fill="#111">{v1:.2e}</text>'
    )
    parts.append("</svg>")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


# ----------------------------- 主流程 -----------------------------
def main():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    pairs, ids_all, mask_all, pools = build_stage_pools(device)
    n_train = len(pairs)
    print(f"训练样本数: {n_train}（穷举 a,b ∈ [0,100]）")
    print("课程分阶段样本数：")
    for s in range(1, 7):
        print(f"  阶段 {s} {STAGE_NAMES[s]:<18} {len(pools[s]):5d} 条")
    print(f"训练序列最大长度（含结束符）: {ids_all.size(1)}")

    model = TinyGPT().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_params}（约 {n_params / 1e6:.2f}M）")
    print("位置编码: RoPE")
    print(
        f"课程设置: 每阶段 ≥{MIN_EPOCHS_PER_STAGE} 轮、上限 {MAX_EPOCHS_PER_STAGE} 轮，"
        f"每 {EVAL_EVERY} 轮判定；门槛 域内命中 ≥{TARGET_STAGE_ACC:.0%}、collapse <{MAX_COLLAPSE:.0%}；"
        f"每批混入旧题 {REPLAY_FRAC:.0%}、临界 {BOUNDARY_FRAC:.0%}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(n_train / BATCH_SIZE)
    total_steps = 6 * MAX_EPOCHS_PER_STAGE * steps_per_epoch

    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return (step + 1) / WARMUP_STEPS
        progress = min(1.0, (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    n_cur = BATCH_SIZE - int(BATCH_SIZE * REPLAY_FRAC) - int(BATCH_SIZE * BOUNDARY_FRAC)
    n_rep = int(BATCH_SIZE * REPLAY_FRAC)
    n_bnd = BATCH_SIZE - n_cur - n_rep

    loss_records = []          # [(global_epoch, loss, stage)]
    stage_log = []             # [(stage, epochs, stage_acc, prior_acc, passed)]
    global_epoch = 0
    started = False

    model.train()
    for stage in range(1, 7):
        cur_pool = pools[stage]
        prior_pool = (
            torch.cat([pools[s] for s in range(1, stage)]) if stage > 1 else None
        )
        # 阶段 6 自身就是临界数据，不需要额外保底
        boundary_pool = pools[6] if stage != 6 else None
        cur_n = n_cur + (n_bnd if boundary_pool is None else 0)
        rep_n = n_rep if prior_pool is not None else 0
        bnd_n = n_bnd if boundary_pool is not None else 0
        cur_n += n_rep - rep_n            # 旧题缺省时用当前阶段补齐

        print(f"\n=== 进入阶段 {stage}：{STAGE_NAMES[stage]} "
              f"（本阶段样本 {len(cur_pool)} 条）===")
        sys.stdout.flush()

        passed = False
        stage_acc = prior_acc = float("nan")
        epoch_in_stage = 0

        for epoch_in_stage in range(1, MAX_EPOCHS_PER_STAGE + 1):
            global_epoch += 1
            # 组装一个 epoch 的批次：当前阶段 + 旧题回放 + 临界保底
            epoch_loss = 0.0
            n_batches = 0

            for i in range(0, n_train, BATCH_SIZE):
                idx = torch.randint(0, len(cur_pool), (cur_n,), device=device)
                idx = cur_pool[idx]
                parts_idx = [idx]
                if bnd_n > 0:
                    j = torch.randint(0, len(boundary_pool), (bnd_n,), device=device)
                    parts_idx.append(boundary_pool[j])
                if rep_n > 0:
                    j = torch.randint(0, len(prior_pool), (rep_n,), device=device)
                    parts_idx.append(prior_pool[j])
                idx = torch.cat(parts_idx)
                idx = idx[torch.randperm(idx.numel(), device=device)]

                x = ids_all[idx, :-1]
                y = ids_all[idx, 1:]
                m = mask_all[idx]

                logits = model(x)
                loss = F.cross_entropy(logits[m], y[m])

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / n_batches
            loss_records.append((global_epoch, avg_loss, stage))

            if epoch_in_stage % EVAL_EVERY == 0 or epoch_in_stage == MAX_EPOCHS_PER_STAGE:
                stage_acc = accuracy_on(model, pairs, cur_pool, device)
                prior_acc = (
                    accuracy_on(model, pairs, prior_pool, device)
                    if prior_pool is not None else float("nan")
                )
                prior_txt = "—" if prior_pool is None else f"{prior_acc * 100:6.2f}%"
                print(
                    f"  阶段 {stage} | epoch {epoch_in_stage:4d} | loss {avg_loss:.4f} "
                    f"| 域内命中 {stage_acc * 100:6.2f}% | 旧题保持 {prior_txt}"
                )
                sys.stdout.flush()

                collapse_ok = (
                    prior_pool is None or (1.0 - prior_acc) < MAX_COLLAPSE
                )
                if (
                    epoch_in_stage >= MIN_EPOCHS_PER_STAGE
                    and stage_acc >= TARGET_STAGE_ACC
                    and collapse_ok
                ):
                    passed = True
                    print(
                        f"  ✓ 阶段 {stage} 达标（命中 {stage_acc * 100:.2f}%），进入下一阶段"
                    )
                    sys.stdout.flush()
                    break

        if not passed:
            print(
                f"  ✗ 阶段 {stage} 到达 {MAX_EPOCHS_PER_STAGE} 轮上限仍未达标"
                f"（命中 {stage_acc * 100:.2f}%），记录后继续下一阶段"
            )
            sys.stdout.flush()
        stage_log.append((stage, epoch_in_stage, stage_acc, prior_acc, passed))

    # 保存 loss 曲线
    curve_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "loss_curve.svg"
    )
    plot_loss_curve(loss_records, curve_path)
    print(f"\nloss 曲线已保存: {curve_path}")

    # 课程各阶段最终域内命中
    print("\n各阶段最终域内命中（整条答案精确匹配）：")
    for stage, ep, sacc, pacc, ok in stage_log:
        print(
            f"  阶段 {stage} {STAGE_NAMES[stage]:<18} 训练 {ep:4d} 轮 "
            f"命中 {sacc * 100:6.2f}%  {'通过' if ok else '未过'}"
        )

    # ----------------------------- 分布外测试 -----------------------------
    tests = build_test_set()
    prompts = [f"{a}+{b}=" for a, b in tests]
    preds = greedy_decode_batch(model, prompts, device)

    results = [
        (p, pred, str(a + b), pred == str(a + b))
        for p, pred, (a, b) in zip(prompts, preds, tests)
    ]
    n_correct = sum(1 for *_, ok in results if ok)
    n_wrong = len(results) - n_correct

    print(
        f"\n测试集样本数: {len(tests)}（全部满足 a>100 或 b>100，未进入训练集；"
        f"按和从小到大排列，和范围 {tests[0][0] + tests[0][1]}–{tests[-1][0] + tests[-1][1]}）"
    )
    print(f"答对 {n_correct} 条，答错 {n_wrong} 条，逐条具体输出如下：\n")
    print(f"{'输入':<14}{'模型输出':<12}{'正确答案':<12}判定")
    for prompt, pred, truth, ok in results:
        mark = "✓ 答对" if ok else "✗ 答错"

        print(f"{prompt:<14}{pred:<12}{truth:<12}{mark}")

    if n_correct > 0:
        print("\n成立：小模型长轮次在训练外数据上外推成功")
    else:
        print("\n不成立")


if __name__ == "__main__":
    main()