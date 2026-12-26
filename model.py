import os, time, math, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V = 8192
FF = 1408
CTX = 1024
CKPT_EVERY = 250
EVAL_EVERY = 250


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope_cache(T, hd, base=10000.0):
    inv = base ** (-torch.arange(0, hd, 2).float() / hd)
    t = torch.arange(T).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):

    T = x.shape[2]
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class Block(nn.Module):
    def __init__(self, d, h, ff=1408):
        super().__init__()
        self.ff = ff
        self.h = h; self.hd = d // h
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(self.n1(x)).split(C, dim=-1)
        q = q.view(B, T, self.h, self.hd).transpose(1, 2)
        k = k.view(B, T, self.h, self.hd).transpose(1, 2)
        v = v.view(B, T, self.h, self.hd).transpose(1, 2)
        q = apply_rope(q, cos, sin); k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        h2 = self.n2(x)
        x = x + self.down(F.silu(self.gate(h2)) * self.up(h2))
        return x


class YibLM(nn.Module):
    def __init__(self, d=512, L=8, h=8, ff=1408):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.dd = d
        self.blocks = nn.ModuleList([Block(d, h, ff) for _ in range(L)])
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name.endswith('proj.weight') or name.endswith('down.weight'):
                    p.mul_(1.0 / math.sqrt(2 * L))
        n = sum(p.numel() for p in self.parameters())
        print(f'params {n/1e6:.2f}M', flush=True)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0, 0.02)
            if getattr(m, 'bias', None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, cos=None, sin=None):
        B, T = idx.shape
        if cos is None or cos.shape[0] < T:
            c, s = rope_cache(CTX, HD)
            cos, sin = c.to(idx.device), s.to(idx.device)
        x = self.tok(idx)
        for b in self.blocks:
            x = b(x, cos, sin)
        return self.head(self.nf(x))


HD = 64


def get_batch(data, idx):
    x = torch.stack([torch.from_numpy(np.array(data[i], dtype=np.int64)) for i in idx])
    return x[:, :-1], x[:, 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=3400)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--out', default='/data/yib/ckpt')
    ap.add_argument('--resume', default='')
    ap.add_argument('--warmup', type=int, default=120)
    ap.add_argument('--compile', type=int, default=0)
    ap.add_argument('--minutes', type=float, default=0)
    ap.add_argument('--data', default='/data/yib/data/tokens.bin')
    ap.add_argument('--dim', type=int, default=512)
    ap.add_argument('--layers', type=int, default=8)
    ap.add_argument('--heads', type=int, default=8)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(a.out, exist_ok=True)
    arr = np.memmap(a.data, dtype=np.int32, mode='r')
    nseq = len(arr) // (CTX + 1)
    nval = max(16, int(nseq * 0.01))
    ntr = max(1, int(nseq * 0.99))
    print('nseq', nseq, 'ntr', ntr, 'nval', nval, flush=True)

    model = YibLM(d=a.dim, L=a.layers, h=a.heads).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    fwd = model
    if a.compile:
        fwd = torch.compile(model)
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); step = ck['step']
        print('resumed', a.resume, 'step', step, flush=True)

    def lr_at(s):
        if s < a.warmup: return a.lr * (s + 1) / a.warmup
        if s > a.steps * 0.85: return a.lr * max(0.05, (a.steps - s) / max(1, int(a.steps * 0.15)))
        return a.lr

    def val_loss():
        model.eval()
        with torch.no_grad():
            idx = list(range(min(16, nval)))
            xs = []; ys = []
            for i in idx:
                s = (ntr + i) * (CTX + 1)
                seg = np.array(arr[s:s + CTX + 1], dtype=np.int64)
                xs.append(seg[:-1]); ys.append(seg[1:])
            xb = torch.tensor(np.stack(xs)).to(dev); yb = torch.tensor(np.stack(ys)).to(dev)
            loss = F.cross_entropy(model(xb).view(-1, V), yb.view(-1))
        model.train()
        return loss.item()

    from torch.amp import autocast, GradScaler
    scaler = GradScaler('cuda', enabled=(dev == 'cuda'))
    g = torch.Generator().manual_seed(1234)
    t0 = time.time(); tlog = t0
    while step < a.steps:
        idx = torch.randint(0, ntr, (a.bs,), generator=g).tolist()
        xs = np.stack([np.array(arr[i * (CTX + 1):i * (CTX + 1) + CTX + 1]) for i in idx])
        xb = torch.from_numpy(xs[:, :-1]).long().to(dev)
        yb = torch.from_numpy(xs[:, 1:]).long().to(dev)
        for pg in opt.param_groups: pg['lr'] = lr_at(step)
        with autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            loss = F.cross_entropy(fwd(xb).view(-1, V), yb.view(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); step += 1
        if not math.isfinite(loss.item()):
            print('NAN at step', step, flush=True); break
        if step % 10 == 0 or step == 1:
            dt = time.time() - tlog
            print(f'step {step}/{a.steps} loss {loss.item():.4f} lr {lr_at(step):.2e} tok/s {a.bs*CTX/max(dt,1e-6):.0f}', flush=True)
            tlog = time.time()
        if step % EVAL_EVERY == 0:
            vl = val_loss()
            print(f'EVAL step {step} val_loss {vl:.4f} ppl {math.exp(vl):.1f} {time.time()-t0:.0f}s', flush=True)
        if a.minutes and time.time() - t0 > a.minutes * 60:
            print(f'DEADLINE reached at step {step} ({time.time()-t0:.0f}s)', flush=True); a.steps = step
        if step % CKPT_EVERY == 0 or step == a.steps:
            path = os.path.join(a.out, f'model_{step}.pt'); tmp = path + '.tmp'
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step,
                        'cfg': {'arch': 'yib-55m', 'V': V, 'D': 512, 'L': 8, 'H': 8, 'HD': 64, 'FF': 1408,
                                'CTX': CTX, 'steps': a.steps, 'bs': a.bs, 'lr': a.lr}}, tmp)
            os.replace(tmp, path)
            print(f'SAVED {path} ({time.time()-t0:.0f}s)', flush=True)
    print('DONE total %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
