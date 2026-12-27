# Yib

## Yib 55M

English | [中文](README.zh.md)

A 55.59M-parameter decoder-only language model trained from scratch on Chinese and English text.

## What it is

- **Architecture:** decoder-only Transformer — pre-RMSNorm, RoPE, SwiGLU, tied embedding, no bias, no dropout
- **Shape:** d=512, L=16, H=8 (head dim 64), FF=1408, ctx 1024
- **Tokenizer:** ByteLevel BPE, vocab 8192
- **Params:** 55,593,472
- **Data:** 462M tokens — zh/en Wikipedia, Belle (zh instructions), alpaca (en instructions)
- **Pretraining:** 9,688 steps, ~317M tokens (0.69 epoch), AdamW lr 1.5e-3, WSD schedule, bf16, 48 min on one RTX 3090
- **SFT:** two rounds (Belle zh + 20% replay, loss on answer tokens only), lr 1e-4, 800 steps each

## What it can do

- Generate short Chinese and English text (greedy or sampled)
- 11/20 on a 20-question Chinese elementary quiz, scored by comparing option logprobs

## What it can't do (read this first)

- Free-form answers often fall into repetition loops — more than half of 53 manual test cases
- Arithmetic: 0/8 on the same test set
- Knowledge is thin: 55.6M params with 0.46B tokens is ~8× Chinchilla, and it shows
- CMMLU: 25.1% — chance level
- Manual test: 8/53 pass, with **3 veto items** (safety / boundaries). That is why this is not an official release
- 8-gram contamination check: English quiz items overlap with training data (19/20), so the English score (6/20) is not reliable

## Benchmarks

| Task | Score | Notes |
|---|---|---|
| Chinese elementary quiz (20 q) | 11/20 = 55% | multiple-choice, option logprob |
| CMMLU (11,582 q) | 25.1% | chance level |
| Manual 53-case test | 8/53 = 15.1% | 3 veto items; free-form generation |
| Pretrain val PPL | 10.5 | 9,500 steps, final eval |

## Usage

```python
import torch, importlib.util
from tokenizers import Tokenizer

spec = importlib.util.spec_from_file_location("model", "model.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

model = m.YibLM(d=512, L=16, h=8, ff=1408)
ck = torch.load("Yib-55M.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"]); model.eval()
tok = Tokenizer.from_file("tokenizer.json")

ids = tok.encode("问：中国的首都是哪里？\n答：").ids
x = torch.tensor([ids], dtype=torch.long)
with torch.no_grad():
    for _ in range(40):
        nxt = int(model(x[:, -1024:])[0, -1].argmax())
        if nxt == 2:
            break
        x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
print(tok.decode(x[0].tolist()[len(ids):]))
```

## Files

| file | size | what |
|---|---|---|
| Yib-55M.pt | 636 MB | [release v0.1](https://github.com/YibStudio/Yib/releases/download/v0.1/Yib-55M.pt) — state_dict + step + cfg (SFT4 step 800) |
| tokenizer.json | 633 KB | ByteLevel BPE, vocab 8192 |
| model.py | 8 KB | model definition + training script |

## More

| file | what |
|---|---|
| [training-log.md](training-log.md) | full training log E0–E7: 10M → 20M → 55.6M, SFT1–SFT4, deviations and losses |
| [use53-report.md](use53-report.md) | 53-case manual test: pass rate, per-category breakdown, 3 veto items |
| [preflight-report.md](preflight-report.md) | pre-flight read-only check (hardware, data sources, confirmations) |
| [cases_y1_sft4qa.json](cases_y1_sft4qa.json) | raw model outputs for the 53 cases, SFT4 |
