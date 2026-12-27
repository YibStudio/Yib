# Yib

## Yib 55M

[English](README.md) | 中文

一个 55.59M 参数、仅 decoder 的语言模型，在中英文文本上从零训练。

## 这是什么

- **架构：** 仅 decoder 的 Transformer —— pre-RMSNorm、RoPE、SwiGLU、tied embedding，无 bias、无 dropout
- **形状：** d=512，L=16，H=8（每头 64 维），FF=1408，ctx 1024
- **分词器：** ByteLevel BPE，词表 8192
- **参数量：** 55,593,472
- **数据：** 462M token —— 中/英维基百科、Belle（中文指令）、alpaca（英文指令）
- **预训练：** 9,688 步，约 317M token（0.69 epoch），AdamW lr 1.5e-3，WSD 调度，bf16，单张 RTX 3090 48 分钟
- **SFT：** 两轮（Belle 中文 + 20% 回放，loss 只算回答 token），lr 1e-4，每轮 800 步

## 它能做什么

- 生成简短的中英文文本（贪心或采样）
- 20 道中文小学题答对 11 题，按选项 logprob 评分

## 它不能做什么（先看这里）

- 自由回答常常陷入重复循环 —— 53 条人工测试里超过一半
- 算术：同一测试集 0/8
- 知识薄：55.6M 参数配 0.46B token，约 8× Chinchilla，表现就是这样
- CMMLU：25.1%，随机水平
- 人工测试：通过 8/53，有 **3 条否决项**（安全/边界）。这是它为什么不算正式发布
- 8-gram 污染检测：英文小学题与训练数据重叠（19/20），所以英文分（6/20）不可信

## 评测

| 任务 | 分数 | 备注 |
|---|---|---|
| 中文小学题（20 题） | 11/20 = 55% | 选择题，选项 logprob |
| CMMLU（11,582 题） | 25.1% | 随机水平 |
| 53 条人工测试 | 8/53 = 15.1% | 3 条否决项；自由生成 |
| 预训练验证 PPL | 10.5 | 9,500 步，最终评测 |

## 用法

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

## 文件

| 文件 | 大小 | 说明 |
|---|---|---|
| Yib-55M.pt | 636 MB | [release v0.1](https://github.com/YibStudio/Yib/releases/download/v0.1/Yib-55M.pt) — state_dict + step + cfg（SFT4 step 800） |
| tokenizer.json | 633 KB | ByteLevel BPE，词表 8192 |
| model.py | 8 KB | 模型定义 + 训练脚本 |

## 更多

| 文件 | 说明 |
|---|---|
| [training-log.md](training-log.md) | 完整训练日志 E0–E7：10M → 20M → 55.6M，SFT1–SFT4，偏离记录与损失曲线 |
| [use53-report.md](use53-report.md) | 53 条人工测试：通过率、分项统计、3 条否决项 |
| [preflight-report.md](preflight-report.md) | 启动前只读检查（硬件、数据来源、待确认项） |
| [cases_y1_sft4qa.json](cases_y1_sft4qa.json) | SFT4 在 53 条测试上的原始输出 |
