
# nanoGPT

![nanoGPT](assets/nanogpt.jpg)


---

**2025 年 11 月更新** nanoGPT 现在有了一个全新改进的表亲 [nanochat](https://github.com/karpathy/nanochat)。你很可能本来想用的是/找的是 nanochat。nanoGPT（本仓库）如今已非常老旧且被弃用，但我会把它保留下来供后人参考。

---

这是训练/微调中等规模 GPT 最简单、最快的仓库。它是对 [minGPT](https://github.com/karpathy/minGPT) 的重写，更注重实用性而非教学价值。项目仍在积极开发中，目前 `train.py` 可以在 OpenWebText 上复现 GPT-2（124M），在单台 8×A100 40GB 节点上训练约 4 天即可完成。代码本身朴实易读：`train.py` 是约 300 行的样板训练循环，`model.py` 是约 300 行的 GPT 模型定义，还可以选择加载 OpenAI 的 GPT-2 权重。就这么简单。

![repro124m](assets/gpt2_124M_loss.png)

因为代码如此简单，所以很容易按需修改、从零训练新模型，或微调预训练检查点（例如目前可作为起点的最大模型是 OpenAI 的 GPT-2 1.3B）。

## 安装

```
pip install torch numpy transformers datasets tiktoken wandb tqdm
```

依赖：

- [pytorch](https://pytorch.org) <3
- [numpy](https://numpy.org/install/) <3
-  `transformers` 用于 Hugging Face transformers <3（加载 GPT-2 检查点）
-  `datasets` 用于 Hugging Face datasets <3（下载并预处理 OpenWebText）
-  `tiktoken` 用于 OpenAI 的快速 BPE 代码 <3
-  `wandb` 用于可选的日志记录 <3
-  `tqdm` 用于进度条 <3

## 快速开始

如果你不是深度学习专业人士，只是想感受一下魔法、上手试试，最快的入门方式是在莎士比亚作品上训练一个字符级 GPT。首先，我们把它下载成一个（1MB 的）文件，并将原始文本转换成一大串整数：

```sh
python data/in/shakespeare_char/prepare.py
```

这会在该数据目录下生成 `train.bin` 和 `val.bin`。现在可以训练你的 GPT 了。模型大小很大程度上取决于你系统的计算资源：

**我有 GPU**。太好了，我们可以用 [config/train_shakespeare_char.py](config/train_shakespeare_char.py) 配置文件中的设置，快速训练一个迷你 GPT：

```sh
python train.py config/train_shakespeare_char.py
```

如果你看一眼这个配置，就会发现我们训练的 GPT 上下文长度最多 256 个字符、384 个特征通道，是一个 6 层 Transformer，每层有 6 个注意力头。在一张 A100 GPU 上，这次训练大约需要 3 分钟，最佳验证损失为 1.4697。根据配置，模型检查点会写入 `--out_dir` 指定的目录 `data/out/out-shakespeare-char`。因此训练结束后，我们可以把采样脚本指向该目录，从最佳模型采样：

```sh
python sample.py --out_dir=data/out/out-shakespeare-char
```

这会生成一些样本，例如：

```
ANGELO:
And cowards it be strawn to my bed,
And thrust the gates of my threats,
Because he that ale away, and hang'd
An one with him.

DUKE VINCENTIO:
I thank your eyes against it.

DUKE VINCENTIO:
Then will answer him to save the malm:
And what have you tyrannous shall do this?

DUKE VINCENTIO:
If you have done evils of all disposition
To end his power, the day of thrust for a common men
That I leave, to fight with over-liking
Hasting in a roseman.
```

哈哈 `¯\_(ツ)_/¯`。对一个在 GPU 上只训练了 3 分钟的字级模型来说，这还不错。如果换成在这个数据集上微调预训练的 GPT-2 模型，很可能会得到更好的结果（见后文的微调章节）。

**我只有一台 MacBook**（或其他廉价电脑）。别担心，我们仍然可以训练 GPT，只是要把规模调低一档。我建议安装最新前沿的 PyTorch nightly 版本（安装时[在这里选择](https://pytorch.org/get-started/locally/)），因为目前它很可能让你的代码更高效。不过即使没有它，一次简单的训练也可以像下面这样：

```sh
python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```

这里，由于我们在 CPU 而不是 GPU 上运行，必须同时设置 `--device=cpu`，并用 `--compile=False` 关闭 PyTorch 2.0 编译。这样评估得到的估计会更有噪声但更快（`--eval_iters=20`，从 200 降下来），上下文长度只有 64 个字符而不是 256 个，每次迭代的批次大小也只有 12 个样本而不是 64 个。我们还会使用一个小得多的 Transformer（4 层、4 个注意力头、128 的嵌入维度），并把迭代次数降到 2000（相应地，通常通过 `--lr_decay_iters` 让学习率衰减到 max_iters 附近）。因为网络非常小，我们也降低了正则化强度（`--dropout=0.0`）。这仍然只需要约 3 分钟，但损失只有 1.88，因此样本也更差，不过仍然很好玩：

```sh
python sample.py --out_dir=data/out/out-shakespeare-char --device=cpu
```
生成的样本大致如下：

```
GLEORKEN VINGHARD III:
Whell's the couse, the came light gacks,
And the for mought you in Aut fries the not high shee
bot thou the sought bechive in that to doth groan you,
No relving thee post mose the wear
```

在 CPU 上花约 3 分钟就能达到这个效果，已经能看出一点正确的字符级神韵了。如果你愿意等更久，可以随意调整超参数、增大网络规模、增加上下文长度（`--block_size`）和训练时长等。

最后，在 Apple Silicon MacBook 上并使用较新的 PyTorch 版本时，请务必加上 `--device=mps`（“Metal Performance Shaders”的缩写）；这样 PyTorch 会使用片上 GPU，可以*显著*加速训练（2-3 倍），并允许你使用更大的网络。更多信息见 [Issue 28](https://github.com/karpathy/nanoGPT/issues/28)。

## Web 控制台

这个仓库附带一个本地 Web 控制台，可以启动/停止训练、实时查看 loss 和日志、准备数据集、管理检查点，以及从检查点采样。训练和采样都作为独立子进程运行，关闭浏览器不会中断训练。

```sh
./start_web.sh
```

然后打开 <http://127.0.0.1:8000>。脚本会自动选择 Python 环境、检查依赖并寻找可用端口；也可以手动运行 `python web/server.py --port 8000`。控制台默认只监听本机。详细说明见 [web/README.md](web/README.md)。

## 复现 GPT-2

更严肃的深度学习从业者可能更想复现 GPT-2 的结果。那我们就开始吧——首先对数据集做 tokenize，这里用的是 [OpenWebText](https://openwebtext2.readthedocs.io/en/latest/)，它是对 OpenAI（未公开的）WebText 的开源复现：

```sh
python data/in/openwebtext/prepare.py
```

这会下载并 tokenize [OpenWebText](https://huggingface.co/datasets/openwebtext) 数据集。它会生成 `train.bin` 和 `val.bin`，其中以原始 uint16 字节的形式保存着一条连续的 GPT2 BPE token id 序列。然后就可以开始训练了。要复现 GPT-2（124M），你至少需要一台 8×A100 40GB 节点，并运行：

```sh
torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py
```

这会使用 PyTorch 分布式数据并行（DDP）运行约 4 天，损失降到约 2.85。刚在 OWT 上评估的 GPT-2 模型验证损失约为 3.11，但如果对它进行微调，损失会降到约 2.85 的水平（由于明显的数据域差距），这样两个模型就大致持平了。

如果你处在集群环境中，并且有幸拥有多个 GPU 节点，可以让 GPU 火力全开，例如跨 2 个节点这样运行：

```sh
# 在第一个（主）节点上运行，示例 IP 为 123.456.123.456：
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
# 在工作节点上运行：
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
```

最好先对你的节点间互联性能做一次基准测试（例如 iperf3）。特别是，如果你没有 Infiniband，还要在上述启动命令前加上 `NCCL_IB_DISABLE=1`。多节点训练可以跑起来，但很可能*慢如爬行*。默认情况下，检查点会定期写入 `--out_dir`。我们可以直接运行 `python sample.py` 从模型中采样。

最后，如果想在单张 GPU 上训练，直接运行 `python train.py` 脚本即可。看看它所有的参数，脚本力求做到非常可读、易改和透明。你很可能需要根据自己的需求调整其中一些变量。

## 基线

OpenAI 的 GPT-2 检查点让我们可以为 OpenWebText 建立一些基线。我们可以这样得到这些数字：

```sh
$ python train.py config/eval_gpt2.py
$ python train.py config/eval_gpt2_medium.py
$ python train.py config/eval_gpt2_large.py
$ python train.py config/eval_gpt2_xl.py
```

并观察训练集和验证集上的以下损失：

| 模型 | 参数量 | 训练损失 | 验证损失 |
| ------| ------ | ---------- | -------- |
| gpt2 | 124M         | 3.11  | 3.12     |
| gpt2-medium | 350M  | 2.85  | 2.84     |
| gpt2-large | 774M   | 2.66  | 2.67     |
| gpt2-xl | 1558M     | 2.56  | 2.54     |

但必须注意，GPT-2 是在（已关闭、从未公开的）WebText 上训练的，而 OpenWebText 只是对这个数据集尽力而为的开源复现。这意味着存在数据集域差距。确实，拿 GPT-2（124M）检查点在 OWT 上直接微调一段时间，损失就能降到约 2.85。这样就成为复现方面更合适的基线。

## 微调

微调与训练没有本质区别，我们只需要确保从预训练模型初始化，并用较小的学习率训练。要看一个在新文本上微调 GPT 的例子，请进入 `data/in/shakespeare` 并运行 `prepare.py`，它会下载 tiny shakespeare 数据集，并使用 GPT-2 的 OpenAI BPE tokenizer 将其转换为 `train.bin` 和 `val.bin`。与 OpenWebText 不同，这一步几秒钟就能跑完。微调耗时可能非常短，例如在单张 GPU 上只需几分钟。运行一个微调示例：

```sh
python train.py config/finetune_shakespeare.py
```

这会加载 `config/finetune_shakespeare.py` 中的配置参数覆盖（不过我并没有怎么调它们）。基本上，我们通过 `init_from` 从 GPT2 检查点初始化，然后照常训练，只是时间更短、学习率更小。如果内存不够，可以尝试减小模型规模（可选值为 `{'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}`），或者减小 `block_size`（上下文长度）。最佳检查点（验证损失最低）会按照配置文件保存在 `out_dir` 目录中，例如默认的 `data/out/out-shakespeare`。然后你可以运行 `sample.py --out_dir=data/out/out-shakespeare`：

```
THEODORE:
Thou shalt sell me to the highest bidder: if I die,
I sell thee to the first; if I go mad,
I sell thee to the second; if I
lie, I sell thee to the third; if I slay,
I sell thee to the fourth: so buy or sell,
I tell thee again, thou shalt not sell my
possession.

JULIET:
And if thou steal, thou shalt not sell thyself.

THEODORE:
I do not steal; I sell the stolen goods.

THEODORE:
Thou know'st not what thou sell'st; thou, a woman,
Thou art ever a victim, a thing of no worth:
Thou hast no right, no right, but to be sold.
```

哇哦，GPT，你这是在往黑暗的方向走啊。我并没有认真调配置里的超参数，欢迎自己尝试！

## 采样 / 推理

使用 `sample.py` 脚本，可以从 OpenAI 发布的预训练 GPT-2 模型采样，也可以从你自己训练的模型采样。例如，下面是从可用的最大模型 `gpt2-xl` 采样的方法：

```sh
python sample.py \
    --init_from=gpt2-xl \
    --start="What is the answer to life, the universe, and everything?" \
    --num_samples=5 --max_new_tokens=100
```

如果你想从自己训练的模型采样，用 `--out_dir` 把代码指向正确的目录即可。你也可以用文件中的文本作为提示词，例如 ```python sample.py --start=FILE:prompt.txt```。

## 效率说明

对于简单的模型基准测试和性能分析，`bench.py` 可能会很有用。它和 `train.py` 训练循环的核心部分完全一样，只是省略了许多其他复杂逻辑。

请注意，代码默认使用 [PyTorch 2.0](https://pytorch.org/get-started/pytorch-2.0/)。在撰写本文时（2022 年 12 月 29 日），这使得 nightly 版本中可以使用 `torch.compile()`。这一行代码带来的提升非常明显，例如将每次迭代时间从约 250ms 降到 135ms。PyTorch 团队干得漂亮！

## 待办事项

- 研究并添加 FSDP 以替代 DDP
- 在标准评测上评估零样本困惑度（例如 LAMBADA？HELM？等）
- 改进微调脚本，我觉得这些超参数不太好
- 规划训练期间批次大小的线性增长
- 引入其他嵌入方式（rotary、alibi）
- 我认为可以把优化器缓冲区从检查点的模型参数中分离出来
- 增加网络健康相关的日志（例如梯度裁剪事件、梯度幅值）
- 再做一些关于更好初始化等的调查

## 故障排除

请注意，本仓库默认使用 PyTorch 2.0（即 `torch.compile`）。它相当新且仍是实验性的，尚未在所有平台上可用（例如 Windows）。如果你遇到相关错误信息，可以尝试加上 `--compile=False` 参数来禁用它。这会让代码变慢，但至少能跑起来。

如果你想了解本仓库、GPT 和语言建模的一些背景，可以看看我的 [Zero To Hero 系列](https://karpathy.ai/zero-to-hero.html)。特别是，如果你已经有一些语言建模基础，[GPT 视频](https://www.youtube.com/watch?v=kCc8FmEb1nY)很受欢迎。

如有更多问题/讨论，欢迎来 Discord 上的 **#nanoGPT** 频道：

[![](https://dcbadge.vercel.app/api/server/3zy8kqD9Cp?compact=true&style=flat)](https://discord.gg/3zy8kqD9Cp)

## 致谢

所有 nanoGPT 实验都由 [Lambda labs](https://lambdalabs.com) 的 GPU 提供算力，这是我最喜欢的云 GPU 提供商。感谢 Lambda labs 对 nanoGPT 的赞助！
