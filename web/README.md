# nanoGPT Web 控制台

一个本地运行的 nanoGPT 管理界面：启动/停止训练、实时查看 loss 和日志、准备数据集、管理检查点，以及从检查点采样。

- 后端：FastAPI + SSE
- 前端：原生 HTML / CSS / JavaScript（无 npm、无构建步骤）
- 不修改 `train.py` / `sample.py` / `model.py` 的核心逻辑
- 训练和采样都作为独立子进程运行；关闭浏览器不会停止训练

## 启动

在项目根目录一键启动：

```bash
./start_web.sh
```

脚本会自动选择 `gsv` 环境的 Python、检查依赖、寻找可用端口（默认 8000，被占用时尝试 8001-8010），并在服务就绪后打开浏览器。按 `Ctrl+C` 停止。

macOS 上也可以直接在 Finder 双击 `start_web.command`。

常用参数：

```bash
./start_web.sh --port 8010      # 指定端口
./start_web.sh --no-browser     # 不自动打开浏览器
NANOGPT_PYTHON=/path/to/python ./start_web.sh
```

手动启动方式：

```bash
cd /path/to/nanoGPT
python web/server.py --port 8000
```

当前这台 Mac 使用 `gsv` conda 环境，可以这样启动：

```bash
cd /Users/kevin/Documents/prj/nanoGPT
/opt/homebrew/Caskroom/miniforge/base/envs/gsv/bin/python web/server.py --port 8000
```

然后打开 <http://127.0.0.1:8000>。

控制台默认只监听 `127.0.0.1`，没有鉴权，不建议暴露到公网。

依赖：

- `fastapi`
- `uvicorn`
- `psutil`（可选，用于显示内存信息）

`gsv` 环境中这些依赖已经存在。如果换到其他环境，可以安装：

```bash
pip install fastapi uvicorn psutil
```

## 功能

### 训练

- 选择 `config/*.py`，表单方式覆盖常用超参数
- 自动适配本机设备（MPS / CUDA / CPU），MPS 下自动关闭 `torch.compile`
- 新运行的 `out_dir` 默认带时间戳，避免覆盖已有检查点
- 启动 / 停止 / 从检查点继续训练
- 同时只允许一个训练任务，避免显存争抢
- 实时 loss 曲线、训练进度、吞吐量、估算算力、日志
- 如果 `max_iters < eval_interval`，训练预览会提示本次不会保存检查点
- 运行记录保存在 `data/out/runs/`，刷新页面或重启服务后仍可查看

### 采样

- 自动扫描 `data/out`（以及根目录旧的 `out-*`）下的 `ckpt.pt`
- 读取 `data/in/<dataset>/meta.pkl` 支持字符级模型，否则回退 GPT-2 BPE
- 参数：prompt、样本数、最大新 token、temperature、top_k、seed、设备、dtype
- 独立推理子进程，不阻塞 Web 服务，支持取消

### 配置

- 查看和编辑 `config/*.py`
- 保存前做 Python 语法检查
- 显示静态解析出的配置键值
- 新建配置 / 另存为

### 数据集

- 显示 `data/in/*` 下的文件、token 数和准备状态
- 一键运行 `data/in/<name>/prepare.py`
- 准备任务复用运行日志和 SSE 推送
- OpenWebText 会检查磁盘空间并给出明确警告

### 检查点

- 展示 iter、best val loss、模型规模、数据集、分词器和文件大小
- 直接采样、从检查点续训
- 删除 `ckpt.pt` 前需要输入目录名确认

## 目录

```text
data/
├── in/                    # 语料和 prepare.py
│   ├── shakespeare_char/
│   ├── shakespeare/
│   └── openwebtext/
└── out/                   # 所有训练输出（gitignore）
    ├── out-shakespeare-char/
    │   └── ckpt.pt
    └── runs/              # 控制台运行记录
        └── <run-id>/
            ├── meta.json
            ├── metrics.jsonl
            └── train.log

web/
├── server.py          # FastAPI 应用、API、SSE
├── manager.py         # 训练/数据准备进程、日志解析、持久化
├── configlib.py       # 解析 config/*.py，构造 configurator.py 参数
├── checkpoints.py     # 检查点扫描与元数据缓存
├── datasets.py        # 数据集状态
├── sampling.py        # 采样任务管理
├── infer_worker.py    # 独立采样进程
├── static/            # 前端页面
└── tests/             # unittest 测试
```

## 实现说明

### 进程与日志

训练进程的 `stdout/stderr` 直接写入 `data/out/runs/<id>/train.log`，控制台只负责 tail 文件。这样即使 Web 服务重启或退出，训练也不会因为管道无人读取而阻塞。

服务启动时会扫描 `data/out/runs/`：

- 如果进程仍存活且命令行匹配，自动重新接管
- 如果进程已经结束，会根据退出码 / 日志内容标记为 `completed`、`stopped`、`failed` 或 `interrupted`

### 吞吐量与算力估算

界面展示的“估算算力”不是 MFU，也不是硬件峰值利用率，而是根据实际训练速度估算的模型计算量：

```text
tokens_per_sec = tokens_per_iter / (time_ms / 1000)
flops_per_token = 6 × 参数量 + 12 × n_layer × n_embd × block_size
TFLOPS = flops_per_token × tokens_per_sec / 1e12
```

参数量来自训练日志中的 `number of parameters`。因此这个数值可以跨设备比较，也不依赖硬编码的 A100 峰值。

界面不再展示 MFU；原始训练日志仍保留 nanoGPT 自己输出的 `mfu` 字段，方便调试，但不作为控制台指标。

### 停止训练

停止时向进程组发送 `SIGINT`，然后依次升级到 `SIGTERM` / `SIGKILL`。nanoGPT 只在 `eval_interval` 评估时保存检查点，因此停止可能丢失最近一段进度。

### SSE

`GET /api/runs/{id}/stream` 在连接时发送一个 `snapshot`（运行状态、最近日志、降采样后的指标），之后增量推送：

- `logs`
- `metrics`
- `state`
- `end`

前端在断线后会自动重连，并在重连时用新的 snapshot 重置图表和日志。

## 安全边界

- 控制台默认只监听本机，没有登录和权限系统
- 配置编辑器保存的是 Python 文件；训练启动时会执行它，只应使用可信配置
- 检查点读取使用 `torch.load(..., weights_only=True)`
- 输出目录、配置文件名、检查点路径都做了项目内路径校验
- 删除检查点不可恢复，界面要求输入目录名确认

## 测试

```bash
python -m unittest discover -s web/tests -v
```

测试覆盖配置解析、日志解析、任务状态、检查点路径校验和核心 API。

## 已知限制

- 只支持单进程训练；暂不提供 DDP / `torchrun` 的图形化启动
- 同一时间只允许一个训练任务
- 采样任务不持久化到磁盘，服务重启后无法恢复正在进行的采样
- 训练和采样共享 GPU / MPS，同时运行可能变慢
