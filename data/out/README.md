# data/out

所有训练输出和运行记录都放在这里，目录内容默认被 `.gitignore` 忽略。

常见结构：

```text
data/out/
├── out-shakespeare-char/
│   └── ckpt.pt
├── out-smoke/
│   └── ckpt.pt
└── runs/
    └── <run-id>/
        ├── meta.json
        ├── metrics.jsonl
        └── train.log
```

语料和 `prepare.py` 放在 `data/in/`。
