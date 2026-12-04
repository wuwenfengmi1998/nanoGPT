# 训练一个迷你的字符级莎士比亚模型
# 适合在 MacBook 等设备上调试和玩耍

out_dir = 'data/out/out-shakespeare-char'
eval_interval = 250 # 保持较高频率，因为我们会过拟合
eval_iters = 200
log_interval = 10 # 不要打印得太频繁

# 我们预计会在这个小数据集上过拟合，所以只在验证损失改善时保存
always_save_checkpoint = False

wandb_log = False # 喜欢的话可以通过命令行覆盖
wandb_project = 'shakespeare-char'
wandb_run_name = 'mini-gpt'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256 # 最多 256 个先前字符的上下文

# 迷你 GPT 模型 :)
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

learning_rate = 1e-3 # 迷你网络可以承受稍微高一点的学习率
max_iters = 5000
lr_decay_iters = 5000 # 通常设置为与 max_iters 相等
min_lr = 1e-4 # 通常是 learning_rate / 10
beta2 = 0.99 # 调大一点，因为每次迭代的 token 数量很少

warmup_iters = 100 # 可能不是特别必要

# 在 MacBook 上还要加上
# device = 'cpu'  # 仅在 CPU 上运行
# compile = False # 不要对模型使用 torch compile
