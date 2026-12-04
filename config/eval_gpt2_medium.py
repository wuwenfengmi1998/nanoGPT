# 评估基础版 gpt2
# n_layer=24, n_head=16, n_embd=1024
# 350M 参数
batch_size = 8
eval_iters = 500 # 使用更多迭代以获得好的估计
eval_only = True
wandb_log = False
init_from = 'gpt2-medium'
