# 将 openwebtext 数据集保存为用于训练的二进制文件。以下链接很有帮助：
# https://github.com/HazyResearch/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py

import os
from tqdm import tqdm
import numpy as np
import tiktoken
from datasets import load_dataset # huggingface 数据集库

# .map() 调用中的工作进程数
# 好用的数值大约是 CPU 核心数 // 2
num_proc = 8

# load_dataset() 调用中的工作进程数
# 最佳数值可能与上面的 num_proc 不同，因为它还取决于网络速度。
# 不过通常比 1 好
num_proc_load_dataset = num_proc

enc = tiktoken.get_encoding("gpt2")

if __name__ == '__main__':
    # 在 huggingface .cache 目录中占用 54GB，约 8M 篇文档（8,013,769）
    dataset = load_dataset("openwebtext", num_proc=num_proc_load_dataset)

    # owt 默认只包含 'train' 划分，所以创建一个测试划分
    split_dataset = dataset["train"].train_test_split(test_size=0.0005, seed=2357, shuffle=True)
    split_dataset['val'] = split_dataset.pop('test') # 将 test 划分重命名为 val

    # 结果如下：
    # >>> split_dataset
    # DatasetDict({
    #     train: Dataset({
    #         features: ['text'],
    #         num_rows: 8009762
    #     })
    #     val: Dataset({
    #         features: ['text'],
    #         num_rows: 4007
    #     })
    # })

    # 现在我们要对数据集做 tokenize。首先定义编码函数（gpt2 bpe）
    def process(example):
        ids = enc.encode_ordinary(example['text']) # encode_ordinary 会忽略任何特殊 token
        ids.append(enc.eot_token) # 添加文本结束 token，例如 gpt2 bpe 的 50256
        # 注意：我觉得 eot 应该加在前面而不是后面……嗯。不过它叫 "eot"……
        out = {'ids': ids, 'len': len(ids)}
        return out

    # 对数据集做 tokenize
    tokenized = split_dataset.map(
        process,
        remove_columns=['text'],
        desc="tokenizing the splits",
        num_proc=num_proc,
    )

    # 将每个数据集中的所有 id 拼接到一个可用于训练的大文件中
    for split, dset in tokenized.items():
        arr_len = np.sum(dset['len'], dtype=np.uint64)
        filename = os.path.join(os.path.dirname(__file__), f'{split}.bin')
        dtype = np.uint16 # （可以这样做，因为 enc.max_token_value == 50256 < 2**16）
        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
        total_batches = 1024

        idx = 0
        for batch_idx in tqdm(range(total_batches), desc=f'writing {filename}'):
            # 将样本按批次组合以加快写入
            batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy')
            arr_batch = np.concatenate(batch['ids'])
            # 写入 mmap
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        arr.flush()

    # train.bin 约 17GB，val.bin 约 8.5MB
    # train 约有 9B 个 token（9,035,582,198）
    # val 约有 4M 个 token（4,434,897）

    # 以后要读取 bin 文件，例如用 numpy：
    # m = np.memmap('train.bin', dtype=np.uint16, mode='r')
