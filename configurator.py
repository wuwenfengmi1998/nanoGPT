"""
穷人的配置器。可能是个糟糕的主意。用法示例：
$ python train.py config/override_file.py --batch_size=32
这会先运行 config/override_file.py，然后把 batch_size 覆盖为 32

这个文件中的代码会像下面这样从 train.py 中运行：
>>> exec(open('configurator.py').read())

所以它不是 Python 模块，只是把这段代码从 train.py 挪出去
这个脚本中的代码随后会覆盖 globals()

我知道大家不会喜欢这种做法，但我真的很讨厌配置的复杂性，
也讨厌在每个变量前都加上 config.。如果有人能想出更好的简单 Python 方案，我洗耳恭听。
"""

import sys
from ast import literal_eval

for arg in sys.argv[1:]:
    if '=' not in arg:
        # 假设它是配置文件的名称
        assert not arg.startswith('--')
        config_file = arg
        print(f"Overriding config with {config_file}:")
        with open(config_file) as f:
            print(f.read())
        exec(open(config_file).read())
    else:
        # 假设它是 --key=value 形式的参数
        assert arg.startswith('--')
        key, val = arg.split('=')
        key = key[2:]
        if key in globals():
            try:
                # 尝试对它求值（例如 bool、数字等）
                attempt = literal_eval(val)
            except (SyntaxError, ValueError):
                # 如果出错，就直接使用字符串
                attempt = val
            # 确保类型匹配
            assert type(attempt) == type(globals()[key])
            # 祈祷好运
            print(f"Overriding: {key} = {attempt}")
            globals()[key] = attempt
        else:
            raise ValueError(f"Unknown config key: {key}")
