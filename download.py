import torch
from modelscope import snapshot_download

# model_dir = snapshot_download('qwen/Qwen-7B-Chat', cache_dir='/root/autodl-tmp', revision='v1.1.4')

model_dir = snapshot_download('Qwen/Qwen3-8B', cache_dir='/root/autodl-tmp')

print(f"模型下载完成，保存路径为：{model_dir}")