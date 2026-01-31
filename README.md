# Chat-甄嬛：Qwen-7B LoRA 微调实战

本文是对datawhale的开源项目[Chat-甄嬛](https://github.com/datawhalechina/self-llm)学习笔记，一个基于 Qwen-7B 模型的 LoRA 微调实战项目，使用《甄嬛传》剧本中甄嬛的台词打造一个具有甄嬛语气风格的聊天机器人。
![示例](image/cover.png)
## 📖 项目简介

本项目是一个 **LLM 微调完整实战案例**，核心目标是：
- 利用 LoRA（Low-Rank Adaptation）技术对 Qwen-7B-Chat 模型进行高效微调
- 基于《甄嬛传》中甄嬛的台词和语句构建训练数据集
- 训练出一个具有甄嬛性格特征和说话风格的聊天机器人
- 通过 Web 界面进行交互体验


## 📁 项目结构

```
.
├── download.py              # 模型下载脚本
├── trans.py                 # 基座模型测试脚本
├── lora.py                  # LoRA 微调训练脚本
├── inference_Qwen7B.py      # 推理脚本
├── web/                     # Web 服务
│   ├── app.py              # Flask 应用程序
│   ├── static/             # 静态资源
│   └── templates/
│       └── index.html      # 前端界面
└── README.md
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 升级 pip
python -m pip install --upgrade pip

# 更换 PyPI 源（可选，加速安装）
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 安装依赖
pip install modelscope==1.9.5
pip install "transformers>=4.32.0" accelerate tiktoken einops scipy transformers_stream_generator==0.0.4 peft deepspeed
pip install transformers==4.35.2 datasets==2.10.1
pip install flask flask-cors torch
```

### 2. 下载基座模型

创建 `download.py` 并执行：
```python
from modelscope import snapshot_download

model_dir = snapshot_download(
    'qwen/Qwen-7B-Chat',
    cache_dir='./models',  # 根据需要调整路径
    revision='v1.1.4'
)
print(f"模型已下载到: {model_dir}")
```

运行脚本：
```bash
python download.py
```

### 3. 测试基座模型

```bash
python trans.py
```

### 4. 准备训练数据

准备格式为 JSON 的训练数据集，包含以下字段：
- `instruction`: 用户指令
- `input`: 额外输入（可为空）
- `output`: 期望输出（甄嬛的回复）

### 5. 启动 LoRA 微调

修改 `lora.py` 中的数据路径和模型路径，然后运行：
```bash
python lora.py
```

### 6. 推理与部署

#### 方案 A：命令行推理
```bash
python inference_Qwen7B.py
```

#### 方案 B：Web 服务
```bash
cd web
python app.py
```

然后在浏览器中访问 `http://127.0.0.1:5000` 进行交互。

## 💡 核心代码解析

### 数据处理 (`lora.py`)
```python
def process_func(example):
    # 构建模型输入格式
    instruction = tokenizer(
        f"<|im_start|>system\n现在你要扮演皇帝身边的女人--甄嬛.<|im_end|>\n"
        f"<|im_start|>user\n{example['instruction']}{example['input']}<|im_end|>\n",
        add_special_tokens=False
    )
    response = tokenizer(
        f"<|im_start|>assistant\n{example['output']}<|im_end|>\n",
        add_special_tokens=False
    )
    # 返回处理后的 input_ids, attention_mask, labels
```

### LoRA 配置 (`lora.py`)
```python
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["c_attn", "c_proj", "w1", "w2"],
    r=8,
    lora_alpha=32,
    lora_dropout=0.1
)
```

### Web 推理 (`web/app.py`)
- 加载微调后的 LoRA 权重
- 合并基座模型
- 提供 RESTful 接口
- 支持多用户对话历史管理

## 📊 训练超参数

| 参数 | 值 |
|-----|-----|
| 模型 | Qwen-7B-Chat |
| 微调方法 | LoRA |
| LoRA rank (r) | 8 |
| LoRA alpha | 32 |
| Batch Size | 8 |
| Learning Rate | 1e-4 |
| Epochs | 10 |
| Max Length | 384 |


## 📝 文档与笔记

详细的实战笔记和理论讲解请参考：[LLM微调代码实战.md](LLM微调代码实战.md)

涵盖内容：
- 微调的核心思路与心得
- 项目目标与设计理念
- 环境配置详细步骤
- 数据工程（最核心的难点）
- 完整的训练与推理流程

## ⚠️ 注意事项

1. **模型大小**：Qwen-7B 约 15GB，请确保足够的存储空间
2. **显存要求**：推荐 24GB+ 显存（如 RTX 4090、A100 等）；使用梯度检查点可降低至 10GB+
3. **数据质量**：数据质量 > 数据数量，高质量的少量数据比低质量的大量数据更有效
4. **模型路径**：修改脚本中的模型路径以匹配实际下载位置
5. **系统提示词**：根据具体角色调整系统提示词

## 🔧 常见问题

**Q: 如何降低显存占用？**
A: 在 `TrainingArguments` 中添加 `gradient_checkpointing=True`，将显存需求从 ~40GB 降低至 ~15-20GB。

**Q: 如何加快训练速度？**
A: 
- 增加 `batch_size` 和 `gradient_accumulation_steps`
- 使用 `DeepSpeed` 进行分布式训练
- 减少 `save_steps` 的频率

**Q: 训练效果不好怎么办？**
A: 检查以下几点：
- 数据质量和多样性
- 是否正确设置了系统提示词
- 学习率是否过高/过低
- 训练数据量是否足够

## 📚 参考资源
- [datawhale的开源项目 Chat-甄嬛](https://github.com/datawhalechina/self-llm)
- [Qwen 官方文档](https://github.com/QwenLM/Qwen)
- [PEFT 库文档](https://github.com/huggingface/peft)
- [LoRA 原论文](https://arxiv.org/abs/2106.09714)

## 📄 许可证

MIT License

## 🙋 贡献与反馈

欢迎 Issue 和 Pull Request！

---