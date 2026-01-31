import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from peft import PeftModel

# 加载基础模型
base_model_dir = '/root/autodl-tmp/qwen/Qwen-7B-Chat'
lora_weights_dir = './output/Qwen-huanhuan/lora_weights'  

# 加载tokenizer和原始模型
tokenizer = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_dir,
    device_map="auto",
    trust_remote_code=True
).eval()
# ========== 关键修改：加载Lora权重 ==========

# 方式2：如果保存的是Lora适配器（需取消注释）
model = PeftModel.from_pretrained(base_model, lora_weights_dir)   # 有用lora适配多个任务，然后训练合并lora权重的
model = model.merge_and_unload()  # 合并Lora权重到原模型, 这里也只是在内存上合并，较少适配器推理的延迟

# 必须设置generation_config的chat_format
model.generation_config = GenerationConfig.from_pretrained(base_model_dir, trust_remote_code=True)
# 测试对话
response, history = model.chat(tokenizer, "你是谁啊！", history=None, system="现在你要扮演皇帝身边的女人--甄嬛")
print("第一轮回复:", response)

response, history = model.chat(tokenizer, "你会法律吗大姐", history=history, system="现在你要扮演皇帝身边的女人--甄嬛")
print("第二轮回复:", response)

