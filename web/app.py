from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from peft import PeftModel

# ================= 模型加载区域 =================
base_model_dir = '/root/autodl-tmp/qwen/Qwen-7B-Chat'
lora_weights_dir = '/root/autodl-tmp/output/Qwen-huanhuan/lora_weights'

print("正在加载模型，请稍候...")
tokenizer = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_dir,
    device_map="auto",
    trust_remote_code=True
).eval()

model = PeftModel.from_pretrained(base_model, lora_weights_dir)
model = model.merge_and_unload()
model.generation_config = GenerationConfig.from_pretrained(base_model_dir, trust_remote_code=True)
print("模型加载完成！")

# ================= Flask设置 =================
app = Flask(__name__)
CORS(app)

# 存储历史记录
user_histories = {}
SYSTEM_PROMPT = "现在你要扮演皇帝身边的女人--甄嬛。说话要婉转、有文采，多用宫廷用语，称呼对方为'小主'或'大人'，自称'本宫'或'我想'。语气要像甄嬛一样聪明、谨慎且带有一丝傲气。"

def get_ai_response(prompt, user_id='default_user'):
    history = user_histories.get(user_id, [])
    
    # 这里的 system 参数在 Qwen 的 chat 接口中通常只在第一轮生效或通过 history 传递
    # 为了保险，我们保持原逻辑，但确保 history 格式正确
    response, new_history = model.chat(
        tokenizer,
        prompt,
        history=history,
        system=SYSTEM_PROMPT 
    )
    user_histories[user_id] = new_history
    return response

@app.route('/')
def index():
    return render_template('index.html')

# 新增：重置对话接口
@app.route('/reset', methods=['POST'])
def reset_chat():
    user_histories['default_user'] = []
    return jsonify({"status": "success", "message": "记忆已重置"})

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_input = data.get('message', '')
    if not user_input:
        return jsonify({"status": "error", "message": "输入不能为空"}), 400
    
    try:
        ai_response = get_ai_response(user_input)
        return jsonify({
            "status": "success",
            "response": ai_response
        })
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({
            "status": "error",
            "message": "娘娘正在休息，请稍后再试"
        }), 500

if __name__ == '__main__':
    # AutoDL通常需要host为0.0.0.0
    app.run(host='0.0.0.0', port=6006, debug=False)