# 实战笔记：基于 Qwen-7B LoRA 微调“Chat-甄嬛”
> 📌 **GitHub 项目地址**：[甄嬛robot](https://github.com/worlds3/zhenhuan-robot)  
> 欢迎 Star ⭐ 和 Fork，一起探索 LLM 微调的实战之道！
## 🧠 核心思路与心得（写在前面）

在开始敲代码之前，先整理一下关于 LLM 微调的个人理解。不同于图像分类任务（目标纯粹是追求 Accuracy 或 Precision/Recall），LLM 微调是一个**“半艺术半工程”**的过程：

1. **量化指标仅供参考**：Loss、PPL（困惑度）、BLEU 等指标只能反映模型拟合数据的程度，不能完全代表模型“变聪明了”或“语气像了”。
2. **数据质量 > 数量，但量级是基础**：数据的多样性和质量确实最重要，但前提是数据量要能支撑起这种多样性（勉强能训练的量级）。
3. **数据工程的性价比**：
   - **纯人工**：太耗时耗力，不可持续。
   - **纯自动**：落地的质量比较不好。
   - **半自动（最佳实践）**：使用自动化工具（如 EasyDataSet）进行初筛和生成，配合人工/脚本微调。这是目前性价比最高的状态。
4. **评测的艺术**：人的感觉很主观，但也很重要。如何准备高质量的测试问题（Test Prompts）来探测模型的边界，本身就是一门学问。

## 1. 项目目标

以 datawhale的开源项目[Chat-甄嬛](https://github.com/datawhalechina/self-llm) 为例子训练一个 **Chat-甄嬛**，利用《甄嬛传》剧本中所有关于甄嬛的台词和语句，基于 Qwen-7B 进行 **LoRA 微调**，打造一个模仿甄嬛语气的聊天机器人。

> **💡【为什么是 LoRA？】**
> 在实际生产环境中，全量微调（Full Fine-tuning）一个 7B 以上的模型不仅需要昂贵的 A100 集群，还容易导致模型“灾难性遗忘”（即学了甄嬛的语气，忘了通用的知识）。
> **LoRA (Low-Rank Adaptation)** 的本质是在大模型原有的参数旁“外挂”两个很小的矩阵（A和B）。我们只训练这两个小矩阵（参数量通常<1%），既大幅降低了显存需求（消费级显卡可跑），又保留了基座模型的通用能力。这是目前工业界性价比最高的微调方案。

## 2. 环境与模型准备

### 2.1 环境配置

首先 pip 换源并安装必要的依赖库

```shell
# 升级pip
python -m pip install --upgrade pip
# 更换 pypi 源加速库的安装
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.9.5
pip install "transformers>=4.32.0" accelerate tiktoken einops scipy transformers_stream_generator==0.0.4 peft deepspeed
```

### 2.2 模型下载

使用 modelscope 中的snapshot_download函数下载 Qwen-7B-Chat 模型，第一个参数为模型名称，参数cache_dir为模型的下载路径。

在代码路径下新建 download.py 文件并在其中输入以下内容，download.py执行下载，模型大小为 15 GB，下载模型大概需要 10~20 分钟。

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
from modelscope import GenerationConfig
model_dir = snapshot_download('qwen/Qwen-7B-Chat', cache_dir='/root/autodl-tmp', revision='v1.1.4') # cache_dir为父目录
```

### 2.3 基座模型测试

微调前，先确认基座模型能正常工作。新建 trans.py，测试下载的模型。

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

model_dir = '/root/autodl-tmp/qwen/Qwen-7B-Chat'
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto", trust_remote_code=True).eval()
# Specify hyperparameters for generation
model.generation_config = GenerationConfig.from_pretrained(model_dir, trust_remote_code=True) # 可指定不同的生成长度、top_p等相关超参

# 第一轮对话 1st dialogue turn
response, history = model.chat(tokenizer, "你好", history=None)
print(response)
# 你好！很高兴为你提供帮助。

# 第二轮对话 2nd dialogue turn
response, history = model.chat(tokenizer, "给我讲一个年轻人奋斗创业最终取得成功的故事。", history=history)
print(response)
# 这是一个关于一个年轻人奋斗创业最终取得成功的故事。
# 故事的主人公叫李明，他来自一个普通的家庭，父母都是普通的工人。从小，李明就立下了一个目标：要成为一名成功的企业家。
# 为了实现这个目标，李明勤奋学习，考上了大学。在大学期间，他积极参加各种创业比赛，获得了不少奖项。他还利用课余时间去实习，积累了宝贵的经验。
# 毕业后，李明决定开始自己的创业之路。他开始寻找投资机会，但多次都被拒绝了。然而，他并没有放弃。他继续努力，不断改进自己的创业计划，并寻找新的投资机会。
# 最终，李明成功地获得了一笔投资，开始了自己的创业之路。他成立了一家科技公司，专注于开发新型软件。在他的领导下，公司迅速发展起来，成为了一家成功的科技企业。
# 李明的成功并不是偶然的。他勤奋、坚韧、勇于冒险，不断学习和改进自己。他的成功也证明了，只要努力奋斗，任何人都有可能取得成功。

# 第三轮对话 3rd dialogue turn
response, history = model.chat(tokenizer, "给这个故事起一个标题", history=history)
print(response)
# 《奋斗创业：一个年轻人的成功之路》
```

需要根据自己的代码目录更换环境，运行后能回答问题就没问题

![image-20251201143728590](C:\Users\0000\AppData\Roaming\Typora\typora-user-images\image-20251201143728590.png)

## 3. 数据工程（核心难点）

### 3.1 补充环境

微调训练需要额外的库：

```python
pip install transformers==4.35.2
pip install peft==0.4.0
pip install datasets==2.10.1
pip install accelerate==0.20.3
pip install tiktoken
pip install transformers_stream_generator
```

### 3.2 深度理解：SFT数据构建

在开始构建数据前，我们需要厘清几个常被混淆的概念。在 SFT (Supervised Fine-Tuning) 的大框架下，我们根据**微调的目的**将其细分为两个既独立又常常结合的子集：指令微调（IT）和领域微调（DSFT），它们不是互斥的，是 **格式与内容** 的关系。其实大多数都不用用区分这么细，因为在微调的时候肯定是一方面学习领域表达术语、逻辑等内容，一方面也要约束模型输出的格式。我们这里的**甄嬛体微调**赋予模型“甄嬛人格”并遵循指令

#### （1）指令微调（Instruction Tuning）：

| **维度**     | **描述**                                                     | **核心目标**                                                 |
| ------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **目的**     | 培养模型**遵循指令**、**理解用户意图**、按照指定的格式输出的能力。 | 让模型**“听得懂话”**、**“按要求做事”**。                     |
| **关注点**   | **交互格式**、**逻辑结构**、**约束遵循**。                   | 是否能按 JSON 输出、是否能按照步骤推理、是否能进行多轮对话。 |
| **核心地位** | **LLM 微调的核心**。它是模型从基础大模型（Base Model）进化到 AI 助手的关键。 | 即使是领域微调，也需要依赖指令微调的能力作为**操作接口**。   |

- 格式：

```python
{
  "instruction": "回答用户问题，仅输出数字。",
  "input": "1+1等于几？",
  "output": "2"
}
```


这是 Qwen-7B-Chat 这种 Chat 模型的关键能力来源。

#### （2）领域微调（Domain SFT）

   - **目的：** 注入领域习惯、术语和逻辑，让模型学会某领域的风格、术语和表达方式。换句话说：**领域微调决定“模型像谁说话、懂什么领域”。**

   - **误区警示：** **SFT 对“注入海量知识”的效果其实很有限。** 如果你有1G的飞机维修手册 PDF，光靠 SFT，模型很难把所有维修参数背下来且不产生幻觉。

   - **正确认知：** SFT 更多是学会“飞机维修专家的说话语气、术语的使用、推理的逻辑”。真正要注入海量知识，通常需要 **CPT（增量/继续预训练）** 或者更实际的 **RAG（检索增强生成）**。SFT 在这里的角色是让模型更擅长配合 RAG 系统。

     > 💡**【SFT与RAG】**
     >
     > 个人理解其实做SFT其实和RAG是相辅相成、互为一体的，都需要从拿到的语料中清洗出来高质量的数据。**真实项目里面拿到的语料一定是五花八门的**，数据格式可能有PDF、word、TXT、Markdown，xlsx更麻烦的是图片/图片型PDF（甚至还有水印）。语料中又会有公式，表格等等，不限于简单的纯文本。
     >
     > 面对这种复杂的语料、怎么从得到纯文本、公式、图片怎么处理、如何切出语义连续的文本块以供使用，**这些问题无论做RAG还是SFT都是要共同面对一的**，目标就是切出来长度合适、语义连续的文本块，RAG对文本块进行向量化入库，SFT需要用这个文本块做指令对，这个过程纯人工的工作量太浩大了， 而目前现成的工具一套式流程做出来的数据质量肯定是不佳的，所以还是要会到半工具半人工校正的方式。

### 3.3 数据构建策略：从“剧本”到“指令”

LLM 微调的核心是 **指令微调（Instruction Tuning）**。我们需要将原始剧本转化为 Instruction - Input - Output 的格式。

 **对于本项目，由于数据源主要是剧本台词，结构相对简单（角色--台词)：**

```
第2幕
（退朝，百官散去）
官员甲：咱们皇上可真是器重年将军和隆科多大人。
官员乙：隆科多大人，恭喜恭喜啊！您可是国家的大功臣啊！
官员丙：年大将军，皇上对你可是垂青有加呀！
官员丁：年大人，您可是皇上的股肱之臣哪！
苏培盛（追上年羹尧）：年大将军请留步。大将军——
年羹尧：苏公公，有何指教？
苏培盛：不敢。皇上惦记大将军您的臂伤，特让奴才将这秘制的金创药膏交给大人，叫您使用。
```

**处理逻辑（Regex/脚本）：**

1. 提取角色和对话内容。
2. 构建对话流。
3. 转换为 JSON 训练格式。

每一句都有人物及对应的台词，所以就可以很简单的**正则匹配**就将这些数据处理成对话的形式，如下：

```json
[
    {"rloe":"官员甲", "content":"咱们皇上可真是器重年将军和隆科多大人。"},
    {"rloe":"官员乙", "content":"隆科多大人，恭喜恭喜啊！您可是国家的大功臣啊！"},
    {"rloe":"官员丙", "content":"年大将军，皇上对你可是垂青有加呀！"},
    {"rloe":"官员丁", "content":"年大人，您可是皇上的股肱之臣哪！"},
    {"rloe":"苏培盛", "content":"年大将军请留步。大将军——"},
    ...
]
```

最后再把这种对话QA将其整理成 `json` 格式的数据，构造纯 QA 风格，这里的input也是可以省略的，直接用instruction做输入，因为这里是微调出一个甄嬛风格的聊天助手，本质是要一个QA对学习说话风格。

```json
[
    {
        "instruction": "现在你要扮演皇帝身边的女人--甄嬛",
        "input": "你是谁？",
        "output": "家父是大理寺少卿甄远道。"
    },
    {
        "instruction": "小姐，别的秀女都在求中选，唯有咱们小姐想被撂牌子...",
        "input": "",
        "output": "嘘——都说许愿说破是不灵的。"
    }
]
```

> 【为什么input字段可以留空？】
>
> 在标准的 Alpaca 训练格式中，Instruction 代表任务指令，Input 代表任务处理的对象（上下文），Output 是答案。例如：“把这句话翻译成英文”（Instruction）+ “今天天气真好”（Input）。
>
> 但这个跟选择微调的模型有关，在输入到模型中去时会转换为ChatML格式，这个也是比较主流的格式，Qwen-chat系列中用的就是这个，而Llama 2 Chat就不同，需要按照选择的模型进行处理：
>
> ```json
> # ChatML格式
> |system|>
> You are Qwen, created by Alibaba Cloud. You are a helpful assistant.(qwen的默认系统提示词) 可以修改为“在你要扮演皇帝身边的女人--甄嬛”
> <|user|>
> 小姐，别的秀女都在求中选，唯有咱们小姐想被撂牌子...
> <|assistant|>
> 嘘——都说许愿说破是不灵的。
> ```
>
> ```json
> # Llama 2 Chat的格式
> <s>[INST] <<SYS>>
> You are a helpful assistant.
> <</SYS>>
> 
> 你好 [/INST]
> ```
>
> 而ChatML格式在处理的时候，会把instruction + input拼接到 user prompt中去。 所以其实某个字段留空并不影响，只要能表述清楚意思即可。在训练的时候，直接设置system prompt为要扮演的角色，所以直接使用甄嬛的QA对，让模型学习这个对话的风格语气即可达到微调的效果。在下面的训练代码中也有所体现。

### 3.4 补充内容---如何从复杂语料中构建高质量数据集？

大部分教程直接提供现成的数据集，**包括我们目前的案例也是直接给出的微调数据的json文件，这里附录会说明如何使用社区中维护的非常不错的工具来做初版的数据集，这里先只说思路**。

> 在真实的落地项目中，我们面对的往往是堆积如山的 PDF、Word、Markdown复杂语料。**数据准备往往占据了 70% 的工作量，且数据质量直接决定微调效果的上限。**各种微调方法主要是节省显存的工程手段，数据才是灵魂。

**问题：**完全人工标注质量高但太慢，时间和精力消耗太高；完全自动化（丢给GPT直接生成或者用集成的工具）容易产生幻觉或逻辑断层，生成数据的质量堪忧， 针对不同场景，可以尝试不同的构建方法：

#### **方案一：开源神器[EasyDataSet](https://docs.easy-dataset.com/)**

> 💡【工具优势】
>
> 1. **集成 MinerU：** 它内置了强大的 PDF 解析能力（基于 MinerU），即使是带有复杂公式、表格甚至扫描图片的 PDF 也能较好地转化为 Markdown。
> 2. **提供常用分块：** 将长文档切分成适合模型阅读的片段。
> 3. **内置 LLM 校正：** 它不仅仅是提取文本，还能调用大模型对提取内容进行清洗、**QA 对生成**。

这个工具已经是llm微调社区中维护的非常好的一个工具，在没有追求特别高质量的数据情况下，可以先选用这个工具作为demo，后续再进行人工的调整。

1. **工具辅助**：使用 **EasyDataSet** 等工具集成 **MinerU（解析PDF）**+ LLM（清洗切分），快速生成初版数据。
2. **人工/脚本介入**：
   - **正则清洗**：去除剧本中的动作描写（如“转身离去”），只保留对话。
   - **坏例剔除**：人工快速浏览，删掉逻辑不通的自动生成样本。
   - **CoT 增强**：对于复杂的领域知识，**需人工手写少量“思维链”样本作为种子，再让大模型模仿生成**。

#### **方案二：利用各种工具搭建自己的处理的PipeLine**

对数据质量有更高要求，或者 EasyDataSet 无法满足特定的复杂文档，则可以拆解使用不同的工具，自己搭建一个更精细的 Pipeline：

1. **高精度解析：** 单独使用**MinerU** 或其他的OCR、专业文档转换工具，将复杂语料（保留标题层级、表格结构）转为高质量 Markdown。

2. **多模态理解：** 对于文档中的工程图、流程图，利用 **Qwen2.5-VL** 或 **GPT-4o** 进行视觉理解并生成文字描述。

3. **自定义切块**：根据自己的需求和业务逻辑，定制化的用脚本实现切块的逻辑

4. **数据生成：**

   编写合适的 Prompt，让最强模型（Claude 4.5 Sonnet / Gemini3 Pro等等）基于文档切片执行以下任务：

   - 提取最有价值的 10~25 个问题对（覆盖从初级到专家难度）。
   - 生成包含 **思维链 (CoT)** 的详细答案。
   - 输出严格的 JSON 格式数据，最后人工再检查。

## 4. 模型训练和推理

### 4.1 模型训练

这一步，**使用peft库来实现lora微调基本是模板式的代码**，修改路径后直接训练即可。

> 【补充Lora实战中的细节，模型最终输入形式】
>
> 模型无法直接理解 JSON，我们需要将其转换成模型训练时的**Prompt Template（模版格式）并进行 Tokenization（分词）**。正如上所说，Qwen-7B使用的是Chat-ML格式。代码把 instruction 和 input 拼在一起，变成**用户说的话**。同时，它修改了 system prompt为甄嬛人设，得到如下的模板格式
>
> ```
> <|im_start|>system
> 现在你要扮演皇帝身边的女人--甄嬛.<|im_end|>
> <|im_start|>user
> 小姐，别的秀女都在求中选，唯有咱们小姐想被撂牌子，菩萨一定记得真真儿的——<|im_end|>
> <|im_start|>assistant
> 嘘——都说许愿说破是不灵的。<|im_end|>
> <|endoftext|>
> ```
>
> 再进行编码输入到模型里面中，具体的流程举个例子：
>
> 原始数据 (Alpaca): 
>
> Instruction: "你好"
>
>  Input: "" 
>
> Output: "我是甄嬛" 
>
> 处理过程: 
>
> 1. 格式化 (Format):   "<|im_start|>system\n你要扮演甄嬛<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n我是甄嬛<|im_end|>" 
> 2. 编码 (Tokenize):   Input_ids: [System IDs] + [User IDs] + [Assit IDs]    
> 3. 制作标签 (Labeling):   Labels:    [-100, ..., -100] + [-100, ..., -100] + [Assit IDs]    (System部分不学)     (User部分不学)      (只学Output) 
> 4. 输入模型 (Training):   Model(input_ids) -> 计算出的 Logits   Loss(Logits, Labels) -> 只有 Assit 部分产生 Loss -> 反向传播

~~~python
from datasets import Dataset
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, TrainingArguments, Trainer, GenerationConfig

import torch
from peft import LoraConfig, TaskType, get_peft_model

# 用于处理数据集的函数
"""
`Lora` 训练的数据是需要经过格式化、编码之后再输入给模型进行训练的，需要将输入文本编码为 input_ids，将输出文本编码为 `labels`，编码之后的结果都是多维的向量。我们首先定义一个预处理函数，这个函数用于对每一个样本，编码其输入、输出文本并返回一个编码后的字典：

经过格式化的数据，也就是送入模型的每一条数据，都是一个字典，包含了 `input_ids`、`attention_mask`、`labels` 三个键值对，其中 `input_ids` 是输入文本的编码，`attention_mask` 是输入文本的 attention mask，`labels` 是输出文本的编码。decode之后应该是这样的：

```text
<|im_start|>system
现在你要扮演皇帝身边的女人--甄嬛.<|im_end|>
<|im_start|>user
小姐，别的秀女都在求中选，唯有咱们小姐想被撂牌子，菩萨一定记得真真儿的——<|im_end|>
<|im_start|>assistant
嘘——都说许愿说破是不灵的。<|im_end|>
<|endoftext|>
```
不同模型所对应的格式化输入都不一样，所以需要我们深度模型的训练源码来查看，因为按照原本模型指令微调的形式进行Lora微调效果应该是最好的，所以我们依然遵循原本模型的输入格式。
"""
def process_func(example):
    MAX_LENGTH = 384    # Llama分词器会将一个中文字切分为多个token，因此需要放开一些最大长度，保证数据的完整性
    input_ids, attention_mask, labels = [], [], []
    instruction = tokenizer("\n".join(["<|im_start|>system", "现在你要扮演皇帝身边的女人--甄嬛.<|im_end|>" + "\n<|im_start|>user\n" + example["instruction"] + example["input"] + "<|im_end|>\n"]).strip(), add_special_tokens=False)  # add_special_tokens 不在开头加 special_tokens
    response = tokenizer("<|im_start|>assistant\n" + example["output"] + "<|im_end|>\n", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]  # 因为eos token咱们也是要关注的所以 补充为1
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]  # Qwen的特殊构造就是这样的
    if len(input_ids) > MAX_LENGTH:  # 做一个截断
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

#  loraConfig
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    target_modules=["c_attn", "c_proj", "w1", "w2"],  # 这个不同的模型需要设置不同的参数，需要看模型中的attention层
    inference_mode=False, # 训练模式
    r=8, # Lora 秩
    lora_alpha=32, # Lora alaph，具体作用参见 Lora 原理
    lora_dropout=0.1# Dropout 比例
)

# 配置训练参数
args = TrainingArguments(
    output_dir="./output/Qwen-huanhuan",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    logging_steps=10,
    num_train_epochs=10,
    gradient_checkpointing=True,
    save_steps=100,
    learning_rate=1e-4,
    save_on_each_node=True
)

if "__main__" == __name__:
    # 处理数据集
    # 将JSON文件转换为CSV文件
    df = pd.read_json('./data/huanhuan.json')
    ds = Dataset.from_pandas(df)
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained('./qwen/Qwen-7B-Chat/', use_fast=False, trust_remote_code=True)
    tokenizer.pad_token_id = tokenizer.eod_id
    # 将数据集变化为token形式
    tokenized_id = ds.map(process_func, remove_columns=ds.column_names)

    # 创建模型并以半精度形式加载
    model = AutoModelForCausalLM.from_pretrained('./qwen/Qwen-7B-Chat/', trust_remote_code=True, torch_dtype=torch.half, device_map="auto")
    model.enable_input_require_grads() # 开启梯度检查点时，要执行该方法
    # 加载lora参数
    model = get_peft_model(model, config)
    # 使用trainer训练
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_id,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
        )
    trainer.train() # 开始训练
    
    # 保存lora适配权重,无需保存整个微调后的模型，仅8M
    model.save_pretrained("./output/Qwen-huanhuan/lora_weights") 
    tokenizer.save_pretrained("./output/Qwen-huanhuan/lora_weights")

    # Qwen的chat方法，依赖于这个属性进行格式化输出，但在Lora微调的时候可能把这个属性丢失了
    model.generation_config.chat_format = "chatml"  # Qwen系列必须设置这个属性
    response, history = model.chat(tokenizer, "你是谁啊！", history=[], system="现在你要扮演皇帝身边的女人--甄嬛")
    print(response)
~~~

等待训练完成即可：

![image-20251201144104257](C:\Users\0000\AppData\Roaming\Typora\typora-user-images\image-20251201144104257.png)

### 4.2 加载与推理测试

训练大概会需要 *20 ~ 30* 分钟的时间，训练完成之后会在`output`目录下生成`lora`模型。可以使用以下代码进行测试：

```python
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
# ==========加载Lora权重 ==========
# 保存的是Lora适配器的权重，直接加载进来
model = PeftModel.from_pretrained(base_model, lora_weights_dir)   # 有用lora适配多个任务，然后训练合并lora权重的
model = model.merge_and_unload()  # 合并Lora权重到原模型, 这里也只是在内存上合并，较少适配器推理的延迟

# 必须设置generation_config的chat_format
model.generation_config = GenerationConfig.from_pretrained(base_model_dir, trust_remote_code=True)
# 测试对话
response, history = model.chat(tokenizer, "你是谁啊！", history=None, system="现在你要扮演皇帝身边的女人--甄嬛")
print("第一轮回复:", response)

response, history = model.chat(tokenizer, "你会法律吗大姐", history=history, system="现在你要扮演皇帝身边的女人--甄嬛")
print("第二轮回复:", response)
```

## 5. 模型评估

微调完成后，仅凭人工对话评测的“感觉”来对模型进行评估的过于主观。我们需要结合更客观的方法来验证模型是否真的学会了“甄嬛体”，以及是否出现了“灾难性遗忘”。即客观指标 +人工的评分

### 5.1 量化指标

#### 1. 验证集 Loss (Validation Loss)

在目前的训练代码中，目前只用到了训练集。**理论上，必须划分出 10% 的数据作为验证集（Validation Set），这部分数据不参与训练，观察Train loss 和 val loss**。两个loss主要用于监测是否**过拟合**（Train降Val升）或**欠拟合**。只要 Loss 正常下降并收敛即可，**具体数值大小在不同数据集间没有可比性**。

#### 2. 文本重合度指标 (BLEU & ROUGE)

这是传统 NLP 的评估指标。

- **BLEU：** 看模型生成的词有多少在标准答案里出现过（注重精确度P）。
- **Perplexity**：语言建模任务中常用，越低越好，代表模型越“理解”数据
- **ROUGE：** 看标准答案里的词有多少被模型生成出来了（注重召回率R）。
- *注：对于角色扮演，这三个指标仅供参考，因为甄嬛可以说“本宫乏了”，也可以说“臣妾身体不适”，意思一样但 BLEU 分数可能很低。*

### 5.2 构建评测集进行打分

正如前面所说，**“怎么准备问题”**是关键。我们需要构建一个高质量的测试集（Test Set），该集合不参与训练。

#### 方案 A：LLM-as-a-Judge (大模型裁判)

用 GPT-5 或 Gemini3 pro当裁判。

- **Input**: 用户问题 + 微调模型的回答 + 标准答案（可选）。
- **Prompt**: “你是一个剧本专家。请评估以下回答是否符合‘甄嬛’的语气特点（清冷、聪慧、古风）。请从 1-5 分打分，并给出理由。”
- **优点**：自动化、速度快、比 BLEU 更懂语义。

#### 方案 B：人工主观评估 (Human Eval)

虽然主观，但肯定是必不可少的。重点关注以下维度：

1. **语气模仿度 (Style)**：是否还有“AI味”？是不是太客气了？（甄嬛应该是有锋芒的）
2. **知识幻觉 (Hallucination)**：有没有胡编乱造剧情？
3. **逻辑连贯性**：多轮对话后是否还能记住自己是甄嬛？

### 5.3 补充内容--评估微调效果

LLM微调的评估就必须得人工用高级LLM打分的方式等主观的方式，因为特别是生成任务，量化的指标大多都是按字重叠度，这种方式对比较灵活的生成任务并不是特别合适。因为语言表达的不同但生成的意思是一致的情况是多数。但如果是机器翻译、文本分类等等用F1、ACC等指标即可，所以针对不同的微调目的，评估方式也不同：

✅ 精调任务能力：判断模型是否更好完成分类、问答、摘要、代码生成等任务。

✅ 领域适应：关注模型是否更懂特定领域（如医疗、法律、金融等）的语言和逻辑。

✅ 部署优化：比如用LoRA做高效微调，希望在保证精度的前提下减少显存/推理时间。

**技术指标评估：量化模型效果**

📌 通用指标

训练/验证 Loss：基础指标。验证 loss 稳定下降，说明模型没过拟合。

Perplexity（困惑度）：语言建模任务中常用，越低越好，代表模型越“理解”数据。

📌 微调情感、文本分类任务
Accuracy、Precision、Recall、F1-Score、AUC 等传统指标

📌 生成任务（问答/摘要/代码等）

BLEU / ROUGE / METEOR：衡量生成文本和参考答案的相似度

人工评估维度，设计测试问题来从多个维度进行评估：

- 相关性（回答是否切题）

- 流畅性（语言是否自然）

- 事实正确性（有没有瞎编）

- 多样性（避免重复答复）


## 附录1--easy dataset使用

### 安装 Easy Dataset

#### 方法一：使用安装包

如果操作系统为 Windows、Mac 或 ARM 架构的 Unix 系统，可以直接前往 Easy Dataset 仓库下载安装包：https://github.com/ConardLi/easy-dataset/releases/latest

#### 方法二：使用 Dockerfile

1. 从 GitHub 拉取 Easy Dataset 仓库

```Bash
git clone https://github.com/ConardLi/easy-dataset.git
cd easy-dataset
```

2. 构建 Docker 镜像

```Bash
docker build -t easy-dataset .
```

3. 运行容器

```Bash
docker run -d \
    -p 1717:1717 \
    -v {YOUR_LOCAL_DB_PATH}:/app/local-db \
    --name easy-dataset \
    easy-dataset
```

#### 方法三：使用 NPM 安装

1. 下载 Node.js 和 pnpm

前往 Node.js 和 pnpm 官网安装环境：https://nodejs.org/en/download | https://pnpm.io/

使用以下代码检查 Node.js 版本是否高于 18.0

```Bash
node -v  # v22.14.0
```

2. 从 GitHub 拉取 Easy Dataset 仓库

```Bash
git clone https://github.com/ConardLi/easy-dataset.git
cd easy-dataset
```

3. 安装软件依赖

```Bash
pnpm install
```

4. 启动 Easy Dataset 应用

```Bash
pnpm build
pnpm start
```

控制台如果出现以下输出，则说明启动成功。打开浏览器访问[对应网址](http://localhost:1717)，即可看到 Easy Dataset 的界面。

```Bash
> easy-dataset@1.2.3 start
> next start -p 1717

  ▲ Next.js 14.2.25
  - Local:        http://localhost:1717

 ✓ Ready in 287ms
```

#### 示例数据下载

本教程准备了一批互联网公司财报作为示例数据，包含五篇国内互联网公司 2024 年二季度的财报，格式包括 txt 和 markdown。可以使用 git 命令或者直接访问[仓库链接](https://github.com/llm-factory/FinancialData-SecondQuarter-2024)下载。

```Bash
git clone https://github.com/llm-factory/FinancialData-SecondQuarter-2024.git
```

数据均为纯文本数据，如下为节选内容示例。

> 快手二季度净利润增超七成，CEO程一笑强调可灵AI商业化

> 8月20日，快手科技发布2024年第二季度业绩，总营收同比增长11.6%至约310亿元，经调整净利润同比增长73.7%达46.8亿元左右。该季度，快手的毛利率和经调整净利润率均达到单季新高，分别为55.3%和15.1%。值得一提的是，针对今年加码的AI相关业务，快手联合创始人、董事长兼CEO程一笑在财报后的电话会议上表示，可灵AI将寻求更多与B端合作变现的可能性，也会探索将大模型进一步运用到商业化推荐中，提升算法推荐效率。

> **线上营销服务贡献近六成收入，短剧日活用户破3亿**

> 财报显示，线上营销服务、直播和其他服务（含电商）收入依然是拉动快手营收的“三驾马车”，分别占总营收的56.5%、30.0%和13.5%。线上营销服务收入由2023年同期的143亿元增加22.1%至2024年第二季度的175亿元，财报解释主要是由于优化智能营销解决方案及先进的算法，推动营销客户投放消耗增加。

### 微调数据生成

#### 创建项目并配置参数

1. 在浏览器进入 Easy Dataset 主页后，点击**创建项目**

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\1.png)

2. 首先填写**项目名称**（必填），其他两项可留空，点击确认**创建项目**

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\2.png)

3. 项目创建后会跳转到**项目设置**页面，打开**模型配置**，选择数据生成时需要调用的大模型 API 接口

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\3.png)

4. 这里以 DeepSeek 模型为例，修改模型**提供商**和**模型名称**，填写 **API 密钥**，点击**保存**后将数据保存到本地，在右上角选择配置好的模型

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\4.png)

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\5.png)

5. 打开**任务配置**页面，设置文本分割长度为最小 500 字符，最大 1000 字符。在问题生成设置中，修改为每 10 个字符生成一个问题，修改后在页面最下方**保存任务配置**

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\6.png)

### 处理数据文件

1. 打开**文献处理**页面，选择并上传示例数据文件，选择文件后点击**上传并处理文件**

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\7.png)

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\8.png)

2. 上传后会调用大模型解析文件内容并分块，耐心等待文件处理完成，示例数据通常需要 2 分钟左右

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\9.png)

### 生成微调数据

1. 待文件处理结束后，可以看到文本分割后的文本段，选择全部文本段，点击**批量生成问题**

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\0.png)

2. 点击后会调用大模型根据文本块来构建问题，耐心等待处理完成。视 API 速度，处理时间可能在 20-40 分钟不等

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\10.png)

3. 处理完成后，打开**问题管理**页面，选择全部问题，点击**批量构造数据集**，耐心等待数据生成。视 API 速度，处理时间可能在 20-40 分钟不等

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\11.png)

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\12.png)

如果部分问题的答案生成失败，可以重复以上操作再次生成。

### 导出数据集

1. 答案全部生成结束后，打开**数据集管理**页面，点击**导出数据集**

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\01.png)

2. 在导出配置中可以选择导出本地使用，也可以直接选择**在** **LLaMA Factory** **中使用**，点击**更新** **LLaMA Factory** **配置**，即可在对应文件夹下生成配置文件，点击**复制**按钮可以将配置路径复制到粘贴板。

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\13.png)

3. 在配置文件路径对应的文件夹中可以看到生成的数据文件，其中主要关注以下三个文件

- dataset_info.json：LLaMA Factory 所需的数据集配置文件

- alpaca.json：以 Alpaca 格式组织的数据集文件

- sharegpt.json：以 Sharegpt 格式组织的数据集文件

其中 alpaca 和 sharegpt 格式均可以用来微调，两个文件内容相同。

![img](H:\shixi_zsk\LLM微调调研\SFT简单实战案例\images\14.png)



## 附录2-FastAPI封装后调用

用python生态中的fastapi框架，可以很简单的快速搭建web调用的示例，一个后端apply.py封装好已经微调后的模型，进行调用，前端做一个非常简单的对话界面即可。目录结构：

```python
web_demo
--static 
--templates
----index.html
--apply.py
```

由于界面比较简单，直接在index.html中用HTML、css渲染、JavaScript交互即可。index篇幅过长，就不在这里列出代码，下面是后端apply.py的代码，直接对微调后的Qwen-huanhuan进行调用，封装给前端即可。

```python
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
```

最终的效果如下：
![image-20251201144649531](C:\Users\0000\AppData\Roaming\Typora\typora-user-images\image-20251201144649531.png)
