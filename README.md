# Gemma 3 270M SVG Logo LoRA

本仓库使用 **ms-swift** 对 **Gemma 3 270M IT** 进行 LoRA 监督微调，使模型根据详细自然语言提示词生成 SVG 徽标。

最终提交模型为 **V5-C checkpoint-8**。完整实验过程、基座与微调结果、失败案例以及 Reward 局限性见 [`report.md`](report.md)。

## 1. 仓库内容

```text
adapter/                       最终 LoRA adapter
analysis/
  train_len1600.jsonl          最终训练使用的 177 条长度筛选数据
example_gallery/
  index.html                   基座与微调模型逐样本可视化页面
  raw/                         逐样本原始模型输出
  renders/                     可解析 SVG 文件
eval_self.py                   模型评测脚本
prepare_training_data.py       长度筛选数据生成脚本
report.md                      实验报告
results.json                   基座与最终模型完整验证结果
reward.py                      冻结的自定义程序化 Reward
svg_close_only_plugin.py       仅对最后一个 </svg> 轻度加权的训练插件
train_config.yaml              最终训练配置
requirements.txt               主要 Python 依赖
```

## 2. 环境

正式实验环境：

- Windows 11
- Python：Conda 环境
- GPU：NVIDIA RTX 5090 Laptop，24 GB
- PyTorch：2.11.0+cu128
- ms-swift：4.4.0
- Transformers：5.12.1
- ModelScope：1.38.1
- 训练与推理精度：BF16

建议先根据本机 CUDA 环境安装合适版本的 PyTorch，再安装其余依赖：

```bash
pip install -r requirements.txt
```

## 3. 基座模型

本仓库不包含 Gemma 3 270M IT 的基座权重。

正式实验使用的本地模型目录为：

```text
models/gemma-3-270m-it
```

使用其他本地目录时，请在评测命令或脚本配置中修改模型路径。

## 4. 最终训练配置

最终模型使用：

- LoRA rank：8
- LoRA alpha：8
- LoRA dropout：0.05
- 目标模块：`q_proj`、`k_proj`、`v_proj`、`o_proj`
- 学习率：`2e-5`
- 训练数据：177 条，总对话长度不超过 1600 token
- `</svg>` 最后一次出现的损失权重：1.5
- 最终 checkpoint：step 8

完整配置见 [`train_config.yaml`](train_config.yaml)。

## 5. 评测

`eval_self.py` 支持加载 LoRA adapter 并对 JSONL 数据集进行固定设置评测。

示例：

```bash
python eval_self.py ^
  --name submission_adapter_probe5 ^
  --adapter ".\adapter" ^
  --dataset ".\analysis\valid_probe5.jsonl" ^
  --max-new-tokens 2048
```

注意：上面的 `valid_probe5.jsonl` 是开发阶段固定探针集，不在本仓库中提交。正式 17 条验证集结果已经保存在 [`results.json`](results.json) 中。

正式评测采用：

- Greedy 解码
- `do_sample=False`
- `max_new_tokens=2048`
- `stop_token_ids=[1, 106]`
- 冻结的 [`reward.py`](reward.py)

## 6. 最终结果

| 指标 | 基座模型 | 最终 LoRA |
|---|---:|---:|
| 平均代理 Reward | 13.1235 | 29.1976 |
| 完整 SVG 比例 | 17.65% | 47.06% |
| XML 可解析比例 | 17.65% | 41.18% |

平均代理 Reward：

- 绝对提升：16.0741
- 相对提升：122.48%

这里的 122.48% 是**自定义程序化代理 Reward 的相对提升**，不等于视觉质量提高 122.48%。

## 7. 可视化检查

打开：

```text
example_gallery/index.html
```

Windows CMD：

```bat
start "" ".\example_gallery\index.html"
```

该页面用于人工检查基座模型和微调模型的逐样本输出。

人工检查发现，部分高 Reward SVG 在视觉上仍可能为空白，例如：

- 图形被后续白色矩形覆盖；
- 图形与背景同色；
- 坐标位于 `viewBox` 外；
- `polygon points` 格式不合法。

因此，程序化 Reward 更适合衡量结构完整性和基础可解析性，不能完全替代视觉评审。详细分析见 [`report.md`](report.md)。

## 8. 已知局限

- 验证集只有 17 条；
- 同一验证集被多次用于 checkpoint 选择；
- 270M 模型容量有限；
- 部分输出仍会重复并达到 2048 token 上限；
- Reward 无法可靠判断遮挡关系和最终像素可见性；
- 私有测试集上的程序化指标和视觉评审才是最终评价依据。
