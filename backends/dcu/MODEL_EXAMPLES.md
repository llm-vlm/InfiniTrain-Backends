# GPT-2、LLaMA 3 与 TinyMixtral 训练示例

## 构建

在 DCU 主机上按后端 README 准备框架、配置 SDK 环境，然后运行以下命令。

```bash
export BUILD_DIR="${BUILD_DIR:-$PWD/build-dcu}"
cmake -S . -B "$BUILD_DIR" \
  -DINFINITRAIN_BACKEND=hygon \
  -DDCU_PATH="$DTK_PATH" -DDCU_ARCH=gfx936 \
  -DINFINITRAIN_STRICT_PIN=ON \
  -DINFINITRAIN_DCU_WITH_RCCL=ON \
  -DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=ON \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST=ON
cmake --build "$BUILD_DIR" \
  --target dcu_gpt2 dcu_llama3 dcu_mixtral -j 6
```

这三个构建目标分别生成 `$BUILD_DIR/gpt2`、`llama3` 和 `mixtral`。

## Smoke 输入与命令

`make_transformer_example_data.py` 用 Python 标准库生成固定、短小的 TinyShakespeare
二进制格式测试输入：4096 个 token，GPT-2 使用 uint16 格式，其余两个使用 uint32。
输入仅用于验证训练程序能否在 DCU 上执行，不含模型权重，也不代表自然语言数据集。

```bash
bash backends/dcu/scripts/run_transformer_example_smoke.sh \
  "$BUILD_DIR" "$BUILD_DIR/model-smoke-data"
```

脚本使用 batch size 1、sequence length 8 和 FP32。当前版本对 GPT-2、LLaMA 3 各运行一步，对 TinyMixtral 运行三步。GPT-2 显式用
上游 `d12` 配置（12 层、768 hidden）；该固定版本的默认 `gpt2` 名称没有随机初始化
配置映射。LLaMA 3 使用子模块内置的 16 层配置。Mixtral 使用上游 `TinyMixtralConfig`
（32 层、512 hidden、8 experts、top-2），属于小型 MoE 示例，不是 Mixtral-8x7B。

## 真实预训练权重单步验证

以下命令均在后端仓库根目录执行，使用上文的 Release 构建目录。预先准备带 DCU
支持的 PyTorch、Transformers 和 Accelerate。转换 GPT-2 需要 TensorFlow，下载
LLaMA 3 需要 ModelScope CLI。先指定可写的工作目录并生成 4096 个固定 token。

```bash
set -euo pipefail
export DCU_WORK_ROOT="${DCU_WORK_ROOT:-$BUILD_DIR/real-weight-check}"
python3 backends/dcu/scripts/make_transformer_example_data.py \
  --output-dir "$DCU_WORK_ROOT/data"
```

两项对照从本次训练日志中读取唯一的首步 train loss。首批输入取第 1 至 8 个 token，目标取第 2 至 9 个 token。默认绝对容差为 `1e-5`，相对容差为 `0`。比较通过时返回 0。

比较程序的参数、标签移位和错误处理可用
`python3 -B backends/dcu/scripts/tests/test_hf_loss.py -v` 单独检查。
该测试模拟了 PyTorch 参考值，实际模型对照仍须执行以下训练和比较命令。

### GPT-2

权重来源为 OpenAI 官方公开 GPT-2 124M TensorFlow 检查点。`prepare_gpt2_weights.sh`
下载原始文件，使用 Transformers 转为 PyTorch 权重，再由
`convert_gpt2_hf_to_infinitrain.py` 转为 InfiniTrain FP32 LLMC。LLMC 头部为
`magic=20240326, version=3, block=1024, vocab=50257, layers=12, heads=12, hidden=768`，
填充词表为 50304，文件大小 497,904,640 字节。

```bash
TF_SITE_PACKAGES="$DCU_WORK_ROOT/gpt2-convert-site" \
  bash backends/dcu/scripts/prepare_gpt2_weights.sh \
  "$DCU_WORK_ROOT/models/gpt2-openai-124m" \
  "$DCU_WORK_ROOT/models/gpt2-openai-124m/gpt2_124m_fp32.bin"
GLOG_logtostderr=1 HIP_VISIBLE_DEVICES=0 "$BUILD_DIR/gpt2" \
  --device=dcu --dtype=float32 \
  --llmc_filepath="$DCU_WORK_ROOT/models/gpt2-openai-124m/gpt2_124m_fp32.bin" \
  --input_bin="$DCU_WORK_ROOT/data/gpt2-smoke.bin" \
  --batch_size=1 --sequence_length=8 --total_batch_size=8 \
  --num_iteration=1 --freq_generate_txt=100000 \
  >"$DCU_WORK_ROOT/gpt2-real.log" 2>&1
```

```bash
HIP_VISIBLE_DEVICES=0 python3 backends/dcu/scripts/compare_gpt2_hf_loss.py \
  --model-dir "$DCU_WORK_ROOT/models/gpt2-openai-124m/pytorch" \
  --input-bin "$DCU_WORK_ROOT/data/gpt2-smoke.bin" \
  --sequence-length 8 --dcu-log "$DCU_WORK_ROOT/gpt2-real.log"
```

### LLaMA 3 8B Instruct

权重来源：[ModelScope `LLM-Research/Meta-Llama-3-8B-Instruct`](https://www.modelscope.cn/models/LLM-Research/Meta-Llama-3-8B-Instruct/)。转换工具
`prepare_llama3_modelscope_weights.sh` 下载 HF safetensors 格式的公开模型，
`convert_llama3_hf_to_infinitrain.py` 按 InfiniTrain LLMC 顺序流式转换权重，处理 Q/K
权重布局并将 BF16/FP16 权重扩展到 FP32。检查点头部为
`magic=20240803, version=3, block=8192, vocab=128256, layers=32, heads=32, kv_heads=8, hidden=4096`，
FFN hidden 为 14336。转换文件大小为 32,121,046,016 字节。此训练示例使用 FP32、双卡 TP=2。

```bash
bash backends/dcu/scripts/prepare_llama3_modelscope_weights.sh \
  "$DCU_WORK_ROOT/models/llama3-8b-instruct" \
  "$DCU_WORK_ROOT/models/llama3-8b-instruct/llama3_8b_instruct_fp32.bin"
bash backends/dcu/scripts/run_llama3_tp2_real_weights.sh \
  "$BUILD_DIR" \
  "$DCU_WORK_ROOT/models/llama3-8b-instruct/llama3_8b_instruct_fp32.bin" \
  "$DCU_WORK_ROOT/data/llama3-mixtral-smoke.bin" \
  "$DCU_WORK_ROOT/llama3-real.log"
HIP_VISIBLE_DEVICES=0 python3 backends/dcu/scripts/compare_llama3_hf_loss.py \
  --model-dir "$DCU_WORK_ROOT/models/llama3-8b-instruct" \
  --input-bin "$DCU_WORK_ROOT/data/llama3-mixtral-smoke.bin" \
  --sequence-length 8 --dcu-log "$DCU_WORK_ROOT/llama3-real.log"
```

两次验证均对比首批 Loss，实测数据和适用范围见[验收与复现](VALIDATION.md)。
