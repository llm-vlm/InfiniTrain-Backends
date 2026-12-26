# 海光 BW1000 验收与复现

当前 PR 的测试结果见 [PR #8 测试评论](https://github.com/InfiniTensor/InfiniTrain-Backends/pull/8#issuecomment-7833685126)。下方保留迁移基线用于对照，复现命令采用当前构建选项。

## 迁移基线（2026-12-18）

在单机八卡 BW1000 上，独立的 `backends/dcu` 已完成两套 Release 构建、四类训练示例与 PyTorch 对照。下表列出本次实测值。GPT-2 和 LLaMA 3 的误差只覆盖首批输入。所有比较均沿用既有门限。

| 模型和配置 | 对照步数 | 末步 DCU Loss | 末步 PyTorch Loss | 最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| FM9G4B-V，单卡 BF16 | 20 | 1.1353253 | 1.1244287 | 0.0402893 |
| FM9G4B-V，八卡 BF16 | 20 | 1.6244079 | 1.6173605 | 0.0071643 |
| GPT-2 124M，单卡 FP32 | 1 | 14.671494 | 14.6714954 | 1.438e-6 |
| LLaMA 3 8B Instruct，TP=2 FP32 | 1 | 15.002412 | 15.0024052 | 6.833e-6 |
| TinyMixtral，32 层单卡 FP32 | 3 | 12.0543661 | 12.0543671 | 9.537e-7 |

## 验收环境与范围

- 使用本地工作树导出的独立源码和四份锁定依赖，在新的 Linux 构建目录编译。InfiniTrain v0.7.0 固定为 `c90338ceb2dc528816bf78c422f1f5483f2be1ae`。校验了 373 个框架文件以及 Eigen、gflags、glog、googletest 的源码摘要。该轮曾在构建目录使用 NFS 兼容副本。当前版本直接编译公共 checkpoint 测试，由 CTest 指定本地临时目录。
- DTK 26.04.1，目标 `gfx936`，Clang 17、GCC 13.3、CMake 3.29.0。对照环境为 Python 3.10.12、PyTorch 2.10.0+das.opt1.dtk2604、torchvision 0.25.0+das185.dtk2604、Transformers 4.44.2 和 NumPy 1.25.0。容器还需能加载 `libmsgpackc.so.2`。模型和 SDK 单独提供。
- CTest RCCL 关闭时 19/19、开启 RCCL 和八卡测试时 24/24，含双卡和八卡单进程与多进程通信。通用脚本 64/64、后端脚本 97/97。clang-format 16.0.6 和 Black 26.10.1 检查通过。构建日志报告了 DTK 编译警告。

**FM9G4B-V** 冻结语言模型，更新视觉编码器和 Resampler。用官方数据第 0 条生成受控样本，八卡共享图像并使用不同回答。9 份导出样本的 token 和标签摘要均核验成功。单卡和八卡的 20 步最大绝对误差均小于 0.05，平均误差分别为 0.0128804、0.0029398。八卡共 189 个有效标签，按每卡有效标签数从本地 Loss 重算全局均值，和 C++ 归约结果的最大差为 1.90e-7。

**梯度** 在双卡 FP32 首次反向中，两个进程分别使用 21、20 个有效标签。每卡 466 个可训练张量，含副本共 882,063,328 个元素。初值与副本最大差均为 0。裁剪前逐元素按 `1e-5 + 1e-3 × abs(ref)` 比较，超差 0 个，相对 L2 为 7.1433e-5，余弦相似度 0.999999997746。PyTorch 参考程序在运行时将 Resampler 两个方法中的三处固定 BF16 类型改为 FP32，原模型文件未变。

BF16 路径中，框架在调用梯度累加钩子之前会报告 FP32 与 BF16 类型差异。示例使用本地钩子将贡献转为叶子参数类型。经过 19 次各自的更新，单卡和八卡末步 patch embedding 梯度余弦分别为 0.4352 和 0.7810。严格梯度结论仅适用于同一初始状态的 FP32 首次反向。PyTorch 参考程序还报告了 torchvision ROI Align 线程块上限警告。各次比较均完成，性能数据仅供诊断。

**GPT-2 和 LLaMA 3** 均加载预训练权重，序列长度 8，批量 1。C++ 执行前向、反向和更新，Transformers 在同一首批上计算 FP32 Loss，绝对容差 1e-5、相对容差 0。GPT-2 训练回归还包括 BF16 10 步、FP32 连续 50 步及从第 30 步恢复至第 50 步。恢复后与连续训练打印的 Loss 最大差为 0.000003。重复执行矩阵时正确识别了 3 个已完成用例。

**TinyMixtral** 使用种子 42 和相同的 Adam epsilon 1e-6。单卡 32 层、八卡 2 层 DDP、八卡 2 层专家并行分别通过 4,056、4,098、1,410 项检查，覆盖前向、梯度及更新后权重，逐元素容差为 `2e-5 + 0.002 × abs(ref)`。后两项的逐卡 Loss 最大绝对差均为 4.7684e-7。本次覆盖单机、短序列训练和选定的框架回归用例。

## 环境与构建

以下命令在仓库根目录的同一个 Bash 会话运行。完整硬件回归需要八张 BW1000。先设置 `DTK_PATH`，安装配套运行库和模型对照依赖。公共脚本套件还需 jq 和 clang-format 16，参见[无卡回归](../../scripts/README.md#无卡回归与硬件验收)。

```bash
set -eo pipefail
: "${DTK_PATH:?Set DTK_PATH to the actual DTK 26.04.1 root}"
export DTK_PATH BACKENDS_ROOT="$PWD"
export DCU_WORK_ROOT="$PWD/infinitrain-dcu-validation-assets"
mkdir -p "$DCU_WORK_ROOT"
WORK="$(mktemp -d "$DCU_WORK_ROOT/acceptance.XXXXXXXX")"
export WORK TMPDIR="$WORK/tmp" XDG_CACHE_HOME="$WORK/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export GLOG_logtostderr=1
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH LD_LIBRARY_PATH
unset CMAKE_PREFIX_PATH ROCM_PATH HIP_PATH HIP_CLANG_PATH
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
source "$DTK_PATH/env.sh"
export HIP_CLANG_PATH="$DTK_PATH/llvm/bin"
export S="$PWD/backends/dcu/scripts" BUILD_DIR="$WORK/build-on"
bash scripts/bootstrap_infinitrain.sh

for kind in off on; do
  if [[ $kind == off ]]; then
    devices=0
    options=(-DINFINITRAIN_DCU_WITH_RCCL=OFF)
  else
    devices=0,1,2,3,4,5,6,7
    options=(-DINFINITRAIN_DCU_WITH_RCCL=ON -DINFINITRAIN_DCU_TEST_EIGHT_RANKS=ON)
  fi
  export HIP_VISIBLE_DEVICES="$devices" DCU_VISIBLE_DEVICES="$devices"
  dir="$WORK/build-$kind"
  cmake -S . -B "$dir" -DINFINITRAIN_BACKEND=hygon \
    -DDCU_PATH="$DTK_PATH" -DDCU_ARCH=gfx936 "${options[@]}" \
    -DINFINITRAIN_STRICT_PIN=ON -DINFINITRAIN_DCU_BUILD_MODEL_TESTS=ON \
    -DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=ON -DUSE_CUDA=OFF \
    -DBUILD_TEST=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build "$dir" -j 8
  ctest --test-dir "$dir" -L dcu --no-tests=error --output-on-failure -j 1
done
python3 -B -m unittest discover -s scripts/tests -v
python3 -B -m unittest discover -s "$S/tests" -v
```

## FM9G4B-V

先下载官方模型及训练数据，再转换权重。参见[模型准备](README.md#fm9g4b-v-多模态训练与-pytorch-对齐)。以下命令运行单卡和八卡的 BF16 对照，最后检查双卡 FP32 首次反向。

```bash
export MODEL_DIR="$DCU_WORK_ROOT/models/FM9G4B-V"
export FINETUNE_DIR="$DCU_WORK_ROOT/reference/CPM-9G-8B-FM9G-V/FM9G4B-V/finetune"
export DCU_LAUNCH_MODE=process DTYPE=bfloat16 STEPS=20 WARMUP_STEPS=2
export LOSS_ATOL=0.05 LEARNING_RATE=1e-6
for n in 1 8; do
  devices="$(seq -s, 0 "$((n-1))")"
  export NUM_GPUS="$n" GPU_IDS="$devices" DCU_VISIBLE_DEVICES="$devices"
  export HIP_VISIBLE_DEVICES="$devices" DATA_JSON="$WORK/probe-$n.json"
  python3 -B "$S/fm9gv/prepare_alignment_fixture.py" --world-size "$n" \
    --data-json "$FINETUNE_DIR/data.json" --output-json "$DATA_JSON"
  OUT_DIR="$WORK/fm-$n" bash "$S/run_all_fm9gv.sh"
done
export NUM_GPUS=2 GPU_IDS=0,1 HIP_VISIBLE_DEVICES=0,1 DCU_VISIBLE_DEVICES=0,1
export DATA_JSON="$WORK/probe-2.json"
python3 -B "$S/fm9gv/prepare_alignment_fixture.py" --world-size 2 \
  --data-json "$FINETUNE_DIR/data.json" --output-json "$DATA_JSON"
OUT_DIR="$WORK/strict-2" bash "$S/run_strict_fm9gv.sh"
```

## GPT-2 与 LLaMA 3

使用本页的 `BUILD_DIR` 和 `DCU_WORK_ROOT`，执行真实权重下载、LLMC 转换和首步对照。参见[真实权重验证](MODEL_EXAMPLES.md#真实预训练权重单步验证)。

GPT-2 框架回归使用固定版本的资产脚本和示例清单。第一条矩阵命令触发训练和检查点回载，第二条核对已有结果能否复用。

```bash
export DATA_DIR="$WORK/data"
bash "$BACKENDS_ROOT/third_party/InfiniTrain/scripts/assets/prepare-infinitrain-assets.sh" gpt2
cp "$S/hygon_matrix_assets.example.json" "$WORK/assets.json"
export OMP_NUM_THREADS=2 HIP_VISIBLE_DEVICES=0 DCU_VISIBLE_DEVICES=0
args=(--build "$BUILD_DIR" --assets "$WORK/assets.json" --cards 1 --devices 0
      --output "$WORK/gpt2-matrix" --case gpt2/basic/1_bfloat16
      --case gpt2/checkpoint/ckpt_no_resume --case gpt2/checkpoint/ckpt_resume)
python3 -B "$S/run_hygon_matrix.py" "${args[@]}"
python3 -B "$S/run_hygon_matrix.py" "${args[@]}" --resume
```

矩阵由 [公共运行器](../../scripts/training/runner.py) 展开，DCU 入口负责设备探测和进程环境。每项 `result.json` 的 `run_status` 表示进程、Loss 轨迹和产物检查结果。未提供参考日志时，`alignment.status` 为 `not_checked`。有同一配置的独立参考日志时，在上面的末条命令追加 `--reference-dir "$WORK/reference-logs"`。参考文件按 `<组>/<模型>_<用例 ID>.log` 存放，例如 `basic/gpt2_1_bfloat16.log`。运行器在复用结果时也重新对照每一步的 Loss。默认绝对误差上限为 FP32 `1e-5`、BF16 `1e-2`，可分别用 `--threshold-fp32` 和 `--threshold-bf16` 调整。缺失、重复、非有限或超差的参考值会使数值验收失败，命令返回非零。

## TinyMixtral

以下命令比较单卡 32 层模型及八卡缩小模型。后者分别测试数据并行和专家并行。完整的 32 层对照需要约 18 GiB 的快照空间。

```bash
export HIP_VISIBLE_DEVICES=0 DCU_VISIBLE_DEVICES=0
bash "$S/run_tinymixtral_alignment.sh" "$BUILD_DIR" "$WORK/tiny-full" full 1
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 DCU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash "$S/run_tinymixtral_alignment.sh" "$BUILD_DIR" "$WORK/tiny-ddp" ddp 8
bash "$S/run_tinymixtral_alignment.sh" "$BUILD_DIR" "$WORK/tiny-ep" ep 8
```
