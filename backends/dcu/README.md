# 海光 DCU 后端

硬件测试结果和运行命令见[验收与复现](VALIDATION.md)。

在独立的构建目录中设置 `-DINFINITRAIN_BACKEND=hygon` 或 `-DINFINITRAIN_BACKEND=dcu`。
运行时设备名、目录和 C++ 符号均为 `dcu`。MACA 使用自己的构建目录和 SDK，参见 [MACA 指南](../maca/README.zh-CN.md)。

此目录将 [InfiniTrain PR #241](https://github.com/InfiniTensor/InfiniTrain/pull/241)
的 HIP runtime、内存池、hipBLAS、算子和 FM9G4B-V 示例迁出主工程。
设备、运行时、通信、算子和示例分层组织，通过 `PrivateUse1` 扩展接口使用
`third_party/InfiniTrain`，设备名为 `dcu`。同一进程只能注册一个 PrivateUse1 厂商后端。
框架固定为官方 **InfiniTrain v0.7.0** 标签对应的提交
`c90338ceb2dc528816bf78c422f1f5483f2be1ae`。第三方框架原样使用，厂商适配位于本目录。

## 构建

已记录的构建与训练验收环境使用 DTK 26.04.1。其他 DTK 版本需要单独完成编译和运行验证。
所有 hipcc、头文件和运行库路径必须来自同一套 SDK。

需要 Linux、CMake >= 3.28、支持 C++20 的海光 DTK `hipcc`、HIP runtime 和
hipBLAS、hipCUB，以及 InfiniTrain 的 CPU 构建依赖。多卡通信另需 DTK 配套 RCCL。
编译器所用的标准库必须实现原生 C++20 `<format>`；使用 libstdc++ 时需 GCC 13+
（参见 [GCC 实现状态](https://gcc.gnu.org/onlinedocs/libstdc++/manual/status.html#status.iso.2020)）。
CMake 会检查此能力，原分支根目录中的不完整格式化替代头没有迁入。
不使用主仓库 `USE_DCU` 编译路径，也不需要修改第三方源码。

InfiniTrain、DCU 后端和训练可执行程序均使用 C++/HIP C++，不链接 LibTorch。
固定源码校验与可选模型测试需要 Python 3.9 或更高版本。权重转换和验收建议使用 Python 3.10 或更高版本。
已有转换权重与输入时，可直接运行 C++ 程序。FM9G4B-V 的 `process` 模式和
LLaMA 3 的双卡 TP 启动脚本使用 PyTorch 的分布式启动器，训练进程仍执行 C++ 程序。

在 InfiniTrain-Backends 根目录运行：

```bash
bash scripts/bootstrap_infinitrain.sh
: "${DTK_PATH:?Set DTK_PATH to the installed DTK 26.04.1 root}"
export DTK_PATH
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH LD_LIBRARY_PATH CMAKE_PREFIX_PATH ROCM_PATH HIP_PATH HIP_CLANG_PATH
source "${DTK_PATH}/env.sh"
export HIP_CLANG_PATH="${DTK_PATH}/llvm/bin"
cmake -S . -B build-dcu \
  -DINFINITRAIN_BACKEND=dcu -DDCU_PATH="$DTK_PATH" \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF \
  -DDCU_ARCH=gfx936 \
  -DINFINITRAIN_STRICT_PIN=ON \
  -DINFINITRAIN_DCU_BUILD_MODEL_TESTS=ON \
  -DINFINITRAIN_DCU_WITH_RCCL=OFF \
  -DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=ON \
  -DBUILD_TEST=ON
cmake --build build-dcu -j 16
ctest --test-dir build-dcu -L dcu --output-on-failure
```

联调时可跳过 bootstrap，用 `-DINFINITRAIN_SOURCE_DIR=/path/to/InfiniTrain` 指定本地框架，并使用默认的 `INFINITRAIN_STRICT_PIN=OFF`。配置会检查 PrivateUse1 接口头文件，并提示 Git 版本差异和本地修改。切换到发布或离线验收时请打开严格校验。

只运行基础测试时，设置 `BUILD_TEST=ON`、`INFINITRAIN_BACKENDS_BUILD_EXAMPLES=OFF`，保留默认的 `INFINITRAIN_DCU_BUILD_MODEL_TESTS=OFF`。此时不会编译 FM9GV 模型。显式开启模型测试后，冻结和样本检查复用示例的模型库，可单独用 `ctest --test-dir build-dcu -L model` 运行。公共 checkpoint 测试直接编译框架原文件，CTest 为该测试将 `TMPDIR` 设为 `/tmp`。如构建位于网络文件系统，可用 `-DINFINITRAIN_DCU_CHECKPOINT_TMPDIR=/local/scratch` 指定已有的本地可写目录。

DTK 的间接动态库依赖也必须完整安装。实测容器的 HIP runtime 需要
`libmsgpackc.so.2`，须由配套系统包或 DTK 容器提供；可用 `ldd build-dcu/fm9gv`
检查是否存在 `not found`。如依赖安装在自选目录，将该目录加入
`LD_LIBRARY_PATH`。这属于厂商运行时依赖，C++ 训练不需要加载 Python 环境。

`DCU_PATH` 指定 SDK 根目录。若同时设置 `DTK_PATH`，两者必须指向同一安装目录。
`DCU_ARCH` 可传 SDK 支持的目标架构列表，例如
`-DDCU_ARCH=gfx936`（BW1000），应以目标机器的 `rocminfo` 和 DTK 支持情况为准。
该参数也应用于 CMake 首次编译器探测。SDK 的 PATH、ROCM_PATH、HIP_PATH 和
动态库路径应指向同一 DTK 版本，避免自动探测混用另一套 SDK 的目标别名。
跨架构发布时明确传入目标架构。更换 SDK 或修改 `DCU_ARCH` 时请使用新的构建目录，
避免沿用上次探测的编译参数。多卡构建增加
`-DINFINITRAIN_DCU_WITH_RCCL=ON`。在启用测试的八卡环境中，再加
`-DINFINITRAIN_DCU_TEST_EIGHT_RANKS=ON` 可注册单进程及多进程八卡通信测试。
单卡 FM9G4B-V 对齐不需要 RCCL。
一个构建目录只选择一种后端。嵌入其他 CMake 工程时，应在父工程第一次
`project()` 前选择 DTK 编译器。

## 应用接入

```cpp
#include "infini_train/include/device.h"
#include "infini_train_dcu/backend.h"

int main() {
    infini_train::dcu::RegisterBackend();
    auto type = infini_train::Device::ParseType("dcu").value();
    infini_train::Device device(type, 0);
    return 0;
}
```

最终可执行程序链接 `InfiniTrain::Backend::DCUExecutable`，确保静态算子注册对象被保留；
库可链接 `InfiniTrain::Backend::DCU`。注册应在设备解析和第一次设备使用之前完成。

## GPT-2、LLaMA 3 和 Mixtral 示例

GPT-2 和 LLaMA 3 直接编译 v0.7.0 的示例代码。TinyMixtral 复用固定版本的模型定义和 LLMC 加载器，由本目录的 `examples/mixtral/main.cc` 提供训练循环、确定性初始化、非有限值检测和快照导出。三个目标通过 CMake 注入
`infini_train::dcu::RegisterBackend()`，并链接 `InfiniTrain::Backend::DCUExecutable`。
没有改写 `third_party/InfiniTrain`。

```bash
cmake -S . -B build-dcu -DINFINITRAIN_BACKEND=hygon -DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=ON
cmake --build build-dcu --target dcu_gpt2 dcu_llama3 dcu_mixtral -j 16
bash backends/dcu/scripts/run_transformer_example_smoke.sh \
  build-dcu build-dcu/model-smoke-data
```

程序位于 `build-dcu/gpt2`、`build-dcu/llama3` 和 `build-dcu/mixtral`。运行时将上游
示例使用的 TinyShakespeare `.bin` 文件传给 `--input_bin`，并将设备设为 `--device=dcu`。
脚本使用 Python 标准库生成每份含 4096 个 token 的确定性输入，训练序列长度为 8。
GPT-2 和 LLaMA 3 各执行一步，TinyMixtral 执行三步，覆盖 FP32 前向、反向和参数更新。
训练步数、批大小、序列长度和精度使用各自程序的 gflags
参数，可通过 `--helpshort` 查看。GPT-2 smoke 使用上游 `d12` 架构配置；LLaMA 3 使用
上游内置配置。GPT-2 和 LLaMA 3 同时编译上游 tokenizer；Mixtral 使用
上游的 `TinyMixtralConfig`（32 层、512 hidden、8 experts、top-2），属于小型 MoE
训练示例，不代表完整 Mixtral-8x7B 的显存或吞吐表现。

GPT-2 124M 和 LLaMA 3 8B Instruct 的权重转换及首批 Loss 对照见[模型训练示例](MODEL_EXAMPLES.md)。

## FM9G4B-V 多模态训练与 PyTorch 对齐

构建目标为 `dcu_fm9gv_multimodal_alignment`，输出为
`build-dcu/fm9gv_multimodal_alignment`。另提供文本训练目标 `dcu_fm9gv`
（输出 `fm9gv`）。模型、权重转换、训练输入导出及比较程序全部随本目录交付，
无需原 DCU 分支中的额外文件。上游固定版本不包含 FM9G 特有配置、MLA、缩放及
RoPE 扩展，因此这些代码位于 `examples/fm9gv/nncompat` 独立命名空间中。
`ops.cc` 提供 masked cross entropy、视觉 token scatter 和激活函数的局部 autograd
封装，保留原上游算子的 dispatcher ABI。

InfiniTrain 固定为 v0.7.0 的 `c90338ceb2dc528816bf78c422f1f5483f2be1ae`，
DCU 代码来自 PR 的 `8d50a667a400c03f0e72f7c68d5cea78653fc997`。bootstrap 脚本
根据 `third_party/InfiniTrain.version` 获取固定版本，并通过 HTTPS 初始化依赖。
包含完整第三方源码的离线发布包可直接构建；bootstrap 检测到已随包提供的框架与
四个依赖源码时不会下载。CMake 严格模式和 bootstrap 均通过
`scripts/verify_pinned_infinitrain.py` 检查固定 SHA、框架完整源码树摘要和 CMake
版本声明；Git checkout 还必须无未提交修改。严格模式同样校验自选 `INFINITRAIN_SOURCE_DIR`，仅声明 `VERSION 0.7.0` 的不同源码会被拒绝。
这也支持“InfiniTrain 是 Git checkout、依赖是已解包源码”的混合目录：脚本先校验
固定依赖的文件树，再复用原目录；仅对空目录或正常 Git 子模块执行初始化。
离线源码校验使用 Python 3 标准库，无需 PyTorch。校验不通过时保留目录并退出。
四个依赖的固定提交和源码压缩包校验值见
[`third_party/InfiniTrain.dependencies.json`](../../third_party/InfiniTrain.dependencies.json)。
运行时对主机与设备之间的拷贝完成同步，确保固定框架 `Tensor::To()` 返回的数据
可立即读取、临时主机数据可安全释放；设备内拷贝和 kernel 保持流内异步。

原适配文档记录的环境为 PyTorch 2.9.0、Transformers 4.44.2、HIP 6.3.26113。
请在 DTK 配套的 PyTorch 环境或容器内运行以下命令；PyTorch HIP 版本仍使用
`torch.cuda` API。建议使用 Python 3.10 或更高版本，安装 NumPy、torchvision 及官方模型和训练代码声明的依赖。
运行基准时应使用 Transformers 4.44.2，避免直接套用系统中的 5.x 版本。
实测软件版本见[验收环境](VALIDATION.md#环境与构建)。

先准备官方训练代码及模型。所有目录由当前用户选择：

```bash
export BACKENDS_ROOT="$PWD"
export DCU_WORK_ROOT="${BACKENDS_ROOT}/infinitrain-dcu-validation-assets"
export MODEL_DIR="${DCU_WORK_ROOT}/models/FM9G4B-V"
export OFFICIAL_DIR="${DCU_WORK_ROOT}/reference/CPM-9G-8B-FM9G-V"
mkdir -p "${DCU_WORK_ROOT}/reference" "${MODEL_DIR}"
git clone --branch FM9G-V --single-branch \
  https://osredm.com/jiuyuan/CPM-9G-8B.git "${OFFICIAL_DIR}"
git -C "${OFFICIAL_DIR}" checkout 7530eba
export FINETUNE_DIR="${OFFICIAL_DIR}/FM9G4B-V/finetune"

curl -fL --retry 3 -C - \
  -o "${MODEL_DIR}/FM9G4B-V.tar.gz" \
  https://thunlp-model.oss-cn-wulanchabu.aliyuncs.com/FM9G4B-V.tar.gz
tar -xzf "${MODEL_DIR}/FM9G4B-V.tar.gz" -C "${MODEL_DIR}" --strip-components=1
test -f "${MODEL_DIR}/pytorch_model.bin"
test -f "${MODEL_DIR}/config.json"
if [ ! -e "${FINETUNE_DIR}/image0.jpg" ]; then
  ln -s ../inference/step.jpg "${FINETUNE_DIR}/image0.jpg"
fi
```

模型及 FP32 转换文件合计建议预留 50–60 GiB 磁盘空间。转换一次即可复用：

```bash
python3 backends/dcu/scripts/fm9gv/convert_fm9gv_hf_to_infinitrain.py \
  --model-dir "${MODEL_DIR}" --output "${MODEL_DIR}/fm9gv_text_fp32.bin"
python3 backends/dcu/scripts/fm9gv/convert_fm9gv_vision.py \
  --model-dir "${MODEL_DIR}" --output "${MODEL_DIR}/fm9gv_vision_fp32.bin"
python3 backends/dcu/scripts/fm9gv/convert_fm9gv_resampler.py \
  --checkpoint "${MODEL_DIR}/pytorch_model.bin" --output "${MODEL_DIR}/fm9gv_resampler_fp32.bin"
cmake --build build-dcu --target dcu_fm9gv_multimodal_alignment -j 16
```

选择空闲 DCU，至少预留约 25 GiB 可用显存，顺序运行两端并比较：

```bash
export BUILD_DIR="${BACKENDS_ROOT}/build-dcu"
export GPU_ID=0
export NUM_GPUS=1 DCU_LAUNCH_MODE=thread
export STEPS=20
export WARMUP_STEPS=2
export LOSS_ATOL=0.05
bash backends/dcu/scripts/run_all_fm9gv.sh
```

脚本直接在当前 Linux 环境运行。使用容器时，请先将工程、模型、官方训练代码
挂载到容器内，并在容器内设置上述路径。脚本不假定容器名或宿主机目录。
可选环境变量为 `DATA_JSON`、`OUT_DIR`、`BUILD_JOBS`、`PYTHON`。

两端共享同一图片、token、labels 和视觉输入，均采用 BF16、eager attention（无
FlashAttention）、seed 0、learning rate `1e-6`、Adam beta2 `0.95`、weight decay
`0.1`、global grad norm clip `1.0`、FP32 master weights，训练 Vision Encoder 和
Resampler、冻结 LLM。warmup 步仍参与参数更新，仅从性能统计中剔除。

结果默认输出到 `build-dcu/fm9gv_benchmark_results`：

- `pytorch_metrics.json`、`infinitrain_metrics.json`：逐步 loss、耗时、梯度范数及显存。
- `comparison.json`：loss 误差、所选 patch embedding 参数初值/更新/梯度比较。
- `pytorch.log`、`infinitrain.log`、`comparison.log`：完整运行日志。

比较程序要求指定步数完成、loss/梯度/快照无 NaN/Inf、初始 patch embedding 参数
相同、两端该参数均产生非零更新，并检查逐步 loss 最大绝对差不超过 `LOSS_ATOL`。
`compare_fm9gv.sh` 还会检查每个 rank 的设备、样本序号、有效标签数和全局 loss，
报告写入 `comparison.json` 的 `rank_audit`。新导出的样本额外检查 token 和标签的 SHA-256。
学习率为零时，使用 `run_strict_fm9gv.sh` 做首次反传检查。任何验收失败均返回非零退出码。
比较开始前会清除上次生成的 JSON 报告，避免本次输入异常后仍留下旧的 `passed=true`。
默认 `0.05` 是 BF16 回归门槛，依据原适配文档所记 20 步最大误差 `0.020–0.042`
留有余量；这不是 FP32 精度标准。可按验收协议收紧门槛，并检查曲线是否持续偏离。
梯度和参数更新的余弦/相对误差用于诊断，不将有差异的两端报告为位级一致。

## 来源与边界

- [DCU 适配源 PR](https://github.com/InfiniTensor/InfiniTrain/pull/241)
- [原适配说明](https://gxtctab8no8.feishu.cn/docx/DmRTd5PbloWU8tx47YVc96VKnTg)
- [官方 FM9G4B-V 模型说明](https://www.osredm.com/jiuyuan/CPM-9G-8B/tree/FM9G-V/quick_start_clean/readmes/quick_start_9g4bv.md)

当前 FM 多模态路径保持原分支一图/序列、规则网格 ROI Align、显式 bilinear size、
`align_corners=false`、无 antialias 等实现边界。已验证单卡、同机双卡和同机八卡训练。
单卡和八卡的输入生成命令、通信测试与验收范围见[验收与复现](VALIDATION.md)。
