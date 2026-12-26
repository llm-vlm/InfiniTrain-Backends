#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "common/common_dcu.h"
#include "common/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "runtime/dcu_dispatch.h"
#include "runtime/dcu_runtime_common.h"

namespace infini_train::kernels::dcu {
namespace {
std::vector<int64_t> EmbeddingOutputDims(const Tensor &input, const std::vector<int64_t> &weight_dims) {
    CHECK(input.Dtype() == DataType::kINT64);
    CHECK_EQ(weight_dims.size(), 2);
    const int64_t vocab_size = weight_dims[0];
    const int64_t embed_dim = weight_dims[1];
    CHECK_GE(vocab_size, 0);
    CHECK_GE(embed_dim, 0);
    constexpr int64_t limit = std::numeric_limits<int>::max();
    CHECK_LE(vocab_size, limit);
    CHECK_LE(embed_dim, limit);
    CHECK_LE(vocab_size * embed_dim, limit) << "Embedding weight exceeds tensor size limit";

    auto output_dims = input.Dims();
    int64_t tokens = 1;
    for (int64_t dim : output_dims) {
        CHECK_GE(dim, 0);
        if (tokens != 0) {
            CHECK_LE(dim, limit / tokens) << "Embedding input exceeds tensor size limit";
            tokens *= dim;
        }
    }
    CHECK_EQ(tokens, input.NumElements());
    CHECK_LE(tokens * embed_dim, limit) << "Embedding output exceeds tensor size limit";
    CHECK(tokens == 0 || vocab_size > 0) << "Cannot embed tokens with an empty vocabulary";
    output_dims.push_back(embed_dim);
    return output_dims;
}
}

template <typename T>
__global__ void EmbeddingForwardKernel(const int64_t *input, T *output, const T *weight, int64_t total_elements,
                                       int64_t embed_dim, int64_t vocab_size) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) {
        return;
    }

    const int64_t token_id = input[idx / embed_dim];
    output[idx] = token_id >= 0 && token_id < vocab_size ? weight[token_id * embed_dim + idx % embed_dim]
                                                         : common::dcu::Cast<T>(0.0f);
}

std::shared_ptr<Tensor> EmbeddingForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight) {
    CHECK(input->GetDevice() == weight->GetDevice()) << "Embedding tensors must be on the same device";
    const auto output_dims = EmbeddingOutputDims(*input, weight->Dims());
    const auto device = input->GetDevice();
    auto output = std::make_shared<Tensor>(output_dims, weight->Dtype(), device);
    const int64_t total_elements = output->NumElements();
    if (total_elements == 0) {
        return output;
    }

    const auto stream = dynamic_cast<core::dcu::DcuStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device))
                            ->hip_stream();
    constexpr int threads = 256;
    const int blocks = (total_elements + threads - 1) / threads;
    core::dcu::DispatchDcuFunc<INFINI_ALL_FLOATING_TYPES>(
        weight->Dtype(),
        [&]<typename T>() {
            EmbeddingForwardKernel<<<blocks, threads, 0, stream>>>(
                static_cast<const int64_t *>(input->DataPtr()), static_cast<T *>(output->DataPtr()),
                static_cast<const T *>(weight->DataPtr()), total_elements, weight->Dims()[1], weight->Dims()[0]);
            HIP_CHECK(hipGetLastError());
        },
        "HIP EmbeddingForward");

    return output;
}

template <typename T>
__global__ void EmbeddingBackwardKernel(const int64_t *input, const T *grad_output, T *grad_weight,
                                        int64_t total_elements, int64_t embed_dim, int64_t vocab_size) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) {
        return;
    }

    const int64_t token_id = input[idx / embed_dim];
    if (token_id >= 0 && token_id < vocab_size) {
        common::dcu::AtomicAdd(&grad_weight[token_id * embed_dim + idx % embed_dim], grad_output[idx]);
    }
}

std::shared_ptr<Tensor> EmbeddingBackward(const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &weight_dims,
                                          const std::shared_ptr<Tensor> &grad_output) {
    CHECK(input->GetDevice() == grad_output->GetDevice()) << "Embedding tensors must be on the same device";
    CHECK(grad_output->Dims() == EmbeddingOutputDims(*input, weight_dims)) << "Embedding gradient shape mismatch";
    const auto device = input->GetDevice();
    auto grad_weight = std::make_shared<Tensor>(weight_dims, grad_output->Dtype(), device);
    if (grad_weight->NumElements() == 0) {
        return grad_weight;
    }
    const auto stream = dynamic_cast<core::dcu::DcuStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device))
                            ->hip_stream();
    HIP_CHECK(hipMemsetAsync(grad_weight->DataPtr(), 0, grad_weight->SizeInBytes(), stream));
    const int64_t total_elements = grad_output->NumElements();
    if (total_elements == 0) {
        return grad_weight;
    }

    constexpr int threads = 256;
    const int blocks = (total_elements + threads - 1) / threads;
    core::dcu::DispatchDcuFunc<INFINI_ALL_FLOATING_TYPES>(
        grad_output->Dtype(),
        [&]<typename T>() {
            EmbeddingBackwardKernel<<<blocks, threads, 0, stream>>>(
                static_cast<const int64_t *>(input->DataPtr()), static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(grad_weight->DataPtr()), total_elements, weight_dims[1], weight_dims[0]);
            HIP_CHECK(hipGetLastError());
        },
        "HIP EmbeddingBackward");

    return grad_weight;
}
}

#define REGISTER_HIP_EMBEDDING_KERNEL(kernel_name)                                                                     \
    REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, kernel_name,                                       \
                    infini_train::kernels::dcu::kernel_name)

REGISTER_HIP_EMBEDDING_KERNEL(EmbeddingForward)
REGISTER_HIP_EMBEDDING_KERNEL(EmbeddingBackward)

#undef REGISTER_HIP_EMBEDDING_KERNEL
