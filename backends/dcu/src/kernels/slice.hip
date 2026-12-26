#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "common/common_dcu.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "runtime/dcu_dispatch.h"
#include "runtime/dcu_runtime_common.h"

namespace infini_train::kernels::dcu {
namespace {
constexpr int kMaxSliceDims = 8;

struct SliceMeta {
    int64_t new_dims[kMaxSliceDims];
    int64_t starts[kMaxSliceDims];
    int64_t steps[kMaxSliceDims];
    int64_t in_strides[kMaxSliceDims];
    int64_t out_strides[kMaxSliceDims];
    int32_t num_dims;

    std::vector<int64_t> OutputDims() const { return {new_dims, new_dims + num_dims}; }
};

SliceMeta CheckSlice(const Tensor &input, const std::vector<int64_t> &starts, const std::vector<int64_t> &ends,
                     const std::vector<int64_t> &steps) {
    const auto &dims = input.Dims();
    CHECK_EQ(starts.size(), dims.size());
    CHECK_EQ(ends.size(), dims.size());
    CHECK_EQ(steps.size(), dims.size());
    CHECK_LE(dims.size(), kMaxSliceDims);

    SliceMeta meta{};
    meta.num_dims = static_cast<int32_t>(dims.size());
    int64_t elements = 1;
    for (int i = 0; i < meta.num_dims; ++i) {
        CHECK_GT(steps[i], 0) << "Slice step must be positive on axis " << i;
        CHECK(0 <= starts[i] && starts[i] <= ends[i] && ends[i] <= dims[i])
            << "Slice range out of bounds on axis " << i;
        if (elements != 0) {
            CHECK_LE(dims[i], std::numeric_limits<int>::max() / elements) << "Slice exceeds tensor size limit";
            elements *= dims[i];
        }
        const int64_t span = ends[i] - starts[i];
        meta.new_dims[i] = span == 0 ? 0 : 1 + (span - 1) / steps[i];
        meta.starts[i] = starts[i];
        meta.steps[i] = steps[i];
    }
    CHECK_EQ(elements, input.NumElements());
    if (elements != 0) {
        int64_t src_stride = 1, dst_stride = 1;
        for (int i = meta.num_dims - 1; i >= 0; --i) {
            meta.in_strides[i] = src_stride;
            meta.out_strides[i] = dst_stride;
            src_stride *= dims[i];
            dst_stride *= meta.new_dims[i];
        }
    }
    return meta;
}

template <typename T, bool backward>
__global__ void SliceKernel(const T *src, T *dst, SliceMeta meta, int64_t total_elements) {
    const int64_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx >= total_elements) {
        return;
    }

    int64_t in_idx = 0;
    for (int i = 0; i < meta.num_dims; ++i) {
        const int64_t idx = (out_idx / meta.out_strides[i]) % meta.new_dims[i];
        in_idx += (meta.starts[i] + idx * meta.steps[i]) * meta.in_strides[i];
    }

    if constexpr (backward) {
        dst[in_idx] = src[out_idx];
    } else {
        dst[out_idx] = src[in_idx];
    }
}

template <bool backward> void LaunchSlice(const Tensor &src, Tensor &dst, const SliceMeta &meta) {
    const int64_t total_elements = backward ? src.NumElements() : dst.NumElements();
    if (total_elements == 0) {
        return;
    }

    const auto device = src.GetDevice();
    const auto stream = dynamic_cast<core::dcu::DcuStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device))
                            ->hip_stream();
    constexpr int threads = 256;
    const int blocks = (total_elements + threads - 1) / threads;
    core::dcu::DispatchDcuFunc<INFINI_ALL_NUMERIC_TYPES>(
        src.Dtype(),
        [&]<typename T>() {
            SliceKernel<T, backward><<<blocks, threads, 0, stream>>>(
                static_cast<const T *>(src.DataPtr()), static_cast<T *>(dst.DataPtr()), meta, total_elements);
            HIP_CHECK(hipGetLastError());
        },
        backward ? "HIP SliceBackward" : "HIP SliceForward");
}
}

std::shared_ptr<Tensor> SliceForward(const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
                                     const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
    const auto meta = CheckSlice(*input, starts, ends, steps);
    auto output = std::make_shared<Tensor>(meta.OutputDims(), input->Dtype(), input->GetDevice());
    LaunchSlice<false>(*input, *output, meta);
    return output;
}

std::shared_ptr<Tensor> SliceBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &input,
                                      const std::vector<int64_t> &starts, const std::vector<int64_t> &ends,
                                      const std::vector<int64_t> &steps) {
    const auto meta = CheckSlice(*input, starts, ends, steps);
    CHECK(input->GetDevice() == grad_output->GetDevice()) << "Slice gradient must be on the input device";
    CHECK(grad_output->Dims() == meta.OutputDims()) << "Slice gradient shape mismatch";
    auto grad_input = std::make_shared<Tensor>(input->Dims(), grad_output->Dtype(), input->GetDevice());
    if (grad_input->NumElements() != 0) {
        grad_input->Fill(0.0);
        LaunchSlice<true>(*grad_output, *grad_input, meta);
    }
    return grad_input;
}
}

#define REGISTER_HIP_SLICE_KERNEL(kernel_name)                                                                         \
    REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, kernel_name,                                       \
                    infini_train::kernels::dcu::kernel_name)

REGISTER_HIP_SLICE_KERNEL(SliceForward)
REGISTER_HIP_SLICE_KERNEL(SliceBackward)

#undef REGISTER_HIP_SLICE_KERNEL
