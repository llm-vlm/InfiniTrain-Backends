#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include <hipblas/hipblas.h>
#include <hipcub/hipcub.hpp>

#include "common/common_dcu.h"
#include "common/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "runtime/dcu_dispatch.h"
#include "runtime/dcu_runtime_common.h"

namespace infini_train::kernels::dcu {

namespace {
struct LinearGradFlags {
    bool input = false;
    bool weight = false;
    bool bias = false;
};

void CheckGemmOperand(const Tensor &input, const Tensor &other) {
    CHECK(input.GetDevice() == other.GetDevice()) << "GEMM operands must be on the same device";
    CHECK(input.Dtype() == other.Dtype()) << "GEMM operands must have the same dtype";
    CHECK(input.Dtype() == DataType::kFLOAT32 || input.Dtype() == DataType::kBFLOAT16) << "Unsupported GEMM dtype";
}

struct MatmulShape {
    int64_t m, k, n, bs;
};

MatmulShape CheckMatmulShape(const std::vector<int64_t> &lhs, const std::vector<int64_t> &rhs,
                             const std::vector<int64_t> *grad = nullptr) {
    const size_t rank = lhs.size();
    CHECK_GE(rank, 2);
    CHECK_EQ(rank, rhs.size());
    if (grad) {
        CHECK_EQ(rank, grad->size());
    }
    constexpr int64_t limit = std::numeric_limits<int>::max();
    int64_t batch = 1;
    for (size_t i = 0; i < rank - 2; ++i) {
        CHECK_EQ(lhs[i], rhs[i]) << "Batch dims must match";
        if (grad) {
            CHECK_EQ(lhs[i], (*grad)[i]) << "Matmul gradient batch mismatch";
        }
        CHECK_GE(lhs[i], 0);
        CHECK_LE(lhs[i], limit);
        batch *= lhs[i];
        CHECK_LE(batch, limit) << "Matmul exceeds tensor size limit";
    }
    const int64_t m = lhs[rank - 2], k = lhs.back(), n = rhs.back();
    CHECK_EQ(k, rhs[rank - 2]);
    if (grad) {
        CHECK_EQ(m, (*grad)[rank - 2]) << "Matmul gradient row mismatch";
        CHECK_EQ(n, grad->back()) << "Matmul gradient column mismatch";
    }
    for (int64_t dim : {m, k, n}) {
        CHECK_GE(dim, 0);
        CHECK_LE(dim, limit);
    }
    CHECK_LE(batch * m, limit) << "Matmul exceeds tensor size limit";
    CHECK_LE(batch * k, limit) << "Matmul exceeds tensor size limit";
    CHECK_LE(batch * m * k, limit) << "Matmul exceeds tensor size limit";
    CHECK_LE(batch * k * n, limit) << "Matmul exceeds tensor size limit";
    CHECK_LE(batch * m * n, limit) << "Matmul exceeds tensor size limit";
    return {m, k, n, batch};
}
}

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other) {
    CheckGemmOperand(*input, *other);
    const auto [m, k, n, bs] = CheckMatmulShape(input->Dims(), other->Dims());
    auto dtype = input->Dtype();
    auto output_dims = input->Dims();
    output_dims.back() = n;
    auto output = std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());
    if (output->NumElements() == 0) {
        return output;
    }
    if (k == 0) {
        output->Fill(0.0);
        return output;
    }

    auto device = input->GetDevice();
    const float alpha = 1.0f, beta = 0.0f;
    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    int lda = n;
    int ldb = k;
    int ldc = n;
    int64_t stride_a = n * k;
    int64_t stride_b = k * m;
    int64_t stride_c = m * n;

    switch (dtype) {
        DISPATCH_CASE(WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                          handle, HIPBLAS_OP_N, HIPBLAS_OP_N, n, m, k, &alpha, other->DataPtr(), HIPBLAS_R_32F, lda,
                          stride_a, input->DataPtr(), HIPBLAS_R_32F, ldb, stride_b, &beta, output->DataPtr(),
                          HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
                      DataType::kFLOAT32)
        DISPATCH_CASE(WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                          handle, HIPBLAS_OP_N, HIPBLAS_OP_N, n, m, k, &alpha, other->DataPtr(), HIPBLAS_R_16B, lda,
                          stride_a, input->DataPtr(), HIPBLAS_R_16B, ldb, stride_b, &beta, output->DataPtr(),
                          HIPBLAS_R_16B, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
                      DataType::kBFLOAT16)
    default:
        LOG_UNSUPPORTED_DTYPE(dtype, "HIP MatmulForward");
    }

    return output;
}

std::shared_ptr<Tensor> MatmulBackwardInput(const std::shared_ptr<Tensor> &other,
                                            const std::shared_ptr<Tensor> &grad_output,
                                            const std::vector<int64_t> &input_dims) {
    CHECK(other->GetDevice() == grad_output->GetDevice()) << "Matmul gradient must be on the operand device";
    const auto [m, k, n, bs] = CheckMatmulShape(input_dims, other->Dims(), &grad_output->Dims());
    auto compute_dtype = other->Dtype();
    CHECK(compute_dtype == DataType::kFLOAT32 || compute_dtype == DataType::kBFLOAT16);
    auto output_dtype = (compute_dtype == DataType::kBFLOAT16) ? DataType::kFLOAT32 : compute_dtype;
    auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype, grad_output->GetDevice());
    if (grad_input->NumElements() == 0) {
        return grad_input;
    }
    if (n == 0) {
        grad_input->Fill(0.0);
        return grad_input;
    }
    auto grad_output_dtype = grad_output->Dtype();
    auto grad_output_promoted
        = grad_output_dtype == compute_dtype ? grad_output : std::make_shared<Tensor>(grad_output->To(compute_dtype));

    auto device = grad_output->GetDevice();
    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    const float alpha = 1.0f, beta = 0.0f;
    const int lda = n, ldb = n, ldc = k;
    const int64_t stride_a = k * n;
    const int64_t stride_b = n * m;
    const int64_t stride_c = m * k;
    switch (compute_dtype) {
        DISPATCH_CASE(
            WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                handle, HIPBLAS_OP_T, HIPBLAS_OP_N, k, m, n, &alpha, other->DataPtr(), HIPBLAS_R_32F, lda, stride_a,
                grad_output_promoted->DataPtr(), HIPBLAS_R_32F, ldb, stride_b, &beta, grad_input->DataPtr(),
                HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
            DataType::kFLOAT32)
        DISPATCH_CASE(
            WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                handle, HIPBLAS_OP_T, HIPBLAS_OP_N, k, m, n, &alpha, other->DataPtr(), HIPBLAS_R_16B, lda, stride_a,
                grad_output_promoted->DataPtr(), HIPBLAS_R_16B, ldb, stride_b, &beta, grad_input->DataPtr(),
                HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
            DataType::kBFLOAT16)
    }

    return grad_input;
}

std::shared_ptr<Tensor> MatmulBackwardOther(const std::shared_ptr<Tensor> &input,
                                            const std::shared_ptr<Tensor> &grad_output,
                                            const std::vector<int64_t> &other_dims) {
    CHECK(input->GetDevice() == grad_output->GetDevice()) << "Matmul gradient must be on the operand device";
    const auto [m, k, n, bs] = CheckMatmulShape(input->Dims(), other_dims, &grad_output->Dims());
    auto compute_dtype = input->Dtype();
    CHECK(compute_dtype == DataType::kFLOAT32 || compute_dtype == DataType::kBFLOAT16);
    auto output_dtype = (compute_dtype == DataType::kBFLOAT16) ? DataType::kFLOAT32 : compute_dtype;
    auto grad_other = std::make_shared<Tensor>(other_dims, output_dtype, grad_output->GetDevice());
    if (grad_other->NumElements() == 0) {
        return grad_other;
    }
    if (m == 0) {
        grad_other->Fill(0.0);
        return grad_other;
    }
    auto grad_output_dtype = grad_output->Dtype();
    auto grad_output_promoted
        = grad_output_dtype == compute_dtype ? grad_output : std::make_shared<Tensor>(grad_output->To(compute_dtype));

    auto device = grad_output->GetDevice();
    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    const float alpha = 1.0f, beta = 0.0f;
    const int lda = n, ldb = k, ldc = n;
    const int64_t stride_a = n * m;
    const int64_t stride_b = k * m;
    const int64_t stride_c = n * k;
    switch (compute_dtype) {
        DISPATCH_CASE(
            WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                handle, HIPBLAS_OP_N, HIPBLAS_OP_T, n, k, m, &alpha, grad_output_promoted->DataPtr(), HIPBLAS_R_32F,
                lda, stride_a, input->DataPtr(), HIPBLAS_R_32F, ldb, stride_b, &beta, grad_other->DataPtr(),
                HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
            DataType::kFLOAT32)
        DISPATCH_CASE(
            WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                handle, HIPBLAS_OP_N, HIPBLAS_OP_T, n, k, m, &alpha, grad_output_promoted->DataPtr(), HIPBLAS_R_16B,
                lda, stride_a, input->DataPtr(), HIPBLAS_R_16B, ldb, stride_b, &beta, grad_other->DataPtr(),
                HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
            DataType::kBFLOAT16)
    }

    return grad_other;
}

template <typename T> __global__ void BiasCopyKernel(T *output, const T *bias, int bs, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bs * out_features) {
        return;
    }
    int j = idx % out_features;
    output[idx] = bias[j];
}

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
                                      bool transpose, const std::shared_ptr<Tensor> &bias) {
    CheckGemmOperand(*input, *weight);
    if (bias) {
        CheckGemmOperand(*input, *bias);
    }
    const auto &input_dims = input->Dims();
    CHECK_GE(input_dims.size(), 2);
    const int64_t bs
        = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(), int64_t{1}, std::multiplies<int64_t>{});
    const int64_t in_features = *input_dims.rbegin();

    const auto &weight_dims = weight->Dims();
    CHECK_EQ(weight_dims.size(), 2);
    CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);

    const int64_t out_features = weight_dims[transpose ? 0 : 1];

    auto dtype = input->Dtype();
    auto output_dims = input_dims;
    *output_dims.rbegin() = out_features;
    auto output = std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

    auto device = input->GetDevice();
    const auto &hip_stream = dynamic_cast<infini_train::core::dcu::DcuStream *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
                                 ->hip_stream();

    if (bias) {
        CHECK_EQ(bias->Dims().size(), 1);
        CHECK_EQ(bias->Dims()[0], out_features);
        int threads_per_block = 256;
        int num_blocks = (bs * out_features + threads_per_block - 1) / threads_per_block;

        core::dcu::DispatchDcuFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
            dtype,
            [=]<typename T>() {
                BiasCopyKernel<<<num_blocks, threads_per_block, 0, hip_stream>>>(
                    static_cast<T *>(output->DataPtr()), static_cast<const T *>(bias->DataPtr()), bs, out_features);
            },
            "HIP LinearForward");
    }

    const float alpha = 1.0f;
    const float beta = bias ? 1.0f : 0.0f;
    auto trans_a = transpose ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    auto trans_b = HIPBLAS_OP_N;
    auto lda = transpose ? in_features : out_features;
    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    switch (input->Dtype()) {
        DISPATCH_CASE(WRAP({
                          HIPBLAS_CHECK(hipblasSgemm(handle, trans_a, trans_b, out_features, bs, in_features, &alpha,
                                                     static_cast<const float *>(weight->DataPtr()), lda,
                                                     static_cast<const float *>(input->DataPtr()), in_features, &beta,
                                                     static_cast<float *>(output->DataPtr()), out_features));
                      }),
                      DataType::kFLOAT32)
        DISPATCH_CASE(WRAP({
                          HIPBLAS_CHECK(hipblasGemmEx(
                              handle, trans_a, trans_b, out_features, bs, in_features, &alpha, weight->DataPtr(),
                              HIPBLAS_R_16B, lda, input->DataPtr(), HIPBLAS_R_16B, in_features, &beta,
                              output->DataPtr(), HIPBLAS_R_16B, out_features, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
                      }),
                      DataType::kBFLOAT16)
    }

    return output;
}

template <int BLOCK_SIZE, typename TIn, typename TOut>
__global__ void ReduceBiasKernel(const TIn *__restrict__ input, TOut *__restrict__ output, int batch_size,
                                 int out_features) {
    using BlockReduce = hipcub::BlockReduce<float, BLOCK_SIZE>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    const int feature = blockIdx.x;
    float sum = 0.0f;

    for (int batch = threadIdx.x; batch < batch_size; batch += blockDim.x) {
        sum += common::dcu::Cast<float>(input[static_cast<size_t>(batch) * out_features + feature]);
    }

    float reduced = BlockReduce(temp_storage).Sum(sum);

    if (threadIdx.x == 0) {
        output[feature] = reduced;
    }
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
LinearBackward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight, bool transpose,
               int64_t in_features, int64_t out_features, const std::vector<int64_t> &input_dims,
               const std::shared_ptr<Tensor> &grad_output, bool bias, LinearGradFlags grad_flags) {
    const auto compute_grad_input = grad_flags.input;
    const auto compute_grad_weight = grad_flags.weight;
    const auto compute_grad_bias = grad_flags.bias;
    CHECK(!input || input->GetDevice() == grad_output->GetDevice());
    CHECK(!weight || weight->GetDevice() == grad_output->GetDevice());

    CHECK_GE(input_dims.size(), 2);
    const int64_t bs
        = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(), int64_t{1}, std::multiplies<int64_t>{});

    const std::vector<int64_t> weight_dims
        = transpose ? std::vector<int64_t>{out_features, in_features} : std::vector<int64_t>{in_features, out_features};

    auto dtype = grad_output->Dtype();

    DataType input_dtype = input ? input->Dtype() : (weight ? weight->Dtype() : dtype);
    DataType weight_dtype = weight ? weight->Dtype() : (input ? input->Dtype() : dtype);
    DataType compute_dtype = PromoteDataTypes(input_dtype, weight_dtype);

    auto grad_output_promoted
        = dtype == compute_dtype ? grad_output : std::make_shared<Tensor>(grad_output->To(compute_dtype));

    auto grad_input_dtype = compute_dtype;
    auto parameter_grad_dtype = (compute_dtype == DataType::kBFLOAT16) ? DataType::kFLOAT32 : compute_dtype;

    std::shared_ptr<Tensor> grad_input = nullptr;
    std::shared_ptr<Tensor> grad_weight = nullptr;
    std::shared_ptr<Tensor> grad_bias = nullptr;

    if (compute_grad_input) {
        grad_input = std::make_shared<Tensor>(input_dims, grad_input_dtype, grad_output->GetDevice());
    }
    if (compute_grad_weight) {
        grad_weight = std::make_shared<Tensor>(weight_dims, parameter_grad_dtype, grad_output->GetDevice());
    }
    if (compute_grad_bias && bias) {
        grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{out_features}, parameter_grad_dtype,
                                             grad_output->GetDevice());
    }

    auto device = grad_output->GetDevice();
    const auto &hip_stream = dynamic_cast<infini_train::core::dcu::DcuStream *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
                                 ->hip_stream();

    float alpha = 1.0f;
    float beta = 0.0f;

    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    switch (compute_dtype) {
        DISPATCH_CASE(
            WRAP({
                if (compute_grad_input) {
                    CHECK(weight != nullptr)
                        << "compute_grad_input=true but weight is nullptr (selective save mismatch)";
                    auto weight_promoted
                        = weight_dtype == compute_dtype ? weight : std::make_shared<Tensor>(weight->To(compute_dtype));
                    auto trans_a1 = transpose ? HIPBLAS_OP_N : HIPBLAS_OP_T;
                    auto lda1 = transpose ? in_features : out_features;
                    HIPBLAS_CHECK(hipblasSgemm(handle, trans_a1, HIPBLAS_OP_N, in_features, bs, out_features, &alpha,
                                               static_cast<const float *>(weight_promoted->DataPtr()), lda1,
                                               static_cast<const float *>(grad_output_promoted->DataPtr()),
                                               out_features, &beta, static_cast<float *>(grad_input->DataPtr()),
                                               in_features));
                }
                if (compute_grad_weight) {
                    CHECK(input != nullptr)
                        << "compute_grad_weight=true but input is nullptr (selective save mismatch)";
                    auto input_promoted
                        = input_dtype == compute_dtype ? input : std::make_shared<Tensor>(input->To(compute_dtype));
                    auto trans_a2 = HIPBLAS_OP_N;
                    auto trans_b2 = HIPBLAS_OP_T;
                    int m2 = transpose ? in_features : out_features;
                    int n2 = transpose ? out_features : in_features;
                    const void *a2 = transpose ? input_promoted->DataPtr() : grad_output_promoted->DataPtr();
                    const void *b2 = transpose ? grad_output_promoted->DataPtr() : input_promoted->DataPtr();
                    auto lda2 = transpose ? in_features : out_features;
                    auto ldb2 = transpose ? out_features : in_features;
                    auto ldc2 = transpose ? in_features : out_features;
                    HIPBLAS_CHECK(hipblasSgemm(handle, trans_a2, trans_b2, m2, n2, bs, &alpha,
                                               static_cast<const float *>(a2), lda2, static_cast<const float *>(b2),
                                               ldb2, &beta, static_cast<float *>(grad_weight->DataPtr()), ldc2));
                }
                if (compute_grad_bias && bias) {
                    constexpr int BLOCK_SIZE = 256;
                    int threads_per_block = BLOCK_SIZE;
                    int num_blocks = out_features;
                    ReduceBiasKernel<BLOCK_SIZE><<<num_blocks, threads_per_block, 0, hip_stream>>>(
                        static_cast<const float *>(grad_output_promoted->DataPtr()),
                        static_cast<float *>(grad_bias->DataPtr()), bs, out_features);
                }
            }),
            DataType::kFLOAT32)
        DISPATCH_CASE(
            WRAP({
                if (compute_grad_input) {
                    CHECK(weight != nullptr)
                        << "compute_grad_input=true but weight is nullptr (selective save mismatch)";
                    auto weight_promoted
                        = weight_dtype == compute_dtype ? weight : std::make_shared<Tensor>(weight->To(compute_dtype));
                    auto trans_a1 = transpose ? HIPBLAS_OP_N : HIPBLAS_OP_T;
                    auto lda1 = transpose ? in_features : out_features;
                    HIPBLAS_CHECK(hipblasGemmEx(handle, trans_a1, HIPBLAS_OP_N, in_features, bs, out_features, &alpha,
                                                weight_promoted->DataPtr(), HIPBLAS_R_16B, lda1,
                                                grad_output_promoted->DataPtr(), HIPBLAS_R_16B, out_features, &beta,
                                                grad_input->DataPtr(), HIPBLAS_R_16B, in_features, HIPBLAS_R_32F,
                                                HIPBLAS_GEMM_DEFAULT));
                }
                if (compute_grad_weight) {
                    CHECK(input != nullptr)
                        << "compute_grad_weight=true but input is nullptr (selective save mismatch)";
                    auto input_promoted
                        = input_dtype == compute_dtype ? input : std::make_shared<Tensor>(input->To(compute_dtype));
                    auto trans_a2 = HIPBLAS_OP_N;
                    auto trans_b2 = HIPBLAS_OP_T;
                    int m2 = transpose ? in_features : out_features;
                    int n2 = transpose ? out_features : in_features;
                    const void *a2 = transpose ? input_promoted->DataPtr() : grad_output_promoted->DataPtr();
                    const void *b2 = transpose ? grad_output_promoted->DataPtr() : input_promoted->DataPtr();
                    auto lda2 = transpose ? in_features : out_features;
                    auto ldb2 = transpose ? out_features : in_features;
                    auto ldc2 = transpose ? in_features : out_features;
                    HIPBLAS_CHECK(hipblasGemmEx(handle, trans_a2, trans_b2, m2, n2, bs, &alpha, a2, HIPBLAS_R_16B, lda2,
                                                b2, HIPBLAS_R_16B, ldb2, &beta, grad_weight->DataPtr(), HIPBLAS_R_32F,
                                                ldc2, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
                }
                if (compute_grad_bias && bias) {
                    constexpr int BLOCK_SIZE = 256;
                    int threads_per_block = BLOCK_SIZE;
                    int num_blocks = out_features;
                    ReduceBiasKernel<BLOCK_SIZE><<<num_blocks, threads_per_block, 0, hip_stream>>>(
                        static_cast<const hip_bfloat16 *>(grad_output_promoted->DataPtr()),
                        static_cast<float *>(grad_bias->DataPtr()), bs, out_features);
                }
            }),
            DataType::kBFLOAT16)
    }

    return {grad_input, grad_weight, grad_bias};
}

std::shared_ptr<Tensor> LinearBackwardInput(const std::shared_ptr<Tensor> &weight,
                                            const std::shared_ptr<Tensor> &grad_output, bool transpose,
                                            int64_t in_features, int64_t out_features,
                                            const std::vector<int64_t> &input_dims) {
    auto [grad_input, grad_weight, grad_bias]
        = LinearBackward(nullptr, weight, transpose, in_features, out_features, input_dims, grad_output, false,
                         LinearGradFlags{.input = true});
    return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeight(const std::shared_ptr<Tensor> &input,
                                             const std::shared_ptr<Tensor> &grad_output, bool transpose,
                                             int64_t in_features, int64_t out_features) {
    auto [grad_input, grad_weight, grad_bias]
        = LinearBackward(input, nullptr, transpose, in_features, out_features, input->Dims(), grad_output, false,
                         LinearGradFlags{.weight = true});
    return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
    auto [grad_input, grad_weight, grad_bias] = LinearBackward(
        nullptr, nullptr, true, 0, out_features, grad_output->Dims(), grad_output, true, LinearGradFlags{.bias = true});
    return grad_bias;
}
}

#define REGISTER_HIP_LINEAR_KERNEL(kernel_name)                                                                        \
    REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, kernel_name,                                       \
                    infini_train::kernels::dcu::kernel_name)

REGISTER_HIP_LINEAR_KERNEL(MatmulForward)
REGISTER_HIP_LINEAR_KERNEL(MatmulBackwardInput)
REGISTER_HIP_LINEAR_KERNEL(MatmulBackwardOther)
REGISTER_HIP_LINEAR_KERNEL(LinearForward)
REGISTER_HIP_LINEAR_KERNEL(LinearBackwardInput)
REGISTER_HIP_LINEAR_KERNEL(LinearBackwardWeight)
REGISTER_HIP_LINEAR_KERNEL(LinearBackwardBias)

#undef REGISTER_HIP_LINEAR_KERNEL
