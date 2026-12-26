#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "tests/common/test_utils.h"

namespace {
using namespace infini_train;
using test::ExpectTensorFloatEqual;
using TensorPtr = std::shared_ptr<Tensor>;
using Dims = std::vector<int64_t>;

Device Dcu() { return Device(Device::DeviceType::kPrivateUse1, 0); }

TensorPtr Values(const std::vector<float> &values, const Dims &dims) {
    return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, Dcu());
}

TensorPtr SliceGrad(const TensorPtr &input, const TensorPtr &dy, int64_t start, int64_t end, int64_t step) {
    return Dispatcher::Instance().Call<TensorPtr>({Dcu().type(), "SliceBackward"}, dy, input, Dims{start}, Dims{end},
                                                  Dims{step});
}

TEST(DcuSlice, RejectsInvalidRangesBeforeForwardAndBackward) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    auto input = Values({1, 2, 3, 4}, {4});
    EXPECT_DEATH(input->Slice(0, 0, 4, 0), "Slice step must be positive");
    EXPECT_DEATH(input->Slice(0, -1, 3, 1), "Slice range out of bounds");
    EXPECT_DEATH(input->Slice(0, 0, 5, 1), "Slice range out of bounds");
    EXPECT_DEATH(SliceGrad(input, input, 0, 4, 0), "Slice step must be positive");
    EXPECT_DEATH(SliceGrad(input, input, -1, 3, 1), "Slice range out of bounds");
    EXPECT_DEATH(SliceGrad(input, input, 0, 5, 1), "Slice range out of bounds");
    EXPECT_DEATH(SliceGrad(input, input, 0, 4, 2), "Slice gradient shape mismatch");
}

TEST(DcuSlice, EmptySliceAndLargeStep) {
    auto input = Values({1, 2, 3, 4}, {4});
    auto empty = input->Slice(0, 4, 4, 1);
    ASSERT_EQ(empty->Dims(), Dims{0});
    ExpectTensorFloatEqual(SliceGrad(input, empty, 4, 4, 1), {0, 0, 0, 0});
    auto empty_input = empty->Slice(0, 0, 0, 1);
    EXPECT_EQ(SliceGrad(empty, empty_input, 0, 0, 1)->NumElements(), 0);
    const auto step = std::numeric_limits<int64_t>::max();
    auto first = input->Slice(0, 1, 4, step);
    ASSERT_EQ(first->Dims(), Dims{1});
    ExpectTensorFloatEqual(first, 2.0f);
    ExpectTensorFloatEqual(SliceGrad(input, first, 1, 4, step), {0, 2, 0, 0});
}

TEST(DcuSlice, StridedSlicesShareForwardAndBackwardOffsets) {
    auto input = Values({1, 2, 3, 4, 5, 6, 7, 8}, {2, 4});
    input->set_requires_grad(true);
    auto output = input->Slice(-1, 1, 4, 2);
    ASSERT_EQ(output->Dims(), (Dims{2, 2}));
    ExpectTensorFloatEqual(output, {2, 4, 6, 8});
    output->Backward(Values({1, 3, 5, 7}, {2, 2}));
    ExpectTensorFloatEqual(input->grad(), {0, 1, 0, 3, 0, 5, 0, 7});
}

TEST(DcuMatmul, RejectsMixedStorageWithoutAutocast) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    AutocastGuard guard(AutocastContext{});
    auto fp32 = Values(std::vector<float>(32 * 32, 1.0f), {32, 32});
    auto bf16 = std::make_shared<Tensor>(fp32->To(DataType::kBFLOAT16));
    auto cpu = std::make_shared<Tensor>(fp32->To(Device()));
    EXPECT_DEATH(fp32->Matmul(bf16), "GEMM operands must have the same dtype");
    EXPECT_DEATH(bf16->Matmul(fp32), "GEMM operands must have the same dtype");
    EXPECT_DEATH(fp32->Matmul(cpu), "GEMM operands must be on the same device");
}

TEST(DcuMatmul, SameDtypeAndExplicitAutocast) {
    auto fp32 = Values(std::vector<float>(32 * 32, 1.0f), {32, 32});
    auto bf16 = std::make_shared<Tensor>(fp32->To(DataType::kBFLOAT16));
    const auto check = [&](const TensorPtr &result, DataType dtype) {
        ASSERT_EQ(result->Dims(), fp32->Dims());
        ASSERT_EQ(result->Dtype(), dtype);
        ExpectTensorFloatEqual(std::make_shared<Tensor>(result->To(DataType::kFLOAT32)), 32.0f);
    };
    check(fp32->Matmul(fp32), DataType::kFLOAT32);
    check(bf16->Matmul(bf16), DataType::kBFLOAT16);
    AutocastGuard guard(Dcu().type(), DataType::kBFLOAT16);
    check(fp32->Matmul(bf16), DataType::kBFLOAT16);
    check(bf16->Matmul(fp32), DataType::kBFLOAT16);
}

TEST(DcuMatmul, EmptyReductionReturnsZero) {
    auto lhs = std::make_shared<Tensor>(Dims{2, 0}, DataType::kFLOAT32, Dcu());
    auto rhs = std::make_shared<Tensor>(Dims{0, 3}, DataType::kFLOAT32, Dcu());
    auto result = lhs->Matmul(rhs);
    ASSERT_EQ(result->Dims(), (Dims{2, 3}));
    ExpectTensorFloatEqual(result, 0.0f);
}

TEST(DcuMatmul, ValidatesOutputSizeAndGradientShapeBeforeBlas) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    auto lhs = std::make_shared<Tensor>(Dims{65536, 1}, DataType::kFLOAT32, Dcu());
    auto rhs = std::make_shared<Tensor>(Dims{1, 65536}, DataType::kFLOAT32, Dcu());
    EXPECT_DEATH(lhs->Matmul(rhs), "Matmul exceeds tensor size limit");
    auto a = Values({1, 2, 3, 4}, {2, 2});
    auto dy = Values({1, 2}, {2, 1});
    auto &dispatcher = Dispatcher::Instance();
    EXPECT_DEATH(dispatcher.Call<TensorPtr>({Dcu().type(), "MatmulBackwardOther"}, a, dy, a->Dims()),
                 "Matmul gradient column mismatch");
}

TEST(DcuMatmul, RectangularGradients) {
    auto lhs = Values({1, 2, 3, 4, 5, 6}, {2, 3});
    auto rhs = Values({1, 2, 1, 2, 1, 2}, {3, 2});
    lhs->set_requires_grad(true);
    rhs->set_requires_grad(true);
    auto output = lhs->Matmul(rhs);
    ExpectTensorFloatEqual(output, {6, 12, 15, 30});
    output->Backward(Values({1, 2, 3, 4}, {2, 2}));
    ExpectTensorFloatEqual(lhs->grad(), {5, 5, 5, 11, 11, 11});
    ExpectTensorFloatEqual(rhs->grad(), {13, 18, 17, 24, 21, 30});
}

void ExpectCpuResult(const TensorPtr &actual, const TensorPtr &expected) {
    ASSERT_EQ(actual->GetDevice(), Dcu());
    ASSERT_EQ(actual->Dims(), expected->Dims());
    ASSERT_EQ(actual->Dtype(), expected->Dtype());
    ASSERT_EQ(actual->NumElements(), expected->NumElements());
    if (expected->NumElements() > 0) {
        const auto *values = static_cast<const float *>(expected->DataPtr());
        ExpectTensorFloatEqual(actual, std::vector<float>(values, values + expected->NumElements()));
    }
}

void CheckEmbedding(const Dims &dims, const std::vector<int64_t> &indices) {
    auto host_indices = std::make_shared<Tensor>(dims, DataType::kINT64, Device());
    ASSERT_EQ(host_indices->NumElements(), indices.size());
    if (!indices.empty()) {
        std::copy(indices.begin(), indices.end(), static_cast<int64_t *>(host_indices->DataPtr()));
    }
    auto weight = std::make_shared<Tensor>(Dims{5, 4}, DataType::kFLOAT32, Device());
    auto *table = static_cast<float *>(weight->DataPtr());
    std::iota(table, table + weight->NumElements(), 1.0f);
    auto &dispatcher = Dispatcher::Instance();
    auto expected = dispatcher.Call<TensorPtr>({Device().type(), "EmbeddingForward"}, host_indices, weight);
    auto dy = std::make_shared<Tensor>(expected->Dims(), DataType::kFLOAT32, Device());
    if (!indices.empty()) {
        auto *grad = static_cast<float *>(dy->DataPtr());
        std::iota(grad, grad + dy->NumElements(), 1.0f);
    }
    auto dw = dispatcher.Call<TensorPtr>({Device().type(), "EmbeddingBackward"}, host_indices, weight->Dims(), dy);

    const auto to_dcu = [](const TensorPtr &host) {
        return host->NumElements() == 0 ? std::make_shared<Tensor>(host->Dims(), host->Dtype(), Dcu())
                                        : std::make_shared<Tensor>(host->To(Dcu()));
    };
    auto input = to_dcu(host_indices);
    auto output = dispatcher.Call<TensorPtr>({Dcu().type(), "EmbeddingForward"}, input, to_dcu(weight));
    ExpectCpuResult(output, expected);
    auto grad = dispatcher.Call<TensorPtr>({Dcu().type(), "EmbeddingBackward"}, input, weight->Dims(), to_dcu(dy));
    ExpectCpuResult(grad, dw);
}

TEST(DcuEmbedding, RepeatedMultidimensionalIndices) { CheckEmbedding({2, 2, 2}, {3, 0, 1, 3, 1, 4, 0, 1}); }
TEST(DcuEmbedding, ScalarIndex) { CheckEmbedding({}, {3}); }
TEST(DcuEmbedding, EmptyIndices) { CheckEmbedding({2, 0, 3}, {}); }
}
