/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Regression tests for the host-RAM leak in the dynamics target. The converter
// used to keep every operator term, elementary operator and callback context
// it created until it was destroyed, so operators built and discarded in a
// loop accumulated on the heap. Ownership now moves to the stepper or
// expectation that uses the operator (see takeOperatorResources).

#include "CuDensityMatContext.h"
#include "CuDensityMatExpectation.h"
#include "CuDensityMatOpConverter.h"
#include "CuDensityMatTimeStepper.h"
#include "test_Mocks.h"
#include <CuDensityMatErrorHandling.h>
#include <complex>
#include <cstdint>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__GLIBC__)
#include <features.h>
#if __GLIBC_PREREQ(2, 33)
#include <malloc.h>
#define CUDAQ_TEST_HAS_MALLINFO2 1
#endif
#endif

using namespace cudaq;

namespace {

using Parameters = std::unordered_map<std::string, std::complex<double>>;

// A time-dependent operator, so that the converter wraps a scalar callback
// and records its context.
sum_op<matrix_handler> timeDependentOp() {
  auto function = [](const Parameters &parameters) {
    auto entry = parameters.find("alpha");
    if (entry == parameters.end())
      throw std::runtime_error("Cannot find value of parameter alpha");
    return entry->second;
  };
  product_op<matrix_handler> term =
      scalar_operator(function) * boson_op::create(0);
  return sum_op<matrix_handler>(term);
}

#ifdef CUDAQ_TEST_HAS_MALLINFO2
// Bytes currently allocated from the C heap (in use, not merely reserved).
std::int64_t heapInUseBytes() {
  return static_cast<std::int64_t>(mallinfo2().uordblks);
}
#endif

} // namespace

class CuDensityMatOperatorResourcesTest : public ::testing::Test {
protected:
  cudensitymatHandle_t handle_{nullptr};

  void SetUp() override { HANDLE_CUDM_ERROR(cudensitymatCreate(&handle_)); }

  void TearDown() override { HANDLE_CUDM_ERROR(cudensitymatDestroy(handle_)); }
};

// The converter must hand over everything it creates and keep none of it.
// Before the fix it kept all of it until the converter was destroyed.
TEST_F(CuDensityMatOperatorResourcesTest, HandOffEmptiesConverter) {
  const std::vector<std::int64_t> dims = {4};
  const Parameters params{{"alpha", {2.0, 3.0}}};
  auto &converter = dynamics::Context::getCurrentContext()->getOpConverter();

  auto cudmOp =
      converter.convertToCudensitymatOperator(params, timeDependentOp(), dims);
  auto resources = converter.takeOperatorResources();
  EXPECT_FALSE(resources.operatorTerms.empty());
  EXPECT_FALSE(resources.elementaryOperators.empty());
  EXPECT_FALSE(resources.scalarCallbacks.empty());

  // A second hand-off must find nothing: the converter owns nothing now.
  auto leftover = converter.takeOperatorResources();
  EXPECT_TRUE(leftover.deviceBuffers.empty());
  EXPECT_TRUE(leftover.elementaryOperators.empty());
  EXPECT_TRUE(leftover.operatorTerms.empty());
  EXPECT_TRUE(leftover.scalarCallbacks.empty());
  EXPECT_TRUE(leftover.tensorCallbacks.empty());

  // Release in the order the library requires: the operator first, then the
  // resources it references.
  HANDLE_CUDM_ERROR(cudensitymatDestroyOperator(cudmOp));
  dynamics::destroyOperatorResources(resources);
  dynamics::destroyOperatorResources(leftover);
}

// Regression test for the leak itself. Each stepper built from the same
// converter used to keep its operator, terms, elementary operators and
// callback contexts on the heap. Building and destroying many steppers must
// not grow the heap. A single leaked iteration keeps several hundred bytes,
// so the allowance below is far smaller than what a leak would produce.
TEST_F(CuDensityMatOperatorResourcesTest, TimeStepperLoopDoesNotLeakHeap) {
#ifndef CUDAQ_TEST_HAS_MALLINFO2
  GTEST_SKIP() << "heap accounting needs glibc >= 2.33 (mallinfo2)";
#else
  constexpr int kWarmup = 50;
  constexpr int kIterations = 1000;
  constexpr std::int64_t kAllowedGrowthBytes = 64 * 1024;

  const std::vector<std::int64_t> dims = {4};
  const Parameters params{{"alpha", {2.0, 3.0}}};
  auto &converter = dynamics::Context::getCurrentContext()->getOpConverter();

  auto build = [&]() {
    auto cudmOp = converter.convertToCudensitymatOperator(
        params, timeDependentOp(), dims);
    CuDensityMatTimeStepper stepper(handle_, cudmOp,
                                    converter.takeOperatorResources());
  };

  // Warm up first so that lazily initialised library state is not counted.
  for (int i = 0; i < kWarmup; ++i)
    build();

  const std::int64_t before = heapInUseBytes();
  for (int i = 0; i < kIterations; ++i)
    build();
  const std::int64_t growth = heapInUseBytes() - before;

  EXPECT_LE(growth, kAllowedGrowthBytes)
      << "heap grew by " << growth << " bytes over " << kIterations
      << " time steppers";
#endif
}

// Same check for expectations, which own their operator in the same way.
TEST_F(CuDensityMatOperatorResourcesTest, ExpectationLoopDoesNotLeakHeap) {
#ifndef CUDAQ_TEST_HAS_MALLINFO2
  GTEST_SKIP() << "heap accounting needs glibc >= 2.33 (mallinfo2)";
#else
  constexpr int kWarmup = 50;
  constexpr int kIterations = 1000;
  constexpr std::int64_t kAllowedGrowthBytes = 64 * 1024;

  const std::vector<std::int64_t> dims = {10};
  auto &converter = dynamics::Context::getCurrentContext()->getOpConverter();
  auto obs = matrix_op::number(0);

  auto build = [&]() {
    auto cudmOp = converter.convertToCudensitymatOperator({}, obs, dims);
    CuDensityMatExpectation expectation(handle_, cudmOp,
                                        converter.takeOperatorResources());
  };

  for (int i = 0; i < kWarmup; ++i)
    build();

  const std::int64_t before = heapInUseBytes();
  for (int i = 0; i < kIterations; ++i)
    build();
  const std::int64_t growth = heapInUseBytes() - before;

  EXPECT_LE(growth, kAllowedGrowthBytes)
      << "heap grew by " << growth << " bytes over " << kIterations
      << " expectations";
#endif
}

// The expectation's move constructor must transfer its operator and resources
// exactly once. Growing a vector moves its elements, so this forces several
// reallocations. A resource released twice, or never, shows up as a crash or
// as a sanitizer error when the vector is destroyed.
TEST_F(CuDensityMatOperatorResourcesTest, ExpectationMovesKeepOwnership) {
  const std::vector<std::int64_t> dims = {10};
  auto &converter = dynamics::Context::getCurrentContext()->getOpConverter();
  auto obs = matrix_op::number(0);

  std::vector<CuDensityMatExpectation> expectations;
  for (int i = 0; i < 32; ++i) {
    auto cudmOp = converter.convertToCudensitymatOperator({}, obs, dims);
    expectations.emplace_back(handle_, cudmOp,
                              converter.takeOperatorResources());
  }
  EXPECT_EQ(expectations.size(), 32u);
}
