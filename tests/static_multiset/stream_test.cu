/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuco/detail/__config>
#include <cuco/detail/error.hpp>
#include <cuco/static_multiset.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/iterator>
#include <cuda/std/tuple>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/logical.h>
#include <thrust/sequence.h>
#include <thrust/system/cuda/execution_policy.h>

#include <catch2/catch_template_test_macros.hpp>

TEMPLATE_TEST_CASE_SIG("static_multiset: operations on different stream than constructor",
                       "",
                       ((typename Key), Key),
                       (int32_t),
                       (int64_t)
#if defined(CUCO_HAS_128BIT_ATOMICS)
                         ,
                       (__int128_t)
#endif
)
{
  cudaStream_t constructor_stream;
  cudaStream_t operation_stream;
  CUCO_CUDA_TRY(cudaStreamCreate(&constructor_stream));
  CUCO_CUDA_TRY(cudaStreamCreate(&operation_stream));

  {  // Scope ensures multiset is destroyed before streams
    constexpr std::size_t num_keys{500'000};
    auto multiset =
      cuco::static_multiset{num_keys * 2,
                            cuco::empty_key<Key>{-1},
                            {},
                            cuco::linear_probing<1, cuco::default_hash_function<Key>>{},
                            {},
                            {},
                            {},
                            constructor_stream};

    thrust::device_vector<Key> d_keys(num_keys);
    thrust::sequence(thrust::device, d_keys.begin(), d_keys.end());

    SECTION("Insert and count_each on different stream than constructor")
    {
      multiset.insert(d_keys.begin(), d_keys.end(), operation_stream);

      thrust::device_vector<typename cuco::static_multiset<Key>::size_type> d_counts(num_keys);
      multiset.count_each(d_keys.begin(),
                          d_keys.end(),
                          cuda::std::equal_to<Key>{},
                          cuco::default_hash_function<Key>{},
                          d_counts.begin(),
                          operation_stream);

      REQUIRE(thrust::all_of(
        thrust::cuda::par.on(operation_stream),
        d_counts.begin(),
        d_counts.end(),
        cuda::proclaim_return_type<bool>([] __device__(auto const& count) { return count == 1; })));
    }

    SECTION("Insert and contains on different stream than constructor")
    {
      multiset.insert(d_keys.begin(), d_keys.end(), operation_stream);

      thrust::device_vector<bool> d_contained(num_keys);
      multiset.contains(d_keys.begin(), d_keys.end(), d_contained.begin(), operation_stream);

      REQUIRE(thrust::all_of(thrust::cuda::par.on(operation_stream),
                             d_contained.begin(),
                             d_contained.end(),
                             cuda::std::identity{}));
    }

    SECTION("Insert and find on different stream than constructor")
    {
      multiset.insert(d_keys.begin(), d_keys.end(), operation_stream);

      thrust::device_vector<Key> d_results(num_keys);
      multiset.find(d_keys.begin(), d_keys.end(), d_results.begin(), operation_stream);

      auto zip = thrust::make_zip_iterator(cuda::std::tuple{d_results.begin(), d_keys.begin()});
      REQUIRE(thrust::all_of(thrust::cuda::par.on(operation_stream),
                             zip,
                             zip + num_keys,
                             cuda::proclaim_return_type<bool>([] __device__(auto const& p) {
                               return cuda::std::get<0>(p) == cuda::std::get<1>(p);
                             })));
    }

    SECTION("Insert and retrieve on different stream than constructor")
    {
      multiset.insert(d_keys.begin(), d_keys.end(), operation_stream);

      thrust::device_vector<Key> d_probe_results(num_keys);
      thrust::device_vector<Key> d_match_results(num_keys);
      auto [d_probe_end, d_match_end] = multiset.retrieve(d_keys.begin(),
                                                          d_keys.end(),
                                                          d_probe_results.begin(),
                                                          d_match_results.begin(),
                                                          operation_stream);

      auto const num_retrieved = cuda::std::distance(d_probe_results.begin(), d_probe_end);
      REQUIRE(num_retrieved == num_keys);
    }

    SECTION("Insert and size on different stream than constructor")
    {
      multiset.insert(d_keys.begin(), d_keys.end(), operation_stream);

      auto const size = multiset.size(operation_stream);
      REQUIRE(size == num_keys);
    }

    SECTION("Insert on constructor stream and query on different stream")
    {
      multiset.insert(d_keys.begin(), d_keys.end(), constructor_stream);

      thrust::device_vector<bool> d_contained(num_keys);
      multiset.contains(d_keys.begin(), d_keys.end(), d_contained.begin(), operation_stream);

      REQUIRE(thrust::all_of(thrust::cuda::par.on(operation_stream),
                             d_contained.begin(),
                             d_contained.end(),
                             cuda::std::identity{}));
    }
  }  // multiset is destroyed here

  CUCO_CUDA_TRY(cudaStreamDestroy(operation_stream));
  CUCO_CUDA_TRY(cudaStreamDestroy(constructor_stream));
}
