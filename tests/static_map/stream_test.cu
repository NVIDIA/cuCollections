/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuco/detail/__config>
#include <cuco/detail/error.hpp>
#include <cuco/static_map.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/tuple>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/logical.h>
#include <thrust/sequence.h>
#include <thrust/system/cuda/execution_policy.h>

#include <catch2/catch_template_test_macros.hpp>

TEMPLATE_TEST_CASE_SIG("static_map: unique sequence of keys on given stream",
                       "",
                       ((typename Key, typename Value), Key, Value),
                       (int32_t, int32_t),
                       (int32_t, int64_t),
                       (int64_t, int32_t),
                       (int64_t, int64_t)
#if defined(CUCO_HAS_128BIT_ATOMICS)
                         ,
                       (__int128_t, __int128_t)
#endif
)
{
  cudaStream_t stream;
  CUCO_CUDA_TRY(cudaStreamCreate(&stream));

  {  // Scope ensures map is destroyed before stream
    constexpr std::size_t num_keys{500'000};
    auto map = cuco::static_map{num_keys * 2,
                                cuco::empty_key<Key>{-1},
                                cuco::empty_value<Value>{-1},
                                {},
                                cuco::linear_probing<1, cuco::default_hash_function<Key>>{},
                                {},
                                {},
                                {},
                                stream};

    thrust::device_vector<Key> d_keys(num_keys);
    thrust::device_vector<Value> d_values(num_keys);

    thrust::sequence(thrust::device, d_keys.begin(), d_keys.end());
    thrust::sequence(thrust::device, d_values.begin(), d_values.end());

    auto pairs_begin = cuda::make_transform_iterator(
      cuda::make_counting_iterator<int>(0),
      cuda::proclaim_return_type<cuco::pair<Key, Value>>(
        [] __device__(auto i) { return cuco::pair<Key, Value>(i, i); }));

    // bulk function test cases
    SECTION("All inserted keys-value pairs should be correctly recovered during find")
    {
      thrust::device_vector<Value> d_results(num_keys);

      map.insert(pairs_begin, pairs_begin + num_keys, stream);
      map.find(d_keys.begin(), d_keys.end(), d_results.begin(), stream);
      auto zip = thrust::make_zip_iterator(cuda::std::tuple{d_results.begin(), d_values.begin()});

      REQUIRE(thrust::all_of(thrust::cuda::par.on(stream),
                             zip,
                             zip + num_keys,
                             cuda::proclaim_return_type<bool>([] __device__(auto const& p) {
                               return cuda::std::get<0>(p) == cuda::std::get<1>(p);
                             })));
    }

    SECTION("All inserted keys-value pairs should be contained")
    {
      thrust::device_vector<bool> d_contained(num_keys);

      map.insert(pairs_begin, pairs_begin + num_keys, stream);
      map.contains(d_keys.begin(), d_keys.end(), d_contained.begin(), stream);

      REQUIRE(thrust::all_of(thrust::cuda::par.on(stream),
                             d_contained.begin(),
                             d_contained.end(),
                             cuda::std::identity{}));
    }
  }  // map is destroyed here

  CUCO_CUDA_TRY(cudaStreamDestroy(stream));
}
