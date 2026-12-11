/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuco/detail/__config>
#include <cuco/hash_functions.cuh>
#include <cuco/static_map.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/functional>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/logical.h>

#include <catch2/catch_template_test_macros.hpp>

using size_type = std::size_t;

template <typename Key, typename Hash>
void test_hash_function()
{
  using Value = int64_t;

  constexpr size_type num_keys{400};

  auto map = cuco::static_map<Key,
                              Value,
                              cuco::extent<size_type>,
                              cuda::thread_scope_device,
                              cuda::std::equal_to<Key>,
                              cuco::linear_probing<1, Hash>,
                              cuco::cuda_allocator<cuda::std::byte>,
                              cuco::storage<2>>{
    num_keys, cuco::empty_key<Key>{-1}, cuco::empty_value<Value>{-1}};

  auto keys_begin = cuda::counting_iterator<Key>(1);

  auto pairs_begin = cuda::make_transform_iterator(
    keys_begin, cuda::proclaim_return_type<cuco::pair<Key, Value>>([] __device__(auto i) {
      return cuco::pair<Key, Value>(i, i);
    }));

  thrust::device_vector<bool> d_keys_exist(num_keys);

  map.insert(pairs_begin, pairs_begin + num_keys);

  REQUIRE(map.size() == num_keys);

  map.contains(keys_begin, keys_begin + num_keys, d_keys_exist.begin());

  REQUIRE(thrust::all_of(
    thrust::device, d_keys_exist.begin(), d_keys_exist.end(), cuda::std::identity{}));
}

TEMPLATE_TEST_CASE_SIG("static_map hash tests",
                       "",
                       ((typename Key)),
                       (int32_t),
                       (int64_t)
#if defined(CUCO_HAS_128BIT_ATOMICS)
                         ,
                       (__int128_t)
#endif
)
{
  test_hash_function<Key, cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>>();
#if defined(CUCO_HAS_INT128)
  test_hash_function<Key, cuda::hash<Key, cuda::hash_algorithm::murmurhash3_x64_128>>();
#endif
  test_hash_function<Key, cuda::hash<Key, cuda::hash_algorithm::xxhash_32>>();
  test_hash_function<Key, cuda::hash<Key>>();
}
