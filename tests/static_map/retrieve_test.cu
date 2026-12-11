/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <test_utils.hpp>

#include <cuco/detail/__config>
#include <cuco/static_map.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/iterator>
#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/sort.h>

#include <catch2/catch_template_test_macros.hpp>

using size_type = int32_t;

int32_t constexpr SENTINEL = -1;

template <typename Key, typename Value>
struct make_pair {
  __host__ __device__ cuco::pair<Key, Value> operator()(size_type i) const
  {
    return cuco::pair<Key, Value>{i, i};
  }
};

template <typename Map>
void test_unique_sequence(Map& map, size_type num_keys)
{
  using Key   = typename Map::key_type;
  using Value = typename Map::mapped_type;

  auto keys_begin  = cuda::counting_iterator<Key>{0};
  auto pairs_begin = cuda::make_transform_iterator(cuda::make_counting_iterator<size_type>(0),
                                                   make_pair<Key, Value>{});

  thrust::device_vector<cuco::pair<Key, Value>> d_results(num_keys);
  auto output_begin = d_results.begin();

  SECTION("Non-inserted keys have empty retrieval output")
  {
    auto const count = map.count(keys_begin, keys_begin + num_keys);
    thrust::device_vector<cuco::pair<Key, Value>> d_results(num_keys);

    REQUIRE(count == 0);

    auto const [_, output_end] =
      map.retrieve(keys_begin, keys_begin + num_keys, cuda::discard_iterator{}, d_results.begin());
    auto const size = std::distance(d_results.begin(), output_end);

    REQUIRE(size == 0);
  }

  map.insert(pairs_begin, pairs_begin + num_keys);

  SECTION("Total count should be equal to the number of inserted pairs.")
  {
    // Count matching keys
    auto const count = map.count(keys_begin, keys_begin + num_keys);

    REQUIRE(count == num_keys);

    auto [_, output_end] =
      map.retrieve(keys_begin, keys_begin + num_keys, cuda::discard_iterator{}, output_begin);
    auto const size = cuda::std::distance(output_begin, output_end);

    REQUIRE(size == num_keys);

    // sort before compare
    thrust::sort(
      thrust::device,
      d_results.begin(),
      d_results.end(),
      [] __device__(cuco::pair<Key, Value> const& lhs, cuco::pair<Key, Value> const& rhs) {
        return lhs.first < rhs.first;
      });

    REQUIRE(thrust::equal(thrust::device,
                          pairs_begin,
                          pairs_begin + num_keys,
                          output_begin,
                          [] __device__(cuco::pair<Key, Value> lhs, cuco::pair<Key, Value> rhs) {
                            return lhs.first == rhs.first and lhs.second == rhs.second;
                          }));
  }
}

TEMPLATE_TEST_CASE_SIG(
  "static_map: retrieve tests",
  "",
  ((typename Key, typename Value, cuco::test::probe_sequence Probe, int CGSize),
   Key,
   Value,
   Probe,
   CGSize),
  (int32_t, int32_t, cuco::test::probe_sequence::double_hashing, 1),
  (int32_t, int64_t, cuco::test::probe_sequence::double_hashing, 1),
  (int32_t, int32_t, cuco::test::probe_sequence::double_hashing, 2),
  (int32_t, int64_t, cuco::test::probe_sequence::double_hashing, 2),
  (int64_t, int32_t, cuco::test::probe_sequence::double_hashing, 1),
  (int64_t, int64_t, cuco::test::probe_sequence::double_hashing, 1),
  (int64_t, int32_t, cuco::test::probe_sequence::double_hashing, 2),
  (int64_t, int64_t, cuco::test::probe_sequence::double_hashing, 2),
  (int32_t, int32_t, cuco::test::probe_sequence::linear_probing, 1),
  (int32_t, int64_t, cuco::test::probe_sequence::linear_probing, 1),
  (int32_t, int32_t, cuco::test::probe_sequence::linear_probing, 2),
  (int32_t, int64_t, cuco::test::probe_sequence::linear_probing, 2),
  (int64_t, int32_t, cuco::test::probe_sequence::linear_probing, 1),
  (int64_t, int64_t, cuco::test::probe_sequence::linear_probing, 1),
  (int64_t, int32_t, cuco::test::probe_sequence::linear_probing, 2),
  (int64_t, int64_t, cuco::test::probe_sequence::linear_probing, 2)
#if defined(CUCO_HAS_128BIT_ATOMICS)
    ,
  (__int128_t, __int128_t, cuco::test::probe_sequence::double_hashing, 2),
  (__int128_t, int64_t, cuco::test::probe_sequence::double_hashing, 1),
  (int32_t, __int128_t, cuco::test::probe_sequence::linear_probing, 2)
#endif
)
{
  constexpr size_type num_keys{1'000};

  // XXX: testing static extent is intended, DO NOT CHANGE
  using extent_type = cuco::extent<size_type, num_keys>;
  using probe       = std::conditional_t<
          Probe == cuco::test::probe_sequence::linear_probing,
          cuco::linear_probing<CGSize, cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>>,
          cuco::double_hashing<CGSize,
                               cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>,
                               cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>>>;

  auto map = cuco::static_map<Key,
                              Value,
                              extent_type,
                              cuda::thread_scope_device,
                              cuda::std::equal_to<Key>,
                              probe,
                              cuco::cuda_allocator<cuda::std::byte>,
                              cuco::storage<1>>{
    extent_type{}, cuco::empty_key<Key>{SENTINEL}, cuco::empty_value<Value>{SENTINEL}};

  test_unique_sequence(map, num_keys);
}
