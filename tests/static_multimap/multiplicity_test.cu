/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <test_utils.hpp>

#include <cuco/detail/__config>
#include <cuco/static_multimap.cuh>

#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

#include <catch2/catch_template_test_macros.hpp>

template <typename Key, typename Value>
struct make_pair {
  __host__ __device__ cuco::pair<Key, Value> operator()(Key i) const
  {
    return cuco::pair<Key, Value>{i / 2, i};
  }
};

template <typename Map>
void test_multiplicity_two(Map& map, std::size_t num_items)
{
  using Key   = typename Map::key_type;
  using Value = typename Map::mapped_type;

  auto const num_keys = num_items / 2;

  auto const keys_begin = cuda::counting_iterator<Key>{0};
  // multiplicity = 2
  auto const pairs_begin = cuda::make_transform_iterator(keys_begin, make_pair<Key, Value>{});

  thrust::device_vector<cuco::pair<Key, Value>> d_results(num_items);
  auto output_begin = d_results.begin();

  map.insert(pairs_begin, pairs_begin + num_items);

  SECTION("Total count should be equal to the number of inserted pairs.")
  {
    // Count matching keys
    auto const num = map.count(keys_begin, keys_begin + num_keys);

    REQUIRE(num == num_items);

    auto [_, output_end] =
      map.retrieve(keys_begin, keys_begin + num_keys, cuda::discard_iterator{}, output_begin);
    std::size_t const size = cuda::std::distance(output_begin, output_end);

    REQUIRE(size == num_items);

    // sort before compare
    thrust::sort(
      thrust::device,
      d_results.begin(),
      d_results.end(),
      [] __device__(cuco::pair<Key, Value> const& lhs, cuco::pair<Key, Value> const& rhs) {
        if (lhs.first != rhs.first) { return lhs.first < rhs.first; }
        return lhs.second < rhs.second;
      });

    REQUIRE(thrust::equal(thrust::device,
                          pairs_begin,
                          pairs_begin + num_items,
                          output_begin,
                          [] __device__(cuco::pair<Key, Value> lhs, cuco::pair<Key, Value> rhs) {
                            return lhs.first == rhs.first and lhs.second == rhs.second;
                          }));
  }
}

TEMPLATE_TEST_CASE_SIG(
  "static_multimap multiplicity tests",
  "",
  ((typename T, cuco::test::probe_sequence Probe, int CGSize), T, Probe, CGSize),
  (int32_t, cuco::test::probe_sequence::double_hashing, 1),
  (int32_t, cuco::test::probe_sequence::double_hashing, 8),
  (int64_t, cuco::test::probe_sequence::double_hashing, 1),
  (int64_t, cuco::test::probe_sequence::double_hashing, 8),
  (int32_t, cuco::test::probe_sequence::linear_probing, 1),
  (int32_t, cuco::test::probe_sequence::linear_probing, 8),
  (int64_t, cuco::test::probe_sequence::linear_probing, 1),
  (int64_t, cuco::test::probe_sequence::linear_probing, 8)
#if defined(CUCO_HAS_128BIT_ATOMICS)
    ,
  (__int128_t, cuco::test::probe_sequence::double_hashing, 1),
  (__int128_t, cuco::test::probe_sequence::double_hashing, 8),
  (__int128_t, cuco::test::probe_sequence::linear_probing, 1),
  (__int128_t, cuco::test::probe_sequence::linear_probing, 8)
#endif
)
{
  constexpr std::size_t num_items{400};

  using probe = std::conditional_t<
    Probe == cuco::test::probe_sequence::linear_probing,
    cuco::linear_probing<CGSize, cuco::default_hash_function<T>>,
    cuco::double_hashing<CGSize, cuco::default_hash_function<T>, cuco::default_hash_function<T>>>;

  auto map = cuco::static_multimap<T,
                                   T,
                                   cuco::extent<std::size_t>,
                                   cuda::thread_scope_device,
                                   cuda::std::equal_to<T>,
                                   probe,
                                   cuco::cuda_allocator<cuda::std::byte>,
                                   cuco::storage<2>>{
    num_items * 2, cuco::empty_key<T>{-1}, cuco::empty_value<T>{-1}};

  test_multiplicity_two(map, num_items);
}
