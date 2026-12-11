/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <test_utils.hpp>

#include <cuco/detail/__config>
#include <cuco/detail/storage/counter_storage.cuh>
#include <cuco/static_map.cuh>

#include <cuda/atomic>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/functional>
#include <thrust/device_vector.h>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

using size_type = std::size_t;

template <typename Map>
void test_for_each(Map& map, size_type num_keys)
{
  using Key   = typename Map::key_type;
  using Value = typename Map::mapped_type;

  REQUIRE(num_keys % 2 == 0);

  // Insert pairs
  auto pairs_begin = cuda::make_transform_iterator(
    cuda::counting_iterator<size_type>(0),
    cuda::proclaim_return_type<cuco::pair<Key, Value>>([] __device__(auto i) {
      // use payload as 1 for even keys and 2 for odd keys
      return cuco::pair<Key, Value>{i, i % 2 + 1};
    }));

  cuda::stream_ref stream{cudaStream_t{nullptr}};

  map.insert(pairs_begin, pairs_begin + num_keys, stream);

  using Allocator = cuco::cuda_allocator<cuda::atomic<size_type, cuda::thread_scope_device>>;
  cuco::detail::counter_storage<size_type, cuda::thread_scope_device, Allocator> counter_storage(
    Allocator{}, stream);
  counter_storage.reset(stream);

  // count all the keys which are even and whose payload has value 1
  map.for_each(
    [counter = counter_storage.data()] __device__(auto const slot) {
      auto const& [key, value] = slot;
      if (((key % 2 == 0)) and (value == 1)) { counter->fetch_add(1, cuda::memory_order_relaxed); }
    },
    stream);

  auto const res = counter_storage.load_to_host(stream);
  REQUIRE(res == num_keys / 2);

  counter_storage.reset(stream);

  map.for_each(
    cuda::counting_iterator<size_type>(0),
    cuda::counting_iterator<size_type>(2 * num_keys),  // test for false-positives
    [counter = counter_storage.data()] __device__(auto const slot) {
      auto const& [key, value] = slot;
      if (((key % 2 == 0)) and (value == 1)) { counter->fetch_add(1, cuda::memory_order_relaxed); }
    },
    stream);
  REQUIRE(counter_storage.load_to_host(stream) == num_keys / 2);
}

TEMPLATE_TEST_CASE_SIG(
  "static_map for_each tests",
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
  constexpr size_type num_keys{100};
  using probe = std::conditional_t<
    Probe == cuco::test::probe_sequence::linear_probing,
    cuco::linear_probing<CGSize, cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>>,
    cuco::double_hashing<CGSize,
                         cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>,
                         cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>>>;

  using map_type = cuco::static_map<Key,
                                    Value,
                                    cuco::extent<size_type>,
                                    cuda::thread_scope_device,
                                    cuda::std::equal_to<Key>,
                                    probe,
                                    cuco::cuda_allocator<cuda::std::byte>,
                                    cuco::storage<2>>;

  auto map = map_type{num_keys, cuco::empty_key<Key>{-1}, cuco::empty_value<Value>{0}};
  test_for_each(map, num_keys);
}

namespace {

struct collision_hash {
  __host__ __device__ constexpr std::size_t operator()(int) const noexcept { return 0; }
};

struct counting_equal {
  int* comparisons;

  __device__ bool operator()(int lhs, int rhs) const noexcept
  {
    atomicAdd(comparisons, 1);
    return lhs == rhs;
  }
};

}  // namespace

TEMPLATE_TEST_CASE_SIG("static_map for_each and count stop after a unique match",
                       "",
                       ((int CGSize, int BucketSize), CGSize, BucketSize),
                       (1, 1),
                       (1, 2),
                       (2, 1),
                       (2, 2))
{
  thrust::device_vector<int> comparisons(1, 0);
  auto map = cuco::static_map{128,
                              cuco::empty_key<int>{-1},
                              cuco::empty_value<int>{-1},
                              counting_equal{comparisons.data().get()},
                              cuco::linear_probing<CGSize, collision_hash>{},
                              {},
                              cuco::storage<BucketSize>{}};

  auto const keys  = cuda::counting_iterator<int>{0};
  auto const pairs = cuda::make_transform_iterator(
    keys, cuda::proclaim_return_type<cuco::pair<int, int>>([] __device__(int key) {
      return cuco::pair<int, int>{key, 1};
    }));

  // Insert the queried key first so it precedes a long chain of colliding keys.
  map.insert(pairs, pairs + 1);
  map.insert(pairs + 1, pairs + 17);
  comparisons[0] = 0;

  // The bulk APIs dispatch to scalar queries for CGSize == 1 and CG queries otherwise.
  SECTION("for_each")
  {
    thrust::device_vector<int> matches(1, 0);
    map.for_each(keys, keys + 1, [result = matches.data().get()] __device__(auto const&) {
      atomicAdd(result, 1);
    });
    REQUIRE(matches[0] == 1);
  }
  SECTION("count") { REQUIRE(map.count(keys, keys + 1) == 1); }

  // A hit in the first probing window must not scan the trailing collision chain.
  REQUIRE(comparisons[0] > 0);
  REQUIRE(comparisons[0] <= CGSize * BucketSize);
}
