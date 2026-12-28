/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <test_utils.hpp>

#include <cuco/detail/__config>
#include <cuco/static_map.cuh>
#include <cuco/utility/reduction_functors.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/execution_policy.h>
#include <thrust/logical.h>

#include <catch2/catch_template_test_macros.hpp>

using size_type = int32_t;

template <typename Map>
void test_erase(Map& map, size_type num_keys)
{
  using key_type    = typename Map::key_type;
  using mapped_type = typename Map::mapped_type;

  thrust::device_vector<bool> d_keys_exist(num_keys);

  auto keys_begin = cuda::counting_iterator<key_type>(1);

  auto pairs_begin = cuda::make_transform_iterator(
    keys_begin,
    cuda::proclaim_return_type<cuco::pair<key_type, mapped_type>>([] __device__(key_type const& x) {
      return cuco::pair<key_type, mapped_type>(x, static_cast<mapped_type>(x));
    }));

  SECTION("Check basic insert/erase")
  {
    map.insert(pairs_begin, pairs_begin + num_keys);

    REQUIRE(map.size() == num_keys);

    map.erase(keys_begin, keys_begin + num_keys);

    REQUIRE(map.size() == 0);

    map.contains(keys_begin, keys_begin + num_keys, d_keys_exist.begin());

    REQUIRE(thrust::none_of(
      thrust::device, d_keys_exist.begin(), d_keys_exist.end(), cuda::std::identity{}));

    map.insert(pairs_begin, pairs_begin + num_keys);

    REQUIRE(map.size() == num_keys);

    map.contains(keys_begin, keys_begin + num_keys, d_keys_exist.begin());

    REQUIRE(thrust::all_of(
      thrust::device, d_keys_exist.begin(), d_keys_exist.end(), cuda::std::identity{}));

    map.erase(keys_begin, keys_begin + num_keys / 2);
    map.contains(keys_begin, keys_begin + num_keys, d_keys_exist.begin());

    REQUIRE(thrust::none_of(thrust::device,
                            d_keys_exist.begin(),
                            d_keys_exist.begin() + num_keys / 2,
                            cuda::std::identity{}));

    REQUIRE(thrust::all_of(thrust::device,
                           d_keys_exist.begin() + num_keys / 2,
                           d_keys_exist.end(),
                           cuda::std::identity{}));

    map.erase(keys_begin + num_keys / 2, keys_begin + num_keys);
    REQUIRE(map.size() == 0);
  }

  SECTION("Check insert after erase")
  {
    auto const num_kept = num_keys / 2;
    auto const kept     = pairs_begin + num_kept;

    // The kept keys are inserted last, so the keys erased below occupy slots earlier in their
    // probe sequences.
    map.insert(pairs_begin, kept);
    map.insert(kept, pairs_begin + num_keys);
    map.erase(keys_begin, keys_begin + num_kept);

    // A key stored behind an erased slot is found there instead of being inserted again.
    REQUIRE(map.insert(kept, pairs_begin + num_keys) == 0);
    REQUIRE(map.size() == num_kept);

    thrust::device_vector<bool> d_inserted(num_kept);
    map.insert_and_find(
      kept, pairs_begin + num_keys, cuda::make_discard_iterator(), d_inserted.begin());
    REQUIRE(
      thrust::none_of(thrust::device, d_inserted.begin(), d_inserted.end(), cuda::std::identity{}));
    REQUIRE(map.size() == num_kept);

    // The block-local map of bulk insert_or_apply does not fit 32-byte slots in shared memory
    if constexpr (sizeof(typename Map::value_type) <= 16) {
      map.insert_or_apply(kept, pairs_begin + num_keys, cuco::reduce::plus{});
      REQUIRE(map.size() == num_kept);

      // Each kept value `x` becomes `2 * x`
      thrust::device_vector<mapped_type> d_values(num_kept);
      map.find(keys_begin + num_kept, keys_begin + num_keys, d_values.begin());
      REQUIRE(thrust::equal(
        thrust::device,
        d_values.begin(),
        d_values.end(),
        cuda::make_strided_iterator(cuda::counting_iterator<mapped_type>(2 * (num_kept + 1)), 2)));
    }

    // insert_or_assign assigns to the kept keys and reuses the erased slots for new keys.
    map.insert_or_assign(kept, pairs_begin + num_keys);
    REQUIRE(map.size() == num_kept);
    map.insert_or_assign(pairs_begin, kept);
    REQUIRE(map.size() == num_keys);
  }
}

TEMPLATE_TEST_CASE_SIG(
  "static_map erase tests",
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
  constexpr size_type num_keys{1'000'000};

  using probe = std::conditional_t<
    Probe == cuco::test::probe_sequence::linear_probing,
    cuco::linear_probing<CGSize, cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>>,
    cuco::double_hashing<CGSize,
                         cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>,
                         cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>>>;

  auto map = cuco::static_map<Key,
                              Value,
                              cuco::extent<size_type>,
                              cuda::thread_scope_device,
                              cuda::std::equal_to<Key>,
                              probe,
                              cuco::cuda_allocator<cuda::std::byte>,
                              cuco::storage<2>>{num_keys * 2,
                                                cuco::empty_key<Key>{-1},
                                                cuco::empty_value<Value>{-1},
                                                cuco::erased_key<Key>{-2}};

  test_erase(map, num_keys);
}
