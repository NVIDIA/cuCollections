/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <test_utils.hpp>

#include <cuco/detail/__config>
#include <cuco/detail/error.hpp>
#include <cuco/static_multimap.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/tuple>
#include <cuda/stream>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/logical.h>
#include <thrust/sequence.h>

#include <catch2/catch_template_test_macros.hpp>

template <typename Map>
void test_insert(Map& map, std::size_t num_keys)
{
  using Key   = typename Map::key_type;
  using Value = typename Map::mapped_type;

  auto const keys_begin = cuda::counting_iterator<Key>{0};
  auto pairs_begin      = cuda::make_transform_iterator(
    cuda::make_counting_iterator(0),
    cuda::proclaim_return_type<cuco::pair<Key, Value>>(
      [] __device__(auto i) { return cuco::pair<Key, Value>{i, i}; }));
  thrust::device_vector<bool> d_contained(num_keys);

  SECTION("Non-inserted keys should not be contained.")
  {
    map.contains(keys_begin, keys_begin + num_keys, d_contained.begin());
    REQUIRE(thrust::none_of(
      thrust::device, d_contained.begin(), d_contained.end(), cuda::std::identity{}));
  }

  map.insert(pairs_begin, pairs_begin + num_keys);

  SECTION("All inserted keys should be contained.")
  {
    map.contains(keys_begin, keys_begin + num_keys, d_contained.begin());
    REQUIRE(thrust::all_of(
      thrust::device, d_contained.begin(), d_contained.end(), cuda::std::identity{}));
  }

  SECTION("contains synchronizes the supplied non-default stream.")
  {
    cudaStream_t handle;
    CUCO_CUDA_TRY(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking));
    auto const stream = cuda::stream::from_native_handle(handle);

    map.contains(keys_begin, keys_begin + num_keys, d_contained.begin(), stream);
    REQUIRE(stream.is_done());
    REQUIRE(thrust::all_of(
      thrust::device, d_contained.begin(), d_contained.end(), cuda::std::identity{}));
  }

  SECTION("Conditional contains should return true on even inputs.")
  {
    auto is_even =
      cuda::proclaim_return_type<bool>([] __device__(auto const& i) { return i % 2 == 0; });
    auto zip_equal = cuda::proclaim_return_type<bool>(
      [] __device__(auto const& p) { return cuda::std::get<0>(p) == cuda::std::get<1>(p); });

    map.contains_if(keys_begin,
                    keys_begin + num_keys,
                    cuda::counting_iterator<std::size_t>(0),
                    is_even,
                    d_contained.begin());
    auto gold_iter =
      cuda::make_transform_iterator(cuda::counting_iterator<std::size_t>(0), is_even);
    auto zip = thrust::make_zip_iterator(cuda::std::tuple{d_contained.begin(), gold_iter});
    REQUIRE(thrust::all_of(thrust::device, zip, zip + num_keys, zip_equal));
  }
}

TEMPLATE_TEST_CASE_SIG(
  "static_multimap insert/contains test",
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
  constexpr std::size_t num_keys{4'000};

  using extent_type = cuco::extent<std::size_t>;
  using probe       = std::conditional_t<
          Probe == cuco::test::probe_sequence::linear_probing,
          cuco::linear_probing<CGSize, cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>>,
          cuco::double_hashing<CGSize,
                               cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>,
                               cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>>>;

  auto map = cuco::static_multimap<Key,
                                   Value,
                                   extent_type,
                                   cuda::thread_scope_device,
                                   cuda::std::equal_to<Key>,
                                   probe,
                                   cuco::cuda_allocator<cuda::std::byte>,
                                   cuco::storage<2>>{
    extent_type{num_keys}, cuco::empty_key<Key>{-1}, cuco::empty_value<Value>{-1}};

  test_insert(map, num_keys);
}
