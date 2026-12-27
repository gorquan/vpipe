#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/session.h"
#include "generative-models/context-manager.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace vpipe::genai;
using Bytes = std::vector<std::uint8_t>;
using vpipe::metal_compute::MetalCompute;

// One paged layer and one recurrent layer. Small, even with many pages.
constexpr int kRows = 8, kHeads = 3, kDim = 2;
constexpr size_t kPage = kRows * kHeads * kDim * 2;

ContextManager::Spec
hybrid(MetalCompute* mc)
{
  ContextManager::Spec s;
  s.metal = mc;
  s.max_pages = 100;
  s.page_tokens = kRows;
  s.n_layers = 2;
  s.n_kv_heads = kHeads;
  s.head_dim = kDim;
  s.is_linear_layer = {false, true};
  s.ssm_conv_kernel = 3;
  s.ssm_conv_dim = 4;
  s.ssm_num_v_heads = s.ssm_v_head_dim = s.ssm_k_head_dim = 2;
  return s;
}

size_t
allocations(MetalCompute* mc)
{
  const auto a = mc->alloc_stats();
  return a.buffers_from_heap + a.buffers_from_device;
}

Bytes
save(const ContextManager& m, ContextId id)
{
  Bytes data;
  if (!m.export_context(id, [&](const void* p, size_t n) {
        const auto* src = static_cast<const uint8_t*>(p);
        data.insert(data.end(), src, src + n);
        return true;
      })) {
    throw std::runtime_error("context export failed");
  }
  return data;
}

ContextId
load(ContextManager& m, const Bytes& data, bool throw_on_eof = false)
{
  size_t pos = 0;
  return m.import_context([&](void* dst, size_t n) {
    if (n > data.size() - pos) {
      if (throw_on_eof) { throw std::runtime_error("short read"); }
      return false;
    }
    std::memcpy(dst, data.data() + pos, n);
    pos += n;
    return true;
  });
}

}  // namespace

TEST(context_manager, reserve_counts_only_writable_rows) {
  auto spec = hybrid(nullptr);
  spec.max_pages = 2;
  ContextManager m(spec, nullptr);
  const auto a = m.acquire_root();
  EXPECT_TRUE(m.append(a, 3).valid());
  EXPECT_TRUE(m.reserve_append(a, 5 + kRows));
  EXPECT_FALSE(m.reserve_append(a, 6 + kRows));
  EXPECT_FALSE(m.reserve_append(a, 0));
  EXPECT_FALSE(m.reserve_append({}, 1));
  const auto child = m.reserve_branches(1, 1).at(0);
  EXPECT_TRUE(m.rebranch(child, a));
  EXPECT_TRUE(m.free_page_count() == 0);
  EXPECT_FALSE(m.reserve_append(a, 1));  // shared tail is frozen
  EXPECT_TRUE(m.reserve_append(child, kRows));  // retained page
  EXPECT_FALSE(m.reserve_append(child, kRows + 1));
  EXPECT_TRUE(m.append(child, 3).valid());
  EXPECT_TRUE(m.reserve_append(child, 5));
  EXPECT_FALSE(m.reserve_append(child, 6));
  EXPECT_TRUE(m.seq_len_of(child) == 6 && m.seq_len_of(a) == 3);
  EXPECT_TRUE(m.kv_rollback(child, 4) == -1);
  EXPECT_TRUE(m.seq_len_of(child) == 6 && m.page_count_of(child) == 2);
  EXPECT_TRUE(m.kv_rollback(child, 3) == 3);
  EXPECT_TRUE(m.next_append_capacity(child) == kRows);
  EXPECT_TRUE(m.reserve_append(child, kRows));
  EXPECT_FALSE(m.reserve_append(child, kRows + 1));
  EXPECT_TRUE(m.append(child, kRows).page_id.v == 1);
  m.release(child);
  EXPECT_TRUE(m.free_page_count() == 1);
}

TEST(context_manager, length_overflow_leaves_the_tail_in_place) {
  ContextManager::Spec spec;
  spec.max_pages = 2;
  spec.page_tokens = std::numeric_limits<int>::max();
  ContextManager m(spec, nullptr);
  const auto id = m.acquire_root();
  EXPECT_TRUE(m.append(id, spec.page_tokens).valid());
  EXPECT_FALSE(m.reserve_append(id, 1));
  EXPECT_FALSE(m.append(id, 1).valid());
  EXPECT_TRUE(m.seq_len_of(id) == spec.page_tokens && m.free_page_count() == 1);
}

TEST(context_manager, prefill_and_restore_grow_once) {
  vpipe::Session session;
  auto* mc = session.metal_compute();
  if (!mc || !mc->valid()) { return; }
  ContextManager src(hybrid(mc), nullptr);
  const auto id = src.acquire_root();
  const auto before = allocations(mc);
  EXPECT_TRUE(src.reserve_append(id, 65 * kRows));
  EXPECT_TRUE(src.pages_in_use() == 0 && src.seq_len_of(id) == 0);
  for (int i = 0; i < 65; ++i) {
    const auto slot = src.append(id, kRows);
    if (!slot.valid()) { throw std::runtime_error("append failed"); }
    for (auto* pool : {src.kpool(0), src.vpool(0)}) {
      auto* base = static_cast<uint8_t*>(pool->contents());
      std::memset(base + slot.page_id.v * kPage, i + 1, kPage);
    }
  }
  EXPECT_TRUE(allocations(mc) - before == 2);  // one K/V pair
  EXPECT_TRUE(src.kpool(0)->byte_size() <= 73 * kPage);
  const auto bytes = save(src, id);

  ContextManager dst(hybrid(mc), nullptr);
  const auto start = allocations(mc);
  const auto restored = load(dst, bytes);
  EXPECT_TRUE(restored.valid() && save(dst, restored) == bytes);
  EXPECT_TRUE(allocations(mc) - start == 4);  // K/V, conv and SSM
  EXPECT_TRUE(dst.resident_bytes() == src.resident_bytes());
  const auto held = dst.resident_bytes();
  EXPECT_FALSE(load(dst, bytes).valid());  // insufficient free pages
  EXPECT_TRUE(dst.resident_bytes() == held && dst.pages_in_use() == 65);
  dst.release(restored);
  // release put these ids back in reverse order.
  const auto again = allocations(mc);
  const auto back = load(dst, bytes);
  EXPECT_TRUE(back.valid() && save(dst, back) == bytes);
  EXPECT_TRUE(allocations(mc) - again == 2);

  // A live page between two holes must survive the bulk growth. The
  // last destination page is beyond the count of pages being imported.
  ContextManager mixed(hybrid(mc), nullptr);
  const auto holes = mixed.acquire_root();
  const auto keep = mixed.acquire_root();
  EXPECT_TRUE(mixed.append(holes, kRows).page_id.v == 0);
  EXPECT_TRUE(mixed.append(keep, kRows).page_id.v == 1);
  EXPECT_TRUE(mixed.append(holes, kRows).page_id.v == 2);
  std::memset(static_cast<uint8_t*>(mixed.kpool(0)->contents()) + kPage,
              0xa5, kPage);
  const auto live = save(mixed, keep);
  mixed.release(holes);
  const auto copy = load(mixed, bytes);
  EXPECT_TRUE(copy.valid() && save(mixed, copy) == bytes);
  EXPECT_TRUE(save(mixed, keep) == live);
  EXPECT_TRUE(mixed.pages_in_use() == 66);
  EXPECT_TRUE(mixed.kpool(0)->byte_size() >= 66 * kPage);
}

TEST(context_manager, device_limit_does_not_consume_an_unbacked_page) {
  vpipe::Session session;
  auto* mc = session.metal_compute();
  if (!mc || !mc->valid()) { return; }
  // The limit is cached per device on first use. Restore the process
  // setting before the test proceeds.
  const char* env = std::getenv("VPIPE_MAX_BUFFER_MB");
  const std::string saved = env ? env : "";
  ::setenv("VPIPE_MAX_BUFFER_MB", "1", 1);
  const size_t limit = mc->max_buffer_length();
  if (env) { ::setenv("VPIPE_MAX_BUFFER_MB", saved.c_str(), 1); }
  else { ::unsetenv("VPIPE_MAX_BUFFER_MB"); }
  EXPECT_TRUE(limit == 1u << 20);
  auto spec = hybrid(mc);
  spec.head_dim = 7168;  // three 336 KiB pages fit per buffer; four do not
  ContextManager m(spec, nullptr);
  const auto id = m.acquire_root();
  for (int i = 0; i < 3; ++i) {
    EXPECT_TRUE(m.append(id, kRows).valid());
  }
  EXPECT_TRUE(m.kpool(0)->byte_size() == 3 * m.page_stride_bytes());
  EXPECT_FALSE(m.reserve_append(id, 1));
  EXPECT_FALSE(m.append(id, 1).valid());
  EXPECT_TRUE(m.pages_in_use() == 3 && m.seq_len_of(id) == 3 * kRows);
  EXPECT_TRUE(m.kv_rollback(id, kRows) == 2 * kRows);
  EXPECT_TRUE(m.append(id, 1).page_id.v == 2);
}

TEST(context_manager, only_valid_rows_are_saved_for_each_head) {
  vpipe::Session session;
  auto* mc = session.metal_compute();
  if (!mc || !mc->valid()) { return; }
  ContextManager m(hybrid(mc), nullptr);
  const auto id = m.acquire_root();
  EXPECT_TRUE(m.append(id, kRows).valid());
  for (auto* pool : {m.kpool(0), m.vpool(0)}) {
    auto* p = static_cast<uint8_t*>(pool->contents());
    for (size_t i = 0; i < kPage; ++i) {
      p[i] = i + (pool == m.kpool(0) ? 1 : 100);
    }
  }
  std::memset(m.conv_state(id, 1)->contents(), 11, 16);
  std::memset(m.ssm_state(id, 1)->contents(), 23, 32);
  EXPECT_TRUE(m.kv_rollback(id, kRows - 3) == 3);
  const auto bytes = save(m, id);
  ContextManager dst(hybrid(mc), nullptr);
  const auto back = load(dst, bytes);
  EXPECT_TRUE(back.valid() && dst.seq_len_of(back) == 3);
  if (!back.valid()) { return; }
  for (auto* pool : {m.kpool(0), m.vpool(0)}) {
    const bool k = pool == m.kpool(0);
    const auto* copy = k ? dst.kpool(0) : dst.vpool(0);
    for (size_t i = 0; i < kPage; ++i) {
      const auto value = i + (k ? 1 : 100);
      const bool valid = (i / (kDim * 2)) % kRows < 3;
      EXPECT_TRUE(static_cast<const uint8_t*>(pool->contents())[i] == value);
      EXPECT_TRUE(static_cast<const uint8_t*>(copy->contents())[i] ==
                  (valid ? value : 0));
    }
  }
  EXPECT_TRUE(save(dst, back) == bytes);
  EXPECT_TRUE(dst.append(back, 5).slot_offset == 3);
}

TEST(context_manager, failed_restore_leaves_pages_free) {
  vpipe::Session session;
  auto* mc = session.metal_compute();
  if (!mc || !mc->valid()) { return; }
  ContextManager m(hybrid(mc), nullptr);
  const auto id = m.acquire_root();
  EXPECT_TRUE(m.reserve_append(id, 2 * kRows));
  EXPECT_TRUE(m.append(id, kRows).valid());
  const auto bytes = save(m, id);
  const auto held = m.resident_bytes();
  auto broken = bytes;
  broken.back() ^= 1;
  EXPECT_FALSE(load(m, broken).valid());
  broken.resize(bytes.size() / 2);
  EXPECT_FALSE(load(m, broken).valid());
  bool threw = false;
  try {
    (void)load(m, broken, true);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  EXPECT_TRUE(threw && m.pages_in_use() == 1 && m.resident_bytes() == held);
  EXPECT_TRUE(save(m, id) == bytes);
  const auto next = load(m, bytes);
  EXPECT_TRUE(next.valid() && m.pages_of(next).at(0).v == 1);
}
