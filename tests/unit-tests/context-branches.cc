#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/session.h"
#include "generative-models/context-manager.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace vpipe::genai;

TEST(context_branches, a_reservation_can_be_shared_but_not_rewritten)
{
  // No GPU required. One prefix page, one reservation and one spare.
  ContextManager cm({.page_tokens = 8, .max_pages = 3}, nullptr);
  const auto base = cm.acquire_root();
  const auto prefix = cm.append(base, 3).page_id;
  const auto slot = cm.reserve_branches(1, 1).at(0);
  EXPECT_TRUE(cm.rebranch(slot, base));
  const auto old = cm.append(slot, 5).page_id;
  const auto fork = cm.branch(slot);
  EXPECT_TRUE(fork.valid() && cm.page_refcount(old) == 2);
  EXPECT_TRUE(cm.rebranch(slot, base));
  const auto next = cm.append(slot, 1);
  EXPECT_TRUE(next.valid() && next.page_id.v != old.v);
  EXPECT_TRUE(cm.pages_of(fork).at(1).v == old.v);
  EXPECT_TRUE(cm.page_refcount(old) == 1 && cm.seq_len_of(fork) == 8);
  EXPECT_TRUE(cm.page_refcount(prefix) == 3);
  // The replacement can be used again with no other pages available.
  EXPECT_TRUE(cm.free_page_count() == 0 && cm.rebranch(slot, base));
  EXPECT_TRUE(cm.append(slot, 2).page_id.v == next.page_id.v);
  cm.release(slot);
  cm.release(base);
  EXPECT_TRUE(cm.pages_in_use() == 2);
  cm.release(fork);
  EXPECT_TRUE(cm.pages_in_use() == 0);
}

TEST(context_branches, a_failed_reset_leaves_both_contexts_usable)
{
  ContextManager cm({.page_tokens = 8, .max_pages = 3}, nullptr);
  const auto a = cm.acquire_root();
  const auto b = cm.acquire_root();
  const auto first = cm.append(a, 2).page_id;
  const auto second = cm.append(b, 1).page_id;
  const auto slot = cm.reserve_branches(1, 1).at(0);
  EXPECT_TRUE(cm.rebranch(slot, a));
  const auto old = cm.append(slot, 4).page_id;
  const auto fork = cm.branch(slot);
  EXPECT_FALSE(cm.rebranch(slot, b));  // no private page for the next scene
  EXPECT_TRUE(cm.seq_len_of(slot) == 6 && cm.seq_len_of(fork) == 6);
  EXPECT_TRUE(cm.page_refcount(first) == 3 && cm.page_refcount(old) == 2);
  EXPECT_TRUE(cm.page_refcount(second) == 1);
  const auto more = cm.append(b, 1);
  EXPECT_TRUE(more.valid() && more.page_id.v == second.v && more.slot_offset == 1);
  cm.detach_branch(slot);
  EXPECT_TRUE(cm.seq_len_of(slot) == 0 && cm.page_refcount(old) == 1);
  EXPECT_FALSE(cm.append(slot, 1).valid());
  cm.release(fork);
  EXPECT_TRUE(cm.rebranch(slot, b));
  EXPECT_TRUE(cm.append(slot, 1).valid());
  cm.release(slot);
  cm.release(a);
  cm.release(b);
  EXPECT_TRUE(cm.free_page_count() == 3);
}

TEST(context_branches, rollback_cannot_reopen_an_inherited_tail)
{
  ContextManager cm({.page_tokens = 8, .max_pages = 4}, nullptr);
  const auto a = cm.acquire_root();
  const auto p = cm.append(a, 3).page_id;
  const auto b = cm.branch(a);
  EXPECT_TRUE(cm.append(b, 2).valid());
  EXPECT_TRUE(cm.kv_rollback(b, 3) == -1);
  EXPECT_TRUE(cm.seq_len_of(b) == 5 && cm.page_count_of(b) == 2);
  EXPECT_TRUE(cm.kv_rollback(b, 2) == 3);
  const auto next = cm.append(b, 1);
  EXPECT_TRUE(next.valid() && next.position == 3 && next.page_id.v != p.v);
  EXPECT_TRUE(cm.kv_rollback(a, 1) == -1 && cm.seq_len_of(a) == 3);
  EXPECT_FALSE(cm.rebranch(b, b));
  EXPECT_TRUE(cm.seq_len_of(b) == 4 && cm.page_refcount(p) == 2);
  cm.release(b);
  cm.release(a);
  EXPECT_TRUE(cm.pages_in_use() == 0);
}

TEST(context_branches, resetting_can_recycle_a_private_overflow_page)
{
  ContextManager cm({.page_tokens = 4, .max_pages = 3}, nullptr);
  const auto base = cm.acquire_root();
  EXPECT_TRUE(cm.append(base, 2).valid());
  const auto slot = cm.reserve_branches(1, 1).at(0);
  EXPECT_TRUE(cm.rebranch(slot, base));
  const auto shared = cm.append(slot, 4).page_id;
  const auto fork = cm.branch(slot);
  const auto spare = cm.append(slot, 1).page_id;
  EXPECT_TRUE(spare.valid() && cm.free_page_count() == 0);
  EXPECT_TRUE(cm.rebranch(slot, fork));
  EXPECT_TRUE(cm.seq_len_of(slot) == 6 && cm.page_refcount(shared) == 2);
  const auto next = cm.append(slot, 3);
  EXPECT_TRUE(next.valid() && next.page_id.v == spare.v);
  EXPECT_TRUE(cm.kv_rollback(slot, 3) == 6);
  EXPECT_TRUE(cm.append(slot, 1).page_id.v == spare.v);
  cm.release(fork);
  cm.release(base);
  cm.release(slot);
  EXPECT_TRUE(cm.pages_in_use() == 0);
}

TEST(context_branches, a_partial_reservation_releases_only_the_unfinished_slot)
{
  ContextManager cm({.page_tokens = 4, .max_pages = 5}, nullptr);
  const auto slots = cm.reserve_branches(3, 2);
  EXPECT_TRUE(slots.size() == 2 && cm.free_page_count() == 1);
  const auto a = cm.acquire_root();
  EXPECT_TRUE(cm.append(a, 1).valid());
  for (auto id : slots) {
    EXPECT_TRUE(cm.rebranch(id, a));
    const auto page = cm.append(id, 4).page_id;
    EXPECT_TRUE(page.valid() && cm.append(id, 1).valid());
    cm.detach_branch(id);
    EXPECT_TRUE(cm.append(id, 1).page_id.v == page.v);
    cm.release(id);
  }
  cm.release(a);
  EXPECT_TRUE(cm.pages_in_use() == 0);
}

TEST(context_branches, a_free_page_must_also_fit_the_device)
{
  vpipe::Session session;
  auto* mc = session.metal_compute();
  if (!mc || !mc->valid()) { return; }
  // Use the existing device limit override, cached per MetalCompute.
  constexpr auto key = "VPIPE_MAX_BUFFER_MB";
  const auto* prior = std::getenv(key);
  const std::string saved = prior ? prior : "";
  ::setenv(key, "1", 1);
  const auto limit = mc->max_buffer_length();
  if (prior) { ::setenv(key, saved.c_str(), 1); }
  else { ::unsetenv(key); }
  EXPECT_TRUE(limit == 1024 * 1024);
  ContextManager::Spec s;
  s.metal = mc;
  s.n_layers = 1;
  s.n_kv_heads = 8;
  s.head_dim = 256;
  s.page_tokens = 128;  // 512 KiB per page per buffer
  s.max_pages = 4;
  ContextManager cm(s, &session);
  const auto base = cm.acquire_root();
  EXPECT_TRUE(cm.append(base, 1).valid());
  const auto slots = cm.reserve_branches(3, 1);
  std::printf("[branch] 1 MiB buffer: reservations after prefix = %zu\n",
              slots.size());
  EXPECT_TRUE(slots.size() == 1 && cm.free_page_count() == 2);
  if (slots.size() != 1) { return; }
  const auto slot = slots.front();
  EXPECT_TRUE(cm.rebranch(slot, base));
  const auto page = cm.append(slot, 2).page_id;
  const auto fork = cm.branch(slot);
  // A replacement would be the third page. Keep the old binding until
  // the descendant releases its share.
  EXPECT_FALSE(cm.rebranch(slot, base));
  EXPECT_TRUE(cm.seq_len_of(slot) == 3 && cm.page_refcount(page) == 2);
  cm.release(fork);
  EXPECT_TRUE(cm.rebranch(slot, base));
  EXPECT_TRUE(cm.append(slot, 1).page_id.v == page.v);
  cm.release(slot);
  cm.release(base);
  EXPECT_TRUE(cm.pages_in_use() == 0);
}

TEST(context_branches, a_pending_recurrent_step_cannot_freeze_the_prefix)
{
  vpipe::Session session;
  auto* mc = session.metal_compute();
  if (!mc || !mc->valid()) { return; }
  ContextManager::Spec s;
  s.metal = mc;
  s.n_layers = 2;
  s.n_kv_heads = 1;
  s.head_dim = 8;
  s.is_linear_layer = {true, false};
  s.ssm_conv_kernel = 4;
  s.ssm_conv_dim = 24;
  s.ssm_num_k_heads = s.ssm_num_v_heads = 1;
  s.ssm_k_head_dim = s.ssm_v_head_dim = 8;
  ContextManager cm(s, &session);
  const auto a = cm.acquire_root();
  const auto b = cm.reserve_branches(1, 0).at(0);
  const auto p = cm.append(a, 3).page_id;
  EXPECT_TRUE(cm.append(b, 1).valid());
  ASSERT_TRUE(cm.gdn_ring_begin(a, 2));
  const auto* write = cm.ssm_write(a, 0);
  ASSERT_TRUE(write && !write->empty());
  if (!write || write->empty()) { return; }
  std::memset(write->contents(), 87, write->byte_size());
  cm.gdn_ring_advance(a);
  const auto bytes = cm.resident_bytes();
  EXPECT_TRUE(cm.branch(a, 2).empty());
  EXPECT_FALSE(cm.rebranch(b, a));
  EXPECT_TRUE(cm.page_refcount(p) == 1 && cm.seq_len_of(b) == 1);
  EXPECT_TRUE(cm.resident_bytes() == bytes);
  cm.gdn_ring_end(a);
  EXPECT_TRUE(cm.append(a, 1).slot_offset == 3);
  const auto children = cm.branch(a, 2);
  EXPECT_TRUE(children.size() == 2 && cm.rebranch(b, a));
  if (children.size() != 2) { return; }
  for (auto c : {children.at(0), children.at(1), b}) {
    const auto* state = cm.ssm_state(c, 0);
    ASSERT_TRUE(state && !state->empty());
    if (!state || state->empty()) { return; }
    EXPECT_TRUE(state->contents() != cm.ssm_state(a, 0)->contents());
    EXPECT_TRUE(*static_cast<std::uint8_t*>(state->contents()) == 87);
    cm.release(c);
  }
  std::printf("[branch] recurrent retry: %zu siblings\n", children.size());
  cm.release(a);
  EXPECT_TRUE(cm.pages_in_use() == 0);
}

TEST(context_branches, grown_sliding_rings_are_private_after_reset)
{
  vpipe::Session session;
  auto* mc = session.metal_compute();
  if (!mc || !mc->valid()) { return; }
  ContextManager::Spec s;
  s.metal = mc;
  s.kv_layout = ContextManager::KvLayout::Contiguous;
  s.n_layers = 2;
  s.n_kv_heads = 1;
  s.head_dim = 8;
  s.max_seq = 64;
  s.sliding_window = s.sliding_chunk = 4;
  s.layer_kind.assign(2, ContextManager::LayerKind::Sliding);
  ContextManager cm(s, &session);
  const auto a = cm.acquire_root();
  const auto b = cm.reserve_branches(1, 0).at(0);
  EXPECT_TRUE(cm.ensure_sliding_capacity(a, 16));
  EXPECT_TRUE(cm.kv_append(a, 3) == 0);
  for (int l = 0; l < 2; ++l) {
    for (auto* buf : {cm.kv_k(a, l), cm.kv_v(a, l)}) {
      ASSERT_TRUE(buf != nullptr);
      if (!buf) { return; }
      std::memset(buf->contents(), 1 + l, buf->byte_size());
    }
  }
  const auto c = cm.branch(a);
  EXPECT_TRUE(cm.rebranch(b, a) && c.valid());
  for (auto id : {b, c}) {
    EXPECT_TRUE(cm.seq_len_of(id) == 3 && cm.kv_ring_cap(id, 1) == 16);
    for (int l = 0; l < 2; ++l) {
      for (auto* buf : {cm.kv_k(id, l), cm.kv_v(id, l)}) {
        ASSERT_TRUE(buf != nullptr);
        if (!buf) { return; }
        EXPECT_TRUE(buf->contents() != cm.kv_k(a, l)->contents());
        EXPECT_TRUE(buf->contents() != cm.kv_v(a, l)->contents());
        EXPECT_TRUE(buf->byte_size() == cm.kv_k(a, l)->byte_size());
        EXPECT_TRUE(static_cast<std::uint8_t*>(buf->contents())
                        [buf->byte_size() - 1] == 1 + l);
      }
    }
  }
  auto* reused = cm.kv_v(b, 1)->contents();
  EXPECT_TRUE(cm.rebranch(b, a) && cm.kv_v(b, 1)->contents() == reused);
  std::printf("[branch] copied two sliding layers, ring %d\n",
              cm.kv_ring_cap(b, 1));
}

TEST(context_branches, a_descendant_keeps_its_kv_across_scenes)
{
  vpipe::Session session;
  auto* mc = session.metal_compute();
  if (!mc || !mc->valid()) { return; }
  ContextManager::Spec s;
  s.metal = mc;
  s.kv_layout = ContextManager::KvLayout::Contiguous;
  s.n_layers = 4;
  s.n_kv_heads = 1;
  s.head_dim = 8;
  s.max_seq = 64;
  s.page_tokens = 8;
  s.max_pages = 3;
  s.sliding_window = s.sliding_chunk = 4;
  using Kind = ContextManager::LayerKind;
  s.layer_kind = {Kind::Full, Kind::Sliding, Kind::Full, Kind::Sliding};
  s.kv_source = {-1, -1, 0, 1};
  int preserved = 0;
  for (bool detach : {false, true}) {
    ContextManager cm(s, &session);
    const auto base = cm.acquire_root();
    EXPECT_TRUE(cm.full_layers_paged() && cm.append(base, 8).valid());
    const auto slot = cm.reserve_branches(1, 1).at(0);
    EXPECT_TRUE(cm.rebranch(slot, base));
    const auto old = cm.append(slot, 3).page_id;
    // Re-fetch pool pointers after every append: growth may relocate them.
    auto put = [&](PageId page, int value) {
      if (!page.valid()) { return false; }
      for (auto* b : {cm.kpool(0), cm.vpool(0)}) {
        if (!b || b->byte_size() < (page.v + 1) * cm.page_stride_bytes()) {
          return false;
        }
        auto* data = static_cast<std::uint8_t*>(b->contents());
        data[page.v * cm.page_stride_bytes()] = value;
      }
      return true;
    };
    ASSERT_TRUE(put(old, 47));
    auto* ring = cm.kv_v(slot, 1);
    ASSERT_TRUE(ring && !ring->empty());
    if (!ring || ring->empty()) { return; }
    std::memset(ring->contents(), 19, ring->byte_size());
    const auto fork = cm.branch(slot);
    if (detach) { cm.detach_branch(slot); }
    EXPECT_TRUE(cm.rebranch(slot, base));
    EXPECT_TRUE(put(cm.append(slot, 2).page_id, 55));
    const auto* copy = cm.kv_v(fork, 3);
    ASSERT_TRUE(copy && !copy->empty());
    if (!old.valid() || !copy || copy->empty()) { return; }
    EXPECT_TRUE(*static_cast<std::uint8_t*>(copy->contents()) == 19);
    for (auto* b : {cm.kpool(0), cm.vpool(0)}) {
      if (!b || b->byte_size() < (old.v + 1) * cm.page_stride_bytes()) {
        EXPECT_TRUE(false);
        return;
      }
      const auto* data = static_cast<const std::uint8_t*>(b->contents());
      if (data[old.v * cm.page_stride_bytes()] == 47) { ++preserved; }
    }
    cm.release(slot);
    cm.release(base);
    cm.release(fork);
    EXPECT_TRUE(cm.pages_in_use() == 0);
  }
  std::printf("[branch] descendant K/V markers kept: %d/4\n", preserved);
  EXPECT_TRUE(preserved == 4);
}
