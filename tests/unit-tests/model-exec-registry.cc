// ModelExecRegistry: the LM-model plugin extension point. Register a stub
// arch -> ModelExec factory and verify contains / create / first-wins /
// unknown-arch, without any real weights. The dispatch consult itself
// lives in LoadedLanguageModel (a 3-line lookup before the built-in arch
// cascade); this isolates the registry behavior.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/session.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/model-exec.h"
#include "generative-models/model-exec-registry.h"
#include "generative-models/model-loader.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <unordered_set>
#include <unistd.h>

using namespace vpipe::genai;

namespace {

// Minimal ModelExec: the 4 pure-virtuals + owns_kv()==true (as every live
// metal exec is), enough for the registry to hand one back.
class StubExec : public ModelExec {
public:
  std::int32_t prefill(ContextId, std::span<const std::int32_t>) override
  {
    return 7;
  }
  std::int32_t decode_one(ContextId, std::int32_t) override { return 7; }
  bool valid() const noexcept override { return true; }
  bool owns_kv() const noexcept override { return true; }
  void set_eval_per_layer(bool) noexcept override {}
};

}  // namespace

TEST(model_exec_registry, register_contains_create)
{
  ModelExecRegistry& reg = ModelExecRegistry::get();

  // Unknown until registered.
  EXPECT_FALSE(reg.contains("StubArchForTest"));

  const bool first = reg.register_arch(
      "StubArchForTest", [](const ModelExecCreateArgs&) {
        return std::unique_ptr<ModelExec>(new StubExec());
      });
  EXPECT_TRUE(first);
  EXPECT_TRUE(reg.contains("StubArchForTest"));

  // First-wins: a second registration for the same arch is ignored.
  const bool second = reg.register_arch(
      "StubArchForTest",
      [](const ModelExecCreateArgs&) { return std::unique_ptr<ModelExec>(); });
  EXPECT_FALSE(second);

  // create() returns the stub for the registered arch.
  ModelConfig cfg;
  cfg.architecture = "StubArchForTest";
  const ModelExecCreateArgs args{
      "/tmp/nonexistent", cfg, nullptr, nullptr, 256u, 16u, false};
  auto exec = reg.create("StubArchForTest", args);
  ASSERT_TRUE(exec != nullptr);
  EXPECT_TRUE(exec->valid());
  EXPECT_TRUE(exec->owns_kv());

  // Unknown arch -> nullptr.
  EXPECT_TRUE(reg.create("NoSuchArchXyz", args) == nullptr);
}

TEST(model_exec_registry, empty_arch_or_null_factory_rejected)
{
  ModelExecRegistry& reg = ModelExecRegistry::get();
  EXPECT_FALSE(reg.register_arch("", [](const ModelExecCreateArgs&) {
    return std::unique_ptr<ModelExec>(new StubExec());
  }));
  EXPECT_FALSE(reg.register_arch("SomeArch", ModelExecFactory{}));
}

TEST(model_exec_registry, failed_branches_release_the_whole_request)
{
  // Refuse the second sibling, then the next single fork. Fail *after*
  // taking ownership so a missing release is visible through kv_bytes().
  struct ForkExec final : StubExec {
    std::unordered_set<std::uint32_t> held;
    int calls = 0;
    int reserved = 0;
    bool branch_context(ContextId, ContextId child) override
    {
      held.insert(child.v);
      ++calls;
      if (calls == 5) { throw std::runtime_error("fork refused"); }
      return calls != 2 && calls != 3;
    }
    bool supports_branch_pool() const noexcept override { return true; }
    bool reserve_branch_context(ContextId child, int) override
    {
      held.insert(child.v);
      return ++reserved != 2;
    }
    bool rebranch_context(ContextId, ContextId) override { return true; }
    bool detach_branch_context(ContextId) override { return true; }
    void release_context(ContextId id) override { held.erase(id.v); }
    std::size_t kv_bytes() const override { return held.size(); }
  };
  namespace fs = std::filesystem;
  vpipe::Session session;
  auto* mc = session.metal_compute();
  if (!mc || !mc->valid()) { return; }
  std::string path = (fs::temp_directory_path() / "fork-XXXXXX").string();
  if (!::mkdtemp(path.data())) { throw std::runtime_error("mkdtemp"); }
  struct Temp {
    fs::path dir;
    ~Temp() { std::error_code ec; fs::remove_all(dir, ec); }
  } tmp{path};
  std::ofstream(tmp.dir / "config.json") << R"({"architectures":["ForkTest"]})";
  std::ofstream(tmp.dir / "tokenizer.json")
      << R"({"model":{"type":"BPE","vocab":{"a":0},"merges":[]}})";
  ModelExecRegistry::get().register_arch("ForkTest", [](const auto&) {
    return std::make_unique<ForkExec>();
  });
  LoadSpec spec;
  spec.hf_dir = path;
  auto lm = session.generative_model_manager()->load(spec);
  ASSERT_TRUE(lm && lm->valid());
  if (!lm || !lm->valid()) { return; }
  auto root = lm->make_context();
  root.set_last_predicted_id(37);
  auto failed = lm->branch(root, 2);
  std::printf("[branch] refused batch: %zu returned, %zu held\n",
              failed.size(), lm->kv_bytes());
  EXPECT_TRUE(failed.empty() && lm->kv_bytes() == 0);
  EXPECT_FALSE(lm->branch(root).valid());
  EXPECT_TRUE(lm->kv_bytes() == 0);
  bool caught = false;
  try {
    (void)lm->branch(root, 2);
  } catch (const std::runtime_error&) {
    caught = true;
  }
  EXPECT_TRUE(caught && lm->kv_bytes() == 0);
  auto retry = lm->branch(root, 3);
  EXPECT_TRUE(retry.size() == 3 && lm->kv_bytes() == 3);
  for (const auto& c : retry) { EXPECT_TRUE(c.last_predicted_id() == 37); }
  retry.clear();
  EXPECT_TRUE(lm->kv_bytes() == 0);
  auto pool = lm->m_reserve_branches(3, 32);
  EXPECT_TRUE(pool.size() == 1 && lm->kv_bytes() == 1);
  if (pool.empty()) { return; }
  EXPECT_FALSE(lm->m_rebranch(root, root));
  // The two managers can issue identical numeric ids.
  vpipe::Session other;
  auto lm2 = other.generative_model_manager()->load(spec);
  ASSERT_TRUE(lm2 && lm2->valid());
  if (!lm2 || !lm2->valid()) { return; }
  auto foreign = lm2->make_context();
  EXPECT_FALSE(lm->branch(foreign).valid());
  EXPECT_FALSE(lm->m_rebranch(pool.front(), foreign));
  EXPECT_FALSE(lm->m_rebranch(foreign, root));
  EXPECT_FALSE(lm->m_detach_branch(foreign));
  EXPECT_TRUE(lm->m_rebranch(pool.front(), root));
  EXPECT_TRUE(pool.front().last_predicted_id() == 37);
  EXPECT_TRUE(lm->m_detach_branch(pool.front()));
  EXPECT_TRUE(pool.front().last_predicted_id() == -1);
  pool.clear();
  EXPECT_TRUE(lm->kv_bytes() == 0);
}
