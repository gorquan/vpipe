#ifndef VPIPE_GENERATIVE_MODELS_CONTEXT_BRANCHES_H
#define VPIPE_GENERATIVE_MODELS_CONTEXT_BRANCHES_H

#include "generative-models/model-exec.h"

#include <limits>
#include <new>
#include <span>

namespace vpipe::genai {

// Host backends that map LM ids to a ContextManager can fork all siblings
// under one lock. Keep the plugin ModelExec interface unchanged.
class MappedModelExec : public ModelExec {
public:
  bool branch_context(ContextId parent, ContextId child) final
  {
    return branch_contexts(parent, {&child, 1});
  }

  virtual bool branch_contexts(ContextId parent,
                               std::span<const ContextId> children) = 0;
};

namespace context_branches {

// A lazy root or a context just read from disk already exists when the
// map receives it. On collision or allocation failure give it back.
template<class Map>
auto adopt(ContextManager& cm, Map& map, ContextId key, ContextId id)
    -> typename Map::mapped_type*
{
  if (!id.valid()) { return nullptr; }
  try {
    if (key.valid()) {
      auto [it, added] = map.try_emplace(key.v, typename Map::mapped_type{id});
      if (added) { return &it->second; }
    }
  } catch (const std::bad_alloc&) {
    // Same cleanup as for an occupied key.
  } catch (...) {
    cm.release(id);
    throw;
  }
  cm.release(id);
  return nullptr;
}

// Reserve the map nodes first. Insertion can throw or find a duplicate;
// neither should strand a context or freeze the parent's tail. The
// caller serializes access to the map until all ids have been filled in.
template<class Map, class Create>
bool insert(ContextManager& cm, Map& map, std::span<const ContextId> keys,
            Create create)
try
{
  struct Pending {
    Map& map;
    std::span<const ContextId> keys;
    std::size_t count = 0;
    ~Pending()
    {
      while (count) { map.erase(keys[--count].v); }
    }
  } pending{map, keys};
  for (ContextId key : keys) {
    if (!key.valid() || !map.try_emplace(key.v).second) { return false; }
    ++pending.count;
  }
  // A fork returns all ids or none. A reservation here is for one slot.
  const auto ids = create();
  if (ids.size() != keys.size()) {
    for (auto id : ids) { cm.release(id); }
    return false;
  }
  for (std::size_t i = 0; i < keys.size(); ++i) {
    map.at(keys[i].v) = typename Map::mapped_type{ids[i]};
  }
  pending.count = 0;
  return true;
}
catch (const std::bad_alloc&) { return false; }

template<class Map>
bool fork(ContextManager& cm, Map& map, ContextId parent,
          std::span<const ContextId> children)
{
  if (children.empty() || children.size() > std::numeric_limits<int>::max()) {
    return false;
  }
  return insert(cm, map, children, [&] {
    return cm.branch(parent, static_cast<int>(children.size()));
  });
}

template<class Map>
bool reserve(ContextManager& cm, Map& map, ContextId child)
{
  return insert(cm, map, {&child, 1},
                [&] { return cm.reserve_branches(1, 0); });
}

}  // namespace context_branches
}  // namespace vpipe::genai

#endif
