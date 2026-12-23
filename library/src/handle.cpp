// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "flash_train/error.hpp"
#include "flash_train/handle.hpp"

namespace ftrain {

std::size_t Handle::CacheKeyHash::operator()(const CacheKey& key) const noexcept {
    const std::size_t op   = std::hash<std::string>{}(key.op);
    const std::size_t text = std::hash<std::string>{}(key.text);
    return op ^ (text + 0x9e3779b97f4a7c15 + (op << 6) + (op >> 2));
}

Handle::Handle(std::size_t capacity) {
    FTRAIN_REQUIRE(capacity > 0, FTRAIN_STATUS_INVALID_ARGUMENT, "Handle: capacity must be positive");
    shard_capacity_ = (capacity + kShardCount - 1) / kShardCount;
}

void Handle::registerOp(const char* op, const void* table) {
    FTRAIN_REQUIRE(op != nullptr && op[0] != '\0' && table != nullptr,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "Handle::registerOp: op must not be empty and table must not be null");
    const std::unique_lock lock(ops_mutex_);
    const auto insertion = ops_.emplace(op, table);
    if (!insertion.second && insertion.first->second != table) {
        FTRAIN_THROW(FTRAIN_STATUS_INVALID_ARGUMENT, "Handle::registerOp: %s has another table registered", op);
    }
}

const void* Handle::findOp(const char* op) const {
    FTRAIN_REQUIRE(
        op != nullptr && op[0] != '\0', FTRAIN_STATUS_INVALID_ARGUMENT, "Handle::findOp: op must not be empty");
    const std::shared_lock lock(ops_mutex_);
    const auto found = ops_.find(op);
    return found == ops_.end() ? nullptr : found->second;
}

std::optional<Handle::Selection> Handle::find(const char* op, const Key& key) const {
    FTRAIN_REQUIRE(
        op != nullptr && op[0] != '\0', FTRAIN_STATUS_INVALID_ARGUMENT, "Handle::find: op must not be empty");
    const CacheKey cache_key{op, key};
    Shard& shard = shardFor(CacheKeyHash{}(cache_key));
    const std::shared_lock lock(shard.mutex);
    const auto found = shard.selections.find(cache_key);
    if (found == shard.selections.end()) { return std::nullopt; }
    found->second.hits.fetch_add(1, std::memory_order_relaxed);
    return found->second.selection;
}

void Handle::store(const char* op, const Key& key, const Selection& selection) {
    FTRAIN_REQUIRE(
        op != nullptr && op[0] != '\0', FTRAIN_STATUS_INVALID_ARGUMENT, "Handle::store: op must not be empty");
    if (selection.empty()) { return; }
    CacheKey cache_key{op, key};
    Shard& shard = shardFor(CacheKeyHash{}(cache_key));
    const std::unique_lock lock(shard.mutex);
    if (shard.selections.size() >= shard_capacity_ && shard.selections.find(cache_key) == shard.selections.end()) {
        evictLeastHitBatch(shard);
    }
    shard.selections.emplace(std::move(cache_key), Entry{selection});
}

std::size_t Handle::getSize() const {
    std::size_t size = 0;
    for (Shard& shard : shards_) {
        const std::shared_lock lock(shard.mutex);
        size += shard.selections.size();
    }
    return size;
}

void Handle::evictLeastHitBatch(Shard& shard) const {
    const std::size_t batch = std::max<std::size_t>(1, shard.selections.size() / kEvictionBatchDivisor);
    std::vector<std::pair<std::uint64_t, Selections::const_iterator>> candidates;
    candidates.reserve(shard.selections.size());
    for (auto entry = shard.selections.begin(); entry != shard.selections.end(); ++entry) {
        candidates.emplace_back(entry->second.hits.load(std::memory_order_relaxed), entry);
    }
    std::nth_element(candidates.begin(),
                     candidates.begin() + static_cast<std::ptrdiff_t>(batch - 1),
                     candidates.end(),
                     [](const auto& left, const auto& right) { return left.first < right.first; });
    for (std::size_t index = 0; index < batch; ++index) { shard.selections.erase(candidates[index].second); }
}

Handle& getGlobalHandle() {
    static Handle handle;
    return handle;
}

}  // namespace ftrain
