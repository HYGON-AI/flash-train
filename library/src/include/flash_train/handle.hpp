// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_HANDLE_HPP_
#define FTRAIN_HANDLE_HPP_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ftrain {

// The process-wide Handle: the ops registered in it and the selection cache they share. The cache,
// one table shared by every op, keeps at most capacity selections, an op name and a Problem key
// identifying one. find() counts one hit per entry, and once a shard is full, storing a new key
// evicts from that shard a batch of its least-hit entries. Thread-safe.
class Handle final {
  public:
    // The capacity of the process-wide Handle: the most selections kept across every op.
    static constexpr std::size_t kDefaultCapacity = 10000000;

    // Independently locked shares of the capacity.
    static constexpr std::size_t kShardCount = 64;

    // What a selection reads of one call, as the op's Problem renders it to text. Calls with
    // equal keys must select the same implementations.
    using Key = std::string;

    // The implementations an op selected for one key, in preference order, by name: the op's
    // table knows each of them.
    using Selection = std::vector<const char*>;

    // A Handle of kDefaultCapacity.
    Handle() noexcept : Handle(kDefaultCapacity) {}

    // A Handle of capacity selections. Zero throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT.
    explicit Handle(std::size_t capacity);

    // Registers table as op's, where the op keeps its implementations by name. The Handle keeps
    // the pointer, which must stay valid while the process runs. Registering op's own table again
    // changes nothing. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when op is null or
    // empty, table is null or op has another table.
    void registerOp(const char* op, const void* table);

    // The table op registered, or nullptr when op is not registered. Throws Exception with
    // FTRAIN_STATUS_INVALID_ARGUMENT when op is null or empty.
    const void* findOp(const char* op) const;

    // Returns the selection stored for op under key, counting one hit for the entry, or no value
    // when there is none. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when op is null or
    // empty.
    std::optional<Selection> find(const char* op, const Key& key) const;

    // Stores selection for op under key when the key has none yet; an empty selection is not
    // stored. When the key's shard is full, a batch of its least-hit entries is evicted to make
    // room. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when op is null or empty.
    void store(const char* op, const Key& key, const Selection& selection);

    // Returns the number of stored selections, summed across shards.
    std::size_t getSize() const;

  private:
    static constexpr std::size_t kEvictionBatchDivisor = 8;

    struct CacheKey final {
        std::string op;
        Key text;

        bool operator==(const CacheKey& other) const { return op == other.op && text == other.text; }
    };

    struct CacheKeyHash final {
        std::size_t operator()(const CacheKey& key) const noexcept;
    };

    // One stored selection and its hit count.
    struct Entry final {
        Entry() = default;

        explicit Entry(Selection entry_selection) : selection(std::move(entry_selection)) {}

        Entry(Entry&& other) noexcept
            : selection(std::move(other.selection)), hits(other.hits.load(std::memory_order_relaxed)) {}

        Entry& operator=(Entry&& other) noexcept {
            selection = std::move(other.selection);
            hits.store(other.hits.load(std::memory_order_relaxed), std::memory_order_relaxed);
            return *this;
        }

        Selection selection;
        mutable std::atomic<std::uint64_t> hits{0};
    };

    using Selections = std::unordered_map<CacheKey, Entry, CacheKeyHash>;

    // One independently locked share of the capacity.
    struct Shard final {
        std::shared_mutex mutex;
        Selections selections;
    };

    // Evicts a batch of the shard's least-hit entries; the caller holds the shard's exclusive lock.
    void evictLeastHitBatch(Shard& shard) const;

    Shard& shardFor(std::size_t hash) const noexcept { return shards_[hash % kShardCount]; }

    std::size_t shard_capacity_ = 0;
    mutable std::array<Shard, kShardCount> shards_{};

    mutable std::shared_mutex ops_mutex_;
    std::unordered_map<std::string, const void*> ops_;
};

// Returns the process-wide Handle.
Handle& getGlobalHandle();

}  // namespace ftrain

#endif
