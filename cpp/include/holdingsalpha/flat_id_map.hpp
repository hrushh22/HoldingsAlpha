#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "holdingsalpha/types.hpp"

namespace holdingsalpha {

// Open addressing hash map from order id to pool slot. Linear probing with
// backward shift deletion, so there are no tombstones and no node allocations.
class FlatIdMap {
public:
    explicit FlatIdMap(std::size_t expected = 16) {
        std::size_t cap = 16;
        while (cap < expected * 2) cap <<= 1;
        slots_.assign(cap, Slot{});
        mask_ = cap - 1;
    }

    std::size_t size() const noexcept { return size_; }

    std::optional<std::int32_t> find(OrderId key) const noexcept {
        for (std::size_t i = home(key);; i = (i + 1) & mask_) {
            const Slot& s = slots_[i];
            if (!s.used) return std::nullopt;
            if (s.key == key) return s.value;
        }
    }

    bool contains(OrderId key) const noexcept { return find(key).has_value(); }

    // The key must not be present.
    void insert(OrderId key, std::int32_t value) {
        if ((size_ + 1) * 2 > slots_.size()) grow();
        place(key, value);
        ++size_;
    }

    bool erase(OrderId key) noexcept {
        std::size_t i = home(key);
        for (;; i = (i + 1) & mask_) {
            if (!slots_[i].used) return false;
            if (slots_[i].key == key) break;
        }
        std::size_t j = i;
        for (;;) {
            j = (j + 1) & mask_;
            if (!slots_[j].used) break;
            const std::size_t k = home(slots_[j].key);
            const bool movable = (i <= j) ? (k <= i || k > j) : (k <= i && k > j);
            if (movable) {
                slots_[i] = slots_[j];
                i = j;
            }
        }
        slots_[i].used = false;
        --size_;
        return true;
    }

private:
    struct Slot {
        OrderId key = 0;
        std::int32_t value = -1;
        bool used = false;
    };

    std::size_t home(OrderId key) const noexcept {
        key += 0x9e3779b97f4a7c15ULL;
        key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
        key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<std::size_t>(key ^ (key >> 31)) & mask_;
    }

    void place(OrderId key, std::int32_t value) noexcept {
        std::size_t i = home(key);
        while (slots_[i].used) i = (i + 1) & mask_;
        slots_[i] = Slot{key, value, true};
    }

    void grow() {
        std::vector<Slot> old = std::move(slots_);
        slots_.assign(old.size() * 2, Slot{});
        mask_ = slots_.size() - 1;
        for (const Slot& s : old) {
            if (s.used) place(s.key, s.value);
        }
    }

    std::vector<Slot> slots_;
    std::size_t mask_ = 0;
    std::size_t size_ = 0;
};

}  // namespace holdingsalpha
