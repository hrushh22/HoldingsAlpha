#include "holdingsalpha/l2_book.hpp"

#include <stdexcept>

namespace holdingsalpha {

namespace {

void check(const std::vector<LevelQty>& levels) {
    for (const LevelQty& level : levels) {
        if (level.qty < 0) throw std::invalid_argument("level quantity must not be negative");
    }
}

template <class Map>
void upsert(Map& side, const std::vector<LevelQty>& updates) {
    for (const LevelQty& u : updates) {
        if (u.qty == 0) {
            side.erase(u.price);
        } else {
            side[u.price] = u.qty;
        }
    }
}

template <class Map>
std::optional<LevelQty> front(const Map& side) {
    if (side.empty()) return std::nullopt;
    return LevelQty{side.begin()->first, side.begin()->second};
}

template <class Map>
std::vector<LevelQty> top(const Map& side, std::size_t n) {
    std::vector<LevelQty> out;
    for (auto it = side.begin(); it != side.end() && out.size() < n; ++it) {
        out.push_back({it->first, it->second});
    }
    return out;
}

}  // namespace

void L2Book::apply_snapshot(Sequence seq, const std::vector<LevelQty>& bids,
                            const std::vector<LevelQty>& asks) {
    check(bids);
    check(asks);
    bids_.clear();
    asks_.clear();
    upsert(bids_, bids);
    upsert(asks_, asks);
    last_seq_ = seq;
    needs_resync_ = false;
}

ApplyResult L2Book::apply_delta(Sequence first, Sequence last, const std::vector<LevelQty>& bids,
                                const std::vector<LevelQty>& asks) {
    if (first > last) throw std::invalid_argument("first sequence is after last");
    check(bids);
    check(asks);
    if (needs_resync_) return ApplyResult::NeedsResync;
    if (last <= last_seq_) return ApplyResult::Stale;
    if (first > last_seq_ + 1) {
        needs_resync_ = true;
        return ApplyResult::Gap;
    }
    upsert(bids_, bids);
    upsert(asks_, asks);
    last_seq_ = last;
    return ApplyResult::Applied;
}

std::optional<LevelQty> L2Book::best_bid() const noexcept { return front(bids_); }
std::optional<LevelQty> L2Book::best_ask() const noexcept { return front(asks_); }

std::vector<LevelQty> L2Book::depth(Side side, std::size_t n) const {
    return side == Side::Buy ? top(bids_, n) : top(asks_, n);
}

Qty L2Book::volume_at(Side side, Price price) const noexcept {
    if (side == Side::Buy) {
        const auto it = bids_.find(price);
        return it == bids_.end() ? 0 : it->second;
    }
    const auto it = asks_.find(price);
    return it == asks_.end() ? 0 : it->second;
}

std::size_t L2Book::level_count(Side side) const noexcept {
    return side == Side::Buy ? bids_.size() : asks_.size();
}

}  // namespace holdingsalpha
