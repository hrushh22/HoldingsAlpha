#include "holdingsalpha/order_book.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace holdingsalpha {

namespace {

void require_positive(Qty qty) {
    if (qty <= 0) throw std::invalid_argument("quantity must be positive");
}

}  // namespace

OrderBook::OrderBook(Price base_price, std::size_t num_levels, std::size_t reserve_orders)
    : base_(base_price), num_levels_(num_levels), index_(reserve_orders) {
    if (num_levels == 0 || num_levels > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("num_levels out of range");
    }
    for (auto& side : levels_) side.assign(num_levels, Level{});
    pool_.reserve(reserve_orders);
    fills_.reserve(64);
}

std::int32_t OrderBook::level_index(Price price) const {
    if (price < base_ || price >= base_ + static_cast<Price>(num_levels_)) {
        throw std::out_of_range("price outside the book range");
    }
    return static_cast<std::int32_t>(price - base_);
}

std::optional<LevelQty> OrderBook::best_level(Side side) const noexcept {
    const std::int32_t idx = best_[slot_of(side)];
    if (idx < 0) return std::nullopt;
    return LevelQty{base_ + idx, levels_[slot_of(side)][static_cast<std::size_t>(idx)].total};
}

const std::vector<Fill>& OrderBook::add_limit(OrderId id, Side side, Price price, Qty qty) {
    require_positive(qty);
    const std::int32_t level = level_index(price);
    if (index_.contains(id)) throw std::invalid_argument("duplicate order id");
    fills_.clear();
    const Qty remaining = match(id, side, qty, price);
    if (remaining > 0) rest(id, side, level, remaining);
    return fills_;
}

const std::vector<Fill>& OrderBook::market(OrderId id, Side side, Qty qty) {
    require_positive(qty);
    fills_.clear();
    const Price unbounded =
        side == Side::Buy ? std::numeric_limits<Price>::max() : std::numeric_limits<Price>::min();
    match(id, side, qty, unbounded);
    return fills_;
}

bool OrderBook::cancel(OrderId id) {
    const auto found = index_.find(id);
    if (!found) return false;
    const std::int32_t slot = *found;
    const Node& node = pool_[static_cast<std::size_t>(slot)];
    const Side side = node.side;
    const std::int32_t level_idx = node.level;
    Level& level = levels_[slot_of(side)][static_cast<std::size_t>(level_idx)];
    level.total -= node.qty;
    unlink(level, slot);
    index_.erase(id);
    release(slot);
    if (level.head < 0 && best_[slot_of(side)] == level_idx) advance_best(side);
    return true;
}

const std::vector<Fill>& OrderBook::modify(OrderId id, Price new_price, Qty new_qty) {
    require_positive(new_qty);
    const auto found = index_.find(id);
    if (!found) throw std::out_of_range("unknown order id");
    Node& node = pool_[static_cast<std::size_t>(*found)];
    const std::int32_t new_level = level_index(new_price);
    if (new_level == node.level && new_qty <= node.qty) {
        levels_[slot_of(node.side)][static_cast<std::size_t>(node.level)].total -= node.qty - new_qty;
        node.qty = new_qty;
        fills_.clear();
        return fills_;
    }
    const Side side = node.side;
    cancel(id);
    return add_limit(id, side, new_price, new_qty);
}

Qty OrderBook::match(OrderId taker, Side side, Qty qty, Price limit) {
    const Side maker_side = opposite(side);
    auto& levels = levels_[slot_of(maker_side)];
    while (qty > 0 && best_[slot_of(maker_side)] >= 0) {
        const std::int32_t idx = best_[slot_of(maker_side)];
        const Price price = base_ + idx;
        if (side == Side::Buy ? price > limit : price < limit) break;
        Level& level = levels[static_cast<std::size_t>(idx)];
        while (qty > 0 && level.head >= 0) {
            const std::int32_t slot = level.head;
            Node& maker = pool_[static_cast<std::size_t>(slot)];
            const Qty traded = std::min(qty, maker.qty);
            fills_.push_back(Fill{maker.id, taker, price, traded});
            maker.qty -= traded;
            level.total -= traded;
            qty -= traded;
            if (maker.qty == 0) {
                unlink(level, slot);
                index_.erase(maker.id);
                release(slot);
            }
        }
        if (level.head < 0) advance_best(maker_side);
    }
    return qty;
}

void OrderBook::rest(OrderId id, Side side, std::int32_t level_idx, Qty qty) {
    const std::int32_t slot = acquire();
    Node& node = pool_[static_cast<std::size_t>(slot)];
    Level& level = levels_[slot_of(side)][static_cast<std::size_t>(level_idx)];
    node.id = id;
    node.qty = qty;
    node.level = level_idx;
    node.side = side;
    node.next = -1;
    node.prev = level.tail;
    if (level.tail >= 0) {
        pool_[static_cast<std::size_t>(level.tail)].next = slot;
    } else {
        level.head = slot;
    }
    level.tail = slot;
    level.total += qty;
    index_.insert(id, slot);

    std::int32_t& best = best_[slot_of(side)];
    if (best < 0 || (side == Side::Buy ? level_idx > best : level_idx < best)) best = level_idx;
}

void OrderBook::unlink(Level& level, std::int32_t slot) noexcept {
    const Node& node = pool_[static_cast<std::size_t>(slot)];
    if (node.prev >= 0) {
        pool_[static_cast<std::size_t>(node.prev)].next = node.next;
    } else {
        level.head = node.next;
    }
    if (node.next >= 0) {
        pool_[static_cast<std::size_t>(node.next)].prev = node.prev;
    } else {
        level.tail = node.prev;
    }
}

std::int32_t OrderBook::acquire() {
    if (free_head_ >= 0) {
        const std::int32_t slot = free_head_;
        free_head_ = pool_[static_cast<std::size_t>(slot)].next;
        return slot;
    }
    pool_.emplace_back();
    return static_cast<std::int32_t>(pool_.size() - 1);
}

void OrderBook::release(std::int32_t slot) noexcept {
    pool_[static_cast<std::size_t>(slot)].next = free_head_;
    free_head_ = slot;
}

// Called when the best level has just emptied. Walks away from the touch to
// the next occupied level, so best prices are recomputed lazily.
void OrderBook::advance_best(Side side) noexcept {
    const auto& levels = levels_[slot_of(side)];
    std::int32_t i = best_[slot_of(side)];
    const auto n = static_cast<std::int32_t>(num_levels_);
    if (side == Side::Buy) {
        while (i >= 0 && levels[static_cast<std::size_t>(i)].head < 0) --i;
    } else {
        while (i < n && levels[static_cast<std::size_t>(i)].head < 0) ++i;
        if (i >= n) i = -1;
    }
    best_[slot_of(side)] = i;
}

std::vector<LevelQty> OrderBook::depth(Side side, std::size_t n) const {
    std::vector<LevelQty> out;
    std::int32_t i = best_[slot_of(side)];
    const auto& levels = levels_[slot_of(side)];
    const auto last = static_cast<std::int32_t>(num_levels_);
    const std::int32_t step = side == Side::Buy ? -1 : 1;
    while (i >= 0 && i < last && out.size() < n) {
        const Level& level = levels[static_cast<std::size_t>(i)];
        if (level.head >= 0) out.push_back({base_ + i, level.total});
        i += step;
    }
    return out;
}

Qty OrderBook::volume_at(Side side, Price price) const noexcept {
    if (price < base_ || price >= base_ + static_cast<Price>(num_levels_)) return 0;
    return levels_[slot_of(side)][static_cast<std::size_t>(price - base_)].total;
}

}  // namespace holdingsalpha
