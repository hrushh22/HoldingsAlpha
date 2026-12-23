#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <vector>

#include "holdingsalpha/queries.hpp"
#include "holdingsalpha/types.hpp"

namespace holdingsalpha {

enum class ApplyResult : std::uint8_t {
    Applied,       // the update was applied
    Stale,         // already covered by the book, ignored
    Gap,           // a sequence gap was found, the book now needs a resync
    NeedsResync,   // rejected because the book is waiting for a snapshot
};

// Aggregated depth book (price to total size) rebuilt from an exchange feed.
//
// A delta that carries sequence numbers first..last is applied when it
// overlaps or directly follows the book state. This covers both feeds with one
// number per message (first equal to last) and feeds that send update id ranges.
// A delta that starts beyond the next expected number marks the book as needing
// a resync, and every later delta is rejected until a new snapshot arrives.
class L2Book {
public:
    void apply_snapshot(Sequence seq, const std::vector<LevelQty>& bids,
                        const std::vector<LevelQty>& asks);

    // A quantity of zero removes the level.
    ApplyResult apply_delta(Sequence first, Sequence last, const std::vector<LevelQty>& bids,
                            const std::vector<LevelQty>& asks);
    ApplyResult apply_delta(Sequence seq, const std::vector<LevelQty>& bids,
                            const std::vector<LevelQty>& asks) {
        return apply_delta(seq, seq, bids, asks);
    }

    bool needs_resync() const noexcept { return needs_resync_; }
    void request_resync() noexcept { needs_resync_ = true; }
    Sequence last_sequence() const noexcept { return last_seq_; }

    std::optional<LevelQty> best_bid() const noexcept;
    std::optional<LevelQty> best_ask() const noexcept;
    TopOfBook top_of_book() const noexcept { return {best_bid(), best_ask()}; }
    std::vector<LevelQty> depth(Side side, std::size_t n) const;
    Qty volume_at(Side side, Price price) const noexcept;
    std::size_t level_count(Side side) const noexcept;

private:
    std::map<Price, Qty, std::greater<>> bids_;
    std::map<Price, Qty> asks_;
    Sequence last_seq_ = 0;
    bool needs_resync_ = true;
};

}  // namespace holdingsalpha
