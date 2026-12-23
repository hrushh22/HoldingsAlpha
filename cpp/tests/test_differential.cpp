#include <gtest/gtest.h>

#include "event_stream.hpp"
#include "holdingsalpha/order_book.hpp"
#include "holdingsalpha/reference_book.hpp"

using namespace holdingsalpha;
namespace common = holdingsalpha::common;

namespace {

void run_differential(const common::StreamConfig& cfg) {
    OrderBook fast(common::kBasePrice, common::kLevels, 1024);
    ReferenceBook ref;
    const auto stream = common::make_stream(cfg);

    std::size_t total_fills = 0;
    for (std::size_t i = 0; i < stream.size(); ++i) {
        const common::Event& e = stream[i];
        const std::vector<Fill>& got = common::apply(fast, e);
        const std::vector<Fill>& want = common::apply(ref, e);
        ASSERT_EQ(got, want) << "fills differ at event " << i;
        ASSERT_EQ(fast.top_of_book(), ref.top_of_book()) << "top of book differs at event " << i;
        ASSERT_EQ(fast.order_count(), ref.order_count()) << "order count differs at event " << i;
        if (i % 97 == 0) {
            ASSERT_EQ(fast.depth(Side::Buy, 8), ref.depth(Side::Buy, 8)) << "bid depth at " << i;
            ASSERT_EQ(fast.depth(Side::Sell, 8), ref.depth(Side::Sell, 8)) << "ask depth at " << i;
        }
        total_fills += got.size();
    }
    EXPECT_EQ(fast.depth(Side::Buy, 100000), ref.depth(Side::Buy, 100000));
    EXPECT_EQ(fast.depth(Side::Sell, 100000), ref.depth(Side::Sell, 100000));
    EXPECT_GT(total_fills, stream.size() / 50) << "stream should produce a healthy number of fills";
}

}  // namespace

TEST(Differential, DefaultMix) {
    for (std::uint64_t seed : {1ULL, 2ULL, 3ULL}) {
        common::StreamConfig cfg;
        cfg.seed = seed;
        cfg.events = 60000;
        run_differential(cfg);
    }
}

TEST(Differential, AggressiveFlowWithManyMarkets) {
    common::StreamConfig cfg;
    cfg.seed = 7;
    cfg.events = 60000;
    cfg.aggressive = 0.5;
    cfg.market = 0.15;
    run_differential(cfg);
}

TEST(Differential, ModifyHeavyFlow) {
    common::StreamConfig cfg;
    cfg.seed = 11;
    cfg.events = 60000;
    cfg.cancel = 0.15;
    cfg.modify = 0.35;
    run_differential(cfg);
}
