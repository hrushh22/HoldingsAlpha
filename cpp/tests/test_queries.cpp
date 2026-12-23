#include <gtest/gtest.h>

#include "holdingsalpha/queries.hpp"

using namespace holdingsalpha;

namespace {

TopOfBook top(Price bp, Qty bq, Price ap, Qty aq) {
    return {LevelQty{bp, bq}, LevelQty{ap, aq}};
}

}  // namespace

TEST(Queries, SpreadAndMid) {
    const auto t = top(100, 5, 103, 5);
    EXPECT_EQ(spread(t), 3);
    EXPECT_DOUBLE_EQ(*mid(t), 101.5);
}

TEST(Queries, MicropriceLeansTowardThinSide) {
    // Little size on the ask means buyers are likely to lift it, so the
    // microprice sits closer to the ask than the mid does.
    const auto t = top(100, 9, 102, 1);
    EXPECT_DOUBLE_EQ(*microprice(t), (100.0 * 1 + 102.0 * 9) / 10.0);
    EXPECT_GT(*microprice(t), *mid(t));
    EXPECT_DOUBLE_EQ(*microprice(top(100, 4, 102, 4)), 101.0);
}

TEST(Queries, OneSidedBookHasNoDerivedPrices) {
    const TopOfBook t{LevelQty{100, 5}, std::nullopt};
    EXPECT_FALSE(spread(t));
    EXPECT_FALSE(mid(t));
    EXPECT_FALSE(microprice(t));
}

TEST(Queries, OfiBidSizeChangeAtSamePrice) {
    // The bid grows by 3 and the ask is unchanged, so flow is +3.
    EXPECT_EQ(order_flow_imbalance(top(100, 5, 101, 4), top(100, 8, 101, 4)), 3);
}

TEST(Queries, OfiAskSizeGrowthIsNegative) {
    EXPECT_EQ(order_flow_imbalance(top(100, 5, 101, 4), top(100, 5, 101, 10)), -6);
}

TEST(Queries, OfiBidPriceImprovesAndAskRetreats) {
    // New higher bid adds its full size. A higher ask removes the old ask size.
    EXPECT_EQ(order_flow_imbalance(top(100, 5, 101, 4), top(101, 7, 102, 9)), 7 + 4);
}

TEST(Queries, OfiBidFallsAndAskImproves) {
    EXPECT_EQ(order_flow_imbalance(top(100, 5, 101, 4), top(99, 7, 100, 9)), -5 - 9);
}

TEST(Queries, OfiHandlesMissingSides) {
    const TopOfBook none{};
    EXPECT_EQ(order_flow_imbalance(none, top(100, 5, 101, 4)), 5 - 4);
    EXPECT_EQ(order_flow_imbalance(top(100, 5, 101, 4), none), -5 + 4);
}
