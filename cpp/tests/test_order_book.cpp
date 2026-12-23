#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "holdingsalpha/order_book.hpp"

using namespace holdingsalpha;

namespace {

OrderBook make_book() { return OrderBook(0, 1000, 16); }

std::vector<Fill> copy(const std::vector<Fill>& fills) { return fills; }

}  // namespace

TEST(OrderBook, EmptyBookHasNoQuotes) {
    const auto book = make_book();
    EXPECT_FALSE(book.best_bid());
    EXPECT_FALSE(book.best_ask());
    EXPECT_FALSE(spread(book.top_of_book()));
}

TEST(OrderBook, RestingOrdersSetBestQuotes) {
    auto book = make_book();
    EXPECT_TRUE(book.add_limit(1, Side::Buy, 99, 10).empty());
    EXPECT_TRUE(book.add_limit(2, Side::Buy, 98, 5).empty());
    EXPECT_TRUE(book.add_limit(3, Side::Sell, 101, 7).empty());
    EXPECT_EQ(book.best_bid(), (LevelQty{99, 10}));
    EXPECT_EQ(book.best_ask(), (LevelQty{101, 7}));
    EXPECT_EQ(spread(book.top_of_book()), 2);
}

TEST(OrderBook, FillsAtMakerPrice) {
    auto book = make_book();
    book.add_limit(1, Side::Sell, 100, 10);
    const auto fills = copy(book.add_limit(2, Side::Buy, 105, 4));
    ASSERT_EQ(fills.size(), 1U);
    EXPECT_EQ(fills[0], (Fill{1, 2, 100, 4}));
    EXPECT_EQ(book.best_ask(), (LevelQty{100, 6}));
    EXPECT_FALSE(book.best_bid());
}

TEST(OrderBook, TimePriorityWithinLevel) {
    auto book = make_book();
    book.add_limit(1, Side::Sell, 100, 5);
    book.add_limit(2, Side::Sell, 100, 5);
    const auto fills = copy(book.market(3, Side::Buy, 7));
    ASSERT_EQ(fills.size(), 2U);
    EXPECT_EQ(fills[0], (Fill{1, 3, 100, 5}));
    EXPECT_EQ(fills[1], (Fill{2, 3, 100, 2}));
    EXPECT_EQ(book.volume_at(Side::Sell, 100), 3);
}

TEST(OrderBook, PricePriorityAcrossLevels) {
    auto book = make_book();
    book.add_limit(1, Side::Sell, 102, 5);
    book.add_limit(2, Side::Sell, 100, 5);
    book.add_limit(3, Side::Sell, 101, 5);
    const auto fills = copy(book.market(4, Side::Buy, 12));
    ASSERT_EQ(fills.size(), 3U);
    EXPECT_EQ(fills[0].price, 100);
    EXPECT_EQ(fills[1].price, 101);
    EXPECT_EQ(fills[2], (Fill{1, 4, 102, 2}));
    EXPECT_EQ(book.best_ask(), (LevelQty{102, 3}));
}

TEST(OrderBook, CrossingLimitRestsRemainder) {
    auto book = make_book();
    book.add_limit(1, Side::Sell, 100, 3);
    const auto fills = copy(book.add_limit(2, Side::Buy, 101, 10));
    ASSERT_EQ(fills.size(), 1U);
    EXPECT_FALSE(book.best_ask());
    EXPECT_EQ(book.best_bid(), (LevelQty{101, 7}));
    EXPECT_TRUE(book.contains(2));
    EXPECT_FALSE(book.contains(1));
}

TEST(OrderBook, MarketOrderRemainderIsDropped) {
    auto book = make_book();
    book.add_limit(1, Side::Buy, 100, 4);
    const auto fills = copy(book.market(2, Side::Sell, 10));
    ASSERT_EQ(fills.size(), 1U);
    EXPECT_EQ(fills[0].qty, 4);
    EXPECT_EQ(book.order_count(), 0U);
    EXPECT_FALSE(book.best_bid());
}

TEST(OrderBook, CancelRemovesOrderAndUpdatesBest) {
    auto book = make_book();
    book.add_limit(1, Side::Buy, 100, 5);
    book.add_limit(2, Side::Buy, 99, 5);
    EXPECT_TRUE(book.cancel(1));
    EXPECT_EQ(book.best_bid(), (LevelQty{99, 5}));
    EXPECT_FALSE(book.cancel(1));
    EXPECT_TRUE(book.cancel(2));
    EXPECT_FALSE(book.best_bid());
}

TEST(OrderBook, CancelInMiddleOfQueueKeepsOthers) {
    auto book = make_book();
    book.add_limit(1, Side::Sell, 100, 1);
    book.add_limit(2, Side::Sell, 100, 2);
    book.add_limit(3, Side::Sell, 100, 3);
    book.cancel(2);
    const auto fills = copy(book.market(4, Side::Buy, 4));
    ASSERT_EQ(fills.size(), 2U);
    EXPECT_EQ(fills[0].maker_id, 1U);
    EXPECT_EQ(fills[1].maker_id, 3U);
}

TEST(OrderBook, ModifyDownKeepsPriority) {
    auto book = make_book();
    book.add_limit(1, Side::Sell, 100, 10);
    book.add_limit(2, Side::Sell, 100, 10);
    EXPECT_TRUE(book.modify(1, 100, 4).empty());
    EXPECT_EQ(book.volume_at(Side::Sell, 100), 14);
    const auto fills = copy(book.market(3, Side::Buy, 1));
    EXPECT_EQ(fills[0].maker_id, 1U);
}

TEST(OrderBook, ModifyUpLosesPriority) {
    auto book = make_book();
    book.add_limit(1, Side::Sell, 100, 5);
    book.add_limit(2, Side::Sell, 100, 5);
    book.modify(1, 100, 8);
    const auto fills = copy(book.market(3, Side::Buy, 1));
    EXPECT_EQ(fills[0].maker_id, 2U);
    EXPECT_EQ(book.volume_at(Side::Sell, 100), 12);
}

TEST(OrderBook, ModifyPriceLosesPriorityAndCanCross) {
    auto book = make_book();
    book.add_limit(1, Side::Sell, 105, 5);
    book.add_limit(2, Side::Buy, 100, 5);
    const auto fills = copy(book.modify(2, 105, 8));
    ASSERT_EQ(fills.size(), 1U);
    EXPECT_EQ(fills[0], (Fill{1, 2, 105, 5}));
    EXPECT_EQ(book.best_bid(), (LevelQty{105, 3}));
}

TEST(OrderBook, ModifyUnknownThrows) {
    auto book = make_book();
    EXPECT_THROW(book.modify(9, 100, 1), std::out_of_range);
}

TEST(OrderBook, RejectsBadInput) {
    auto book = make_book();
    book.add_limit(1, Side::Buy, 100, 1);
    EXPECT_THROW(book.add_limit(1, Side::Buy, 99, 1), std::invalid_argument);
    EXPECT_THROW(book.add_limit(2, Side::Buy, 99, 0), std::invalid_argument);
    EXPECT_THROW(book.add_limit(2, Side::Buy, 5000, 1), std::out_of_range);
    EXPECT_THROW(book.add_limit(2, Side::Buy, -1, 1), std::out_of_range);
    EXPECT_THROW(book.market(3, Side::Buy, -2), std::invalid_argument);
    EXPECT_THROW(OrderBook(0, 0), std::invalid_argument);
}

TEST(OrderBook, DepthListsLevelsFromTheTouch) {
    auto book = make_book();
    book.add_limit(1, Side::Buy, 100, 1);
    book.add_limit(2, Side::Buy, 100, 2);
    book.add_limit(3, Side::Buy, 98, 4);
    book.add_limit(4, Side::Buy, 95, 8);
    book.add_limit(5, Side::Sell, 101, 1);
    book.add_limit(6, Side::Sell, 103, 2);
    const std::vector<LevelQty> bids{{100, 3}, {98, 4}};
    EXPECT_EQ(book.depth(Side::Buy, 2), bids);
    EXPECT_EQ(book.depth(Side::Buy, 10).size(), 3U);
    const std::vector<LevelQty> asks{{101, 1}, {103, 2}};
    EXPECT_EQ(book.depth(Side::Sell, 5), asks);
}

TEST(OrderBook, BestSkipsEmptyLevelsAfterSweep) {
    auto book = make_book();
    book.add_limit(1, Side::Sell, 100, 1);
    book.add_limit(2, Side::Sell, 500, 1);
    book.market(3, Side::Buy, 1);
    EXPECT_EQ(book.best_ask(), (LevelQty{500, 1}));
    book.market(4, Side::Buy, 1);
    EXPECT_FALSE(book.best_ask());
}

TEST(OrderBook, SlotsAreReusedAndIdsCanReturn) {
    OrderBook book(0, 100, 2);  // small reserve forces the map and pool to grow
    for (OrderId round = 0; round < 50; ++round) {
        for (OrderId i = 0; i < 20; ++i) book.add_limit(i + 1, Side::Buy, 10 + static_cast<Price>(i), 3);
        EXPECT_EQ(book.order_count(), 20U);
        for (OrderId i = 0; i < 20; ++i) EXPECT_TRUE(book.cancel(i + 1));
        EXPECT_EQ(book.order_count(), 0U);
    }
    EXPECT_FALSE(book.best_bid());
}
