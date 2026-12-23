#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "holdingsalpha/l2_book.hpp"

using namespace holdingsalpha;
using Levels = std::vector<LevelQty>;

namespace {

L2Book seeded() {
    L2Book book;
    book.apply_snapshot(100, {{99, 5}, {98, 7}}, {{101, 4}, {102, 6}});
    return book;
}

}  // namespace

TEST(L2Book, StartsWaitingForSnapshot) {
    L2Book book;
    EXPECT_TRUE(book.needs_resync());
    EXPECT_EQ(book.apply_delta(1, {}, {}), ApplyResult::NeedsResync);
}

TEST(L2Book, SnapshotSetsState) {
    const auto book = seeded();
    EXPECT_FALSE(book.needs_resync());
    EXPECT_EQ(book.last_sequence(), 100U);
    EXPECT_EQ(book.best_bid(), (LevelQty{99, 5}));
    EXPECT_EQ(book.best_ask(), (LevelQty{101, 4}));
    EXPECT_EQ(book.depth(Side::Buy, 5), (Levels{{99, 5}, {98, 7}}));
    EXPECT_EQ(book.depth(Side::Sell, 1), (Levels{{101, 4}}));
}

TEST(L2Book, DeltaReplacesAddsAndRemovesLevels) {
    auto book = seeded();
    EXPECT_EQ(book.apply_delta(101, {{99, 9}, {97, 1}}, {{101, 0}}), ApplyResult::Applied);
    EXPECT_EQ(book.volume_at(Side::Buy, 99), 9);
    EXPECT_EQ(book.volume_at(Side::Buy, 97), 1);
    EXPECT_EQ(book.best_ask(), (LevelQty{102, 6}));
    EXPECT_EQ(book.last_sequence(), 101U);
}

TEST(L2Book, StaleDeltaIsIgnored) {
    auto book = seeded();
    EXPECT_EQ(book.apply_delta(100, {{99, 1}}, {}), ApplyResult::Stale);
    EXPECT_EQ(book.volume_at(Side::Buy, 99), 5);
    EXPECT_FALSE(book.needs_resync());
}

TEST(L2Book, GapFlagsResyncUntilNextSnapshot) {
    auto book = seeded();
    EXPECT_EQ(book.apply_delta(103, {{99, 1}}, {}), ApplyResult::Gap);
    EXPECT_TRUE(book.needs_resync());
    EXPECT_EQ(book.volume_at(Side::Buy, 99), 5);
    EXPECT_EQ(book.apply_delta(101, {{99, 1}}, {}), ApplyResult::NeedsResync);
    book.apply_snapshot(200, {{50, 1}}, {{60, 1}});
    EXPECT_FALSE(book.needs_resync());
    EXPECT_EQ(book.apply_delta(201, {}, {{60, 3}}), ApplyResult::Applied);
    EXPECT_EQ(book.best_ask(), (LevelQty{60, 3}));
}

TEST(L2Book, RangedDeltaMayOverlapTheBook) {
    auto book = seeded();
    EXPECT_EQ(book.apply_delta(95, 105, {{99, 2}}, {}), ApplyResult::Applied);
    EXPECT_EQ(book.last_sequence(), 105U);
    EXPECT_EQ(book.apply_delta(107, 108, {}, {}), ApplyResult::Gap);
}

TEST(L2Book, ManualResyncRequest) {
    auto book = seeded();
    book.request_resync();
    EXPECT_EQ(book.apply_delta(101, {}, {}), ApplyResult::NeedsResync);
}

TEST(L2Book, RejectsNegativeQuantityAndBadRange) {
    auto book = seeded();
    EXPECT_THROW(book.apply_delta(101, {{99, -1}}, {}), std::invalid_argument);
    EXPECT_THROW(book.apply_delta(105, 101, {}, {}), std::invalid_argument);
    EXPECT_THROW(book.apply_snapshot(1, {{1, -1}}, {}), std::invalid_argument);
}

TEST(L2Book, SnapshotDropsZeroSizeLevels) {
    L2Book book;
    book.apply_snapshot(1, {{10, 0}, {9, 2}}, {});
    EXPECT_EQ(book.level_count(Side::Buy), 1U);
}
