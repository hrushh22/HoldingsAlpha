#pragma once

#include <optional>

#include "holdingsalpha/types.hpp"

namespace holdingsalpha {

inline std::optional<Price> spread(const TopOfBook& top) noexcept {
    if (!top.bid || !top.ask) return std::nullopt;
    return top.ask->price - top.bid->price;
}

inline std::optional<double> mid(const TopOfBook& top) noexcept {
    if (!top.bid || !top.ask) return std::nullopt;
    return 0.5 * (static_cast<double>(top.bid->price) + static_cast<double>(top.ask->price));
}

// Size-weighted mid: leans toward the side with less resting size.
inline std::optional<double> microprice(const TopOfBook& top) noexcept {
    if (!top.bid || !top.ask) return std::nullopt;
    const double bq = static_cast<double>(top.bid->qty);
    const double aq = static_cast<double>(top.ask->qty);
    return (static_cast<double>(top.bid->price) * aq + static_cast<double>(top.ask->price) * bq) /
           (bq + aq);
}

// Order flow imbalance at the best quotes between two book states, following
// Cont, Kukanov and Stoikov. A missing side counts as zero size.
inline Qty order_flow_imbalance(const TopOfBook& prev, const TopOfBook& curr) noexcept {
    Qty flow = 0;
    if (curr.bid && prev.bid) {
        if (curr.bid->price >= prev.bid->price) flow += curr.bid->qty;
        if (curr.bid->price <= prev.bid->price) flow -= prev.bid->qty;
    } else if (curr.bid) {
        flow += curr.bid->qty;
    } else if (prev.bid) {
        flow -= prev.bid->qty;
    }
    if (curr.ask && prev.ask) {
        if (curr.ask->price <= prev.ask->price) flow -= curr.ask->qty;
        if (curr.ask->price >= prev.ask->price) flow += prev.ask->qty;
    } else if (curr.ask) {
        flow -= curr.ask->qty;
    } else if (prev.ask) {
        flow += prev.ask->qty;
    }
    return flow;
}

}  // namespace holdingsalpha
