#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <utility>
#include <vector>

#include "holdingsalpha/l2_book.hpp"
#include "holdingsalpha/order_book.hpp"
#include "holdingsalpha/queries.hpp"

namespace py = pybind11;
using namespace holdingsalpha;

namespace {

using PairList = std::vector<std::pair<Price, Qty>>;

std::vector<LevelQty> to_levels(const PairList& pairs) {
    std::vector<LevelQty> out;
    out.reserve(pairs.size());
    for (const auto& [price, qty] : pairs) out.push_back({price, qty});
    return out;
}

template <class Book>
void bind_queries(py::class_<Book>& cls) {
    cls.def_property_readonly("best_bid", &Book::best_bid)
        .def_property_readonly("best_ask", &Book::best_ask)
        .def("top_of_book", &Book::top_of_book)
        .def("depth", &Book::depth, py::arg("side"), py::arg("n"))
        .def("volume_at", &Book::volume_at, py::arg("side"), py::arg("price"))
        .def_property_readonly("spread", [](const Book& b) { return spread(b.top_of_book()); })
        .def_property_readonly("mid", [](const Book& b) { return mid(b.top_of_book()); })
        .def_property_readonly("microprice", [](const Book& b) { return microprice(b.top_of_book()); });
}

}  // namespace

PYBIND11_MODULE(holdingsalpha_book, m) {
    m.doc() = "Limit order book and level 2 book";

    py::enum_<Side>(m, "Side").value("BUY", Side::Buy).value("SELL", Side::Sell);
    py::enum_<ApplyResult>(m, "ApplyResult")
        .value("APPLIED", ApplyResult::Applied)
        .value("STALE", ApplyResult::Stale)
        .value("GAP", ApplyResult::Gap)
        .value("NEEDS_RESYNC", ApplyResult::NeedsResync);

    py::class_<Fill>(m, "Fill")
        .def_readonly("maker_id", &Fill::maker_id)
        .def_readonly("taker_id", &Fill::taker_id)
        .def_readonly("price", &Fill::price)
        .def_readonly("qty", &Fill::qty)
        .def("__eq__", [](const Fill& a, const Fill& b) { return a == b; })
        .def("__repr__", [](const Fill& f) {
            return "Fill(maker_id=" + std::to_string(f.maker_id) + ", taker_id=" + std::to_string(f.taker_id) +
                   ", price=" + std::to_string(f.price) + ", qty=" + std::to_string(f.qty) + ")";
        });

    py::class_<LevelQty>(m, "LevelQty")
        .def(py::init<Price, Qty>(), py::arg("price"), py::arg("qty"))
        .def_readonly("price", &LevelQty::price)
        .def_readonly("qty", &LevelQty::qty)
        .def("__eq__", [](const LevelQty& a, const LevelQty& b) { return a == b; })
        .def("__repr__", [](const LevelQty& l) {
            return "LevelQty(price=" + std::to_string(l.price) + ", qty=" + std::to_string(l.qty) + ")";
        });

    py::class_<TopOfBook>(m, "TopOfBook")
        .def(py::init<>())
        .def_readonly("bid", &TopOfBook::bid)
        .def_readonly("ask", &TopOfBook::ask)
        .def("__eq__", [](const TopOfBook& a, const TopOfBook& b) { return a == b; });

    m.def("order_flow_imbalance", &order_flow_imbalance, py::arg("prev"), py::arg("curr"),
          "Order flow imbalance at the best quotes between two book states.");

    py::class_<OrderBook> ob(m, "OrderBook");
    ob.def(py::init<Price, std::size_t, std::size_t>(), py::arg("base_price"), py::arg("num_levels"),
           py::arg("reserve_orders") = 1024)
        .def("add_limit", &OrderBook::add_limit, py::arg("order_id"), py::arg("side"), py::arg("price"),
             py::arg("qty"))
        .def("market", &OrderBook::market, py::arg("order_id"), py::arg("side"), py::arg("qty"))
        .def("cancel", &OrderBook::cancel, py::arg("order_id"))
        .def("modify", &OrderBook::modify, py::arg("order_id"), py::arg("new_price"), py::arg("new_qty"))
        .def("__contains__", &OrderBook::contains)
        .def("__len__", &OrderBook::order_count);
    bind_queries(ob);

    py::class_<L2Book> l2(m, "L2Book");
    l2.def(py::init<>())
        .def(
            "apply_snapshot",
            [](L2Book& b, Sequence seq, const PairList& bids, const PairList& asks) {
                b.apply_snapshot(seq, to_levels(bids), to_levels(asks));
            },
            py::arg("seq"), py::arg("bids"), py::arg("asks"))
        .def(
            "apply_delta",
            [](L2Book& b, Sequence seq, const PairList& bids, const PairList& asks) {
                return b.apply_delta(seq, to_levels(bids), to_levels(asks));
            },
            py::arg("seq"), py::arg("bids"), py::arg("asks"))
        .def(
            "apply_delta_range",
            [](L2Book& b, Sequence first, Sequence last, const PairList& bids, const PairList& asks) {
                return b.apply_delta(first, last, to_levels(bids), to_levels(asks));
            },
            py::arg("first_seq"), py::arg("last_seq"), py::arg("bids"), py::arg("asks"))
        .def_property_readonly("needs_resync", &L2Book::needs_resync)
        .def("request_resync", &L2Book::request_resync)
        .def_property_readonly("last_sequence", &L2Book::last_sequence)
        .def("level_count", &L2Book::level_count, py::arg("side"));
    bind_queries(l2);
}
