# holdingsalpha_book

A C++20 limit order book with price-time priority, a level 2 depth book for exchange feeds and Python bindings. It is a standalone subproject of HoldingsAlpha and has no dependencies beyond a C++20 compiler and CMake. GoogleTest, Google Benchmark and pybind11 are fetched from their official GitHub repositories at configure time.

## Build and test

```
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure
```

The options `HOLDINGSALPHA_BUILD_TESTS` and `HOLDINGSALPHA_BUILD_BENCHMARKS` default to ON and `HOLDINGSALPHA_BUILD_BINDINGS` defaults to OFF. If cmake is not installed it can be run through uv with `uvx --from cmake cmake ...`.

Benchmarks and the latency harness:

```
cpp/build/holdingsalpha_bench --benchmark_min_time=0.5s
cpp/build/holdingsalpha_latency
```

Python module (built with scikit-build-core, installable with pip or uv):

```
uv venv cpp/build/venv
uv pip install --python cpp/build/venv/bin/python ./cpp pytest
cpp/build/venv/bin/python -m pytest cpp/python/tests
```

## Design

Prices are integer ticks and quantities are integers, so the book never compares floating point numbers. Each side keeps one contiguous array of levels indexed by the tick offset from a base price. A level holds the head and tail of an intrusive doubly linked list of orders and its total size. The best bid and ask are tracked as indices. When the best level empties the book walks to the next occupied level, so a best price is only recomputed when it has to be.

Orders live in a pool with a free list and link to each other by slot index rather than by pointer, so the pool can grow without invalidating anything. An open addressing hash map from order id to slot supports cancel and modify in constant time. After the pool and the map have reached their working size nothing on the hot path allocates. Passing the expected number of orders to the constructor reserves both up front.

Matching fills at the resting order's price in time order within a level. Reducing the size of an order at the same price keeps its place in the queue. A price change or a size increase cancels the order and enters it again at the back, and it can cross the book like any new order. Market orders are immediate or cancel.

The level 2 book maps price to total size. A snapshot replaces the state and a delta overwrites levels, with zero meaning removal. Each delta carries a first and a last sequence number so the same code handles feeds with one number per message and feeds that send update id ranges. A delta that starts beyond the next expected number marks the book as needing a resync and every later delta is rejected until a snapshot arrives.

A slow reference book built from `std::map` and `std::list` has the same interface. The differential tests replay seeded random streams of limits, markets, cancels and modifies into both books and require identical fills and an identical top of book after every event. Queries cover best quotes, spread, mid, microprice, depth and order flow imbalance between two book states.

## Results

The numbers below will be filled in from a benchmark run on named hardware. Nothing here has been measured on a dedicated machine yet.

| Operation | Fast book msgs/s | Reference msgs/s | Fast p50 / p99 / p99.9 (ns) |
| --- | --- | --- | --- |
| add | to be filled in | to be filled in | to be filled in |
| cancel | to be filled in | to be filled in | to be filled in |
| market | to be filled in | to be filled in | to be filled in |
| mixed stream | to be filled in | to be filled in | to be filled in |

The latency harness reads the clock around every operation, so each sample includes the clock cost and cannot resolve less than the timer tick (about 42 ns on Apple silicon). Throughput is measured in a separate pass without per-operation timers.

Hardware: to be filled in (CPU model, core clock, compiler and version, operating system).
