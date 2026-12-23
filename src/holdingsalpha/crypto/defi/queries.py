"""SQL text for the public BigQuery Ethereum logs table.

Nothing here runs a query. Always do a dry run first (the bq command line
tool with the --dry_run flag or the dry run option of the client library) and
compare the reported bytes with estimate_scanned_bytes before executing. The
public tables are free to read but a monthly scan quota applies.
"""

from __future__ import annotations

import re
from datetime import date

from holdingsalpha.crypto.defi.events import BURN_TOPIC, COLLECT_TOPIC, MINT_TOPIC, SWAP_TOPIC

LOGS_TABLE = "`bigquery-public-data.crypto_ethereum.logs`"
POOL_TOPICS = (SWAP_TOPIC, MINT_TOPIC, BURN_TOPIC, COLLECT_TOPIC)

# Planning figure only. Replace it with the number a dry run reports.
ASSUMED_BYTES_PER_DAY = 3.0e9
DEFAULT_WARN_BYTES = 200 * 2**30

_ADDRESS = re.compile(r"^0x[0-9a-fA-F]{40}$")
_TOPIC = re.compile(r"^0x[0-9a-f]{64}$")

LOGS_QUERY_TEMPLATE = """SELECT
  block_timestamp,
  block_number,
  transaction_hash,
  log_index,
  address,
  topics,
  data
FROM {table}
WHERE block_timestamp >= TIMESTAMP('{start}')
  AND block_timestamp < TIMESTAMP('{end}')
  AND address = '{address}'
  AND topics[SAFE_OFFSET(0)] IN ({topics}){extra}
ORDER BY block_number, log_index"""


def build_logs_query(
    address: str,
    topic0s: tuple[str, ...],
    start: date,
    end: date,
    block_range: tuple[int, int] | None = None,
    extra_conditions: tuple[str, ...] = (),
) -> str:
    """Build a logs query for one contract with a partition filter.

    The dates bound block_timestamp (end exclusive) which prunes partitions.
    The optional block range narrows the result but does not reduce the scan.
    Address and topics are validated and the extra conditions must be trusted
    SQL fragments written by the caller.
    """
    if not _ADDRESS.match(address):
        raise ValueError("address must be a 0x prefixed 20 byte hex string")
    if any(not _TOPIC.match(t) for t in topic0s) or not topic0s:
        raise ValueError("topics must be lower case 0x prefixed 32 byte hex strings")
    if end <= start:
        raise ValueError("end must be after start")
    extra = ""
    if block_range is not None:
        lo, hi = int(block_range[0]), int(block_range[1])
        extra += f"\n  AND block_number BETWEEN {lo} AND {hi}"
    for cond in extra_conditions:
        extra += f"\n  AND ({cond})"
    return LOGS_QUERY_TEMPLATE.format(
        table=LOGS_TABLE,
        start=start.isoformat(),
        end=end.isoformat(),
        address=address.lower(),
        topics=", ".join(f"'{t}'" for t in topic0s),
        extra=extra,
    )


def build_pool_events_query(
    pool_address: str,
    start: date,
    end: date,
    block_range: tuple[int, int] | None = None,
) -> str:
    """Swap, Mint, Burn and Collect logs of one Uniswap v3 pool."""
    return build_logs_query(pool_address, POOL_TOPICS, start, end, block_range)


def estimate_scanned_bytes(start: date, end: date, bytes_per_day: float = ASSUMED_BYTES_PER_DAY) -> float:
    """Rough bytes a partition filtered logs query will scan."""
    return max((end - start).days, 0) * bytes_per_day


def scan_warning(estimated_bytes: float, threshold_bytes: float = DEFAULT_WARN_BYTES) -> str | None:
    """A warning text when the estimate is above the threshold, else None."""
    if estimated_bytes <= threshold_bytes:
        return None
    gib = estimated_bytes / 2**30
    limit = threshold_bytes / 2**30
    return (
        f"Estimated scan of {gib:.0f} GiB is above the {limit:.0f} GiB threshold. "
        "Shorten the date range and run a dry run before executing."
    )
