from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from holdingsalpha.evaluation.ledger import TrialLedger


def test_append_and_count(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "sub" / "ledger.csv")
    assert ledger.n_trials() == 0
    stamp = datetime(2025, 1, 2, tzinfo=UTC)
    first = ledger.record("ridge", {"alpha": 1.0}, "2010-2015", {"sharpe": 0.4}, timestamp=stamp)
    second = ledger.record("gbm", {"depth": 3, "lr": 0.1}, "2010-2015", {"sharpe": 0.8})
    assert (first, second) == (1, 2)
    assert ledger.n_trials() == 2
    assert ledger.n_trials("ridge") == 1
    table = ledger.read()
    assert table["model"].to_list() == ["ridge", "gbm"]
    assert table["timestamp"][0] == stamp.isoformat()
    assert table["params"][1] == '{"depth": 3, "lr": 0.1}'


def test_header_written_once_and_persists(tmp_path: Path) -> None:
    path = tmp_path / "l.csv"
    TrialLedger(path).record("a", {}, "w", {"sharpe": 1.0})
    TrialLedger(path).record("b", {}, "w", {"sharpe": 2.0})
    lines = path.read_text().splitlines()
    assert lines[0].startswith("trial_id,model")
    assert len(lines) == 3


def test_sharpe_variance(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "l.csv")
    values = [0.1, 0.5, -0.2, 0.9]
    for v in values:
        ledger.record("m", {}, "w", {"sharpe": v})
    ledger.record("m", {}, "w", {"ic": 0.1})
    assert ledger.n_trials() == 5
    assert ledger.sharpe_variance() == pytest.approx(float(np.var(values, ddof=1)))
    assert np.isnan(TrialLedger(tmp_path / "empty.csv").sharpe_variance())
