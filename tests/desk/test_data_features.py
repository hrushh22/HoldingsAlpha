import io
import zipfile
from pathlib import Path

import numpy as np

from holdingsalpha.desk import features
from holdingsalpha.desk.data import BAR_MS, Panel, load_symbol

from .conftest import make_panel


def _zip(path: Path, name: str, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, text)
    path.write_bytes(buf.getvalue())


def _write_symbol(root: Path, sym: str, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    head = "open_time,open,high,low,close,volume,close_time,quote_volume,trades,taker_buy_base,taker_buy_quote,ignore\n"
    rows = [
        f"{(10_000 + i) * BAR_MS},{px[i]},{px[i]},{px[i]},{px[i]},1,{(10_000 + i + 1) * BAR_MS - 1},1e8,1,1,1,0"
        for i in range(n)
    ]
    _zip(root / f"futures/um/monthly/klines/{sym}/8h/{sym}-8h-2024-01.zip", "k.csv", head + "\n".join(rows))
    frows = [f"{(10_000 + i) * BAR_MS + 5},8,0.0001" for i in range(n)]
    _zip(
        root / f"futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-2024-01.zip",
        "f.csv",
        "calc_time,funding_interval_hours,last_funding_rate\n" + "\n".join(frows),
    )


def test_panel_from_zips(tmp_path: Path) -> None:
    _write_symbol(tmp_path, "BTCUSDT", 40, 0)
    _write_symbol(tmp_path, "ETHUSDT", 30, 1)
    df = load_symbol(tmp_path, "BTCUSDT")
    assert df.height == 40 and abs(df["funding"][0] - 0.0001) < 1e-12
    p = Panel(tmp_path, ["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    assert p.symbols == ["BTCUSDT", "ETHUSDT"]
    assert p.close.shape == (40, 2)
    assert np.isnan(p.close[35, 1])
    assert len(p) == 40


def test_features_shape_and_finite() -> None:
    p = make_panel()
    f = features.build(p)
    assert f.shape == (len(p), 4, len(features.NAMES))
    assert np.isfinite(f).all()
    assert (features.vol_forecast(p)[30:] >= 1e-4).all()


def test_features_causal() -> None:
    p = make_panel()
    t = 100
    f0 = features.build(p)
    v0 = features.vol_forecast(p)
    q = make_panel()
    q.close[t + 1 :] *= 7.0
    q.funding[t + 1 :] = 0.5
    q.qv[t + 1 :] = 1.0
    q.ret = np.vstack([np.full((1, 4), np.nan), q.close[1:] / q.close[:-1] - 1])
    f1 = features.build(q)
    v1 = features.vol_forecast(q)
    assert np.allclose(f0[: t + 1], f1[: t + 1])
    assert np.allclose(v0[: t + 1], v1[: t + 1], equal_nan=True)
