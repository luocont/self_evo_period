import threading
from types import SimpleNamespace

from sim.engine import Episode
from web import live
from web import paper_broker as PAPER


def test_new_account_starts_with_configured_capital(tmp_path):
    broker = PAPER.PaperBroker(tmp_path / "account.json",
                               initial_capital=100_000, risk_per_unit=1_000)
    result = broker.summary()
    assert result["ok"] is True
    assert result["kind"] == "paper_broker"
    assert result["initial_capital"] == 100_000.0
    assert result["equity"] == 100_000.0
    assert result["total_pnl"] == 0.0
    assert result["trade_count"] == 0
    assert result["position"] is None


def test_closed_trades_persist_and_are_idempotent(tmp_path):
    path = tmp_path / "account.json"
    broker = PAPER.PaperBroker(path, initial_capital=100_000, risk_per_unit=1_000)
    first, inserted = broker.record_episode(
        "ep-1", symbol="RB0", interval="15m", outcome="止盈",
        result_r=1.5, units=2, closed_at_ms=1_700_000_000_000,
    )
    duplicate, inserted_again = broker.record_episode(
        "ep-1", symbol="RB0", interval="15m", outcome="止盈",
        result_r=99, units=2, closed_at_ms=1_700_000_000_001,
    )
    assert inserted is True and inserted_again is False
    assert first == duplicate
    assert first["pnl"] == 3_000.0

    broker.record_episode(
        "ep-2", symbol="RB0", interval="15m", outcome="止损",
        result_r=-1.0, units=1, closed_at_ms=1_700_000_000_100,
    )
    reloaded = PAPER.PaperBroker(path).summary()
    assert reloaded["trade_count"] == 2
    assert reloaded["realized_pnl"] == 2_000.0
    assert reloaded["total_pnl"] == 2_000.0
    assert reloaded["equity"] == 102_000.0
    assert reloaded["return_pct"] == 2.0
    assert reloaded["wins"] == 1
    assert reloaded["losses"] == 1
    assert [row["episode_id"] for row in reloaded["recent_trades"]] == ["ep-2", "ep-1"]


def test_active_position_reports_locked_and_floating_pnl(tmp_path):
    broker = PAPER.PaperBroker(tmp_path / "account.json",
                               initial_capital=100_000, risk_per_unit=1_000)
    position = SimpleNamespace(
        side="buy", entry=100.0, sl=90.0, initial_risk=10.0,
        half_closed=True, realized_R=0.75, units=2.0,
    )
    result = broker.summary(
        position=position, price=105.0, risk=10.0,
        symbol="RB0", interval="15m",
    )
    # 已平半仓锁定 0.75R × 2 批；剩余半仓浮盈 0.5R × 半仓 × 2 批。
    assert result["realized_pnl"] == 1_500.0
    assert result["unrealized_pnl"] == 500.0
    assert result["total_pnl"] == 2_000.0
    assert result["equity"] == 102_000.0
    assert result["position"]["remaining_R"] == 0.5
    assert result["position"]["total_pnl"] == 2_000.0


def test_engine_summary_uses_live_position_and_price(tmp_path):
    broker = PAPER.PaperBroker(tmp_path / "account.json",
                               initial_capital=100_000, risk_per_unit=1_000)
    position = SimpleNamespace(
        side="sell", entry=3000.0, sl=3010.0, initial_risk=10.0,
        half_closed=False, realized_R=0.0, units=1.0,
    )
    state = SimpleNamespace(position=position, risk=10.0)
    runner = SimpleNamespace(done=False, state=state)
    fake_engine = SimpleNamespace(
        lock=threading.RLock(), runner=runner, price=2990.0,
        symbol="RB0", interval="15m",
    )
    result = broker.engine_summary(fake_engine)
    assert result["unrealized_pnl"] == 1_000.0
    assert result["position"]["side"] == "sell"
    assert result["position"]["entry"] == 3000.0


def test_corrupt_account_is_reported_not_reset(tmp_path):
    path = tmp_path / "account.json"
    path.write_text("{broken", encoding="utf-8")
    result = PAPER.PaperBroker(path).summary()
    assert result["ok"] is False
    assert "读取失败" in result["error"]
    assert path.read_text(encoding="utf-8") == "{broken"


def test_live_finalize_records_closed_cn_trade_once(tmp_path, monkeypatch):
    broker = PAPER.PaperBroker(tmp_path / "account.json",
                               initial_capital=100_000, risk_per_unit=1_000)
    monkeypatch.setattr(PAPER, "BROKER", broker)
    monkeypatch.setattr(live, "LIVE_EP_DIR", tmp_path / "episodes")
    monkeypatch.setattr(live, "LIVE_CARDS_DIR", tmp_path / "cards")
    monkeypatch.setattr(live.CARDS, "extract_cards_from_episode", lambda *args: [])
    engine = live.LiveEngine("RB0", "15m", source="cn_futures",
                             settings_path=None, heat_cache=None)
    episode = Episode(
        episode_id="live_9001", start_index=0, real_time_start=1_700_000_000,
        cycle="趋势", upper=3100, lower=2900, atr=10,
    )
    episode.outcome = "止盈"
    episode.result_R = 1.5
    position = SimpleNamespace(units=2.0)
    runner = SimpleNamespace(
        ep=episode,
        state=SimpleNamespace(position=position),
        active=True,
        done=True,
    )
    engine._finalize(runner)
    engine._finalize(runner)
    account = broker.summary()
    assert account["trade_count"] == 1
    assert account["realized_pnl"] == 3_000.0
