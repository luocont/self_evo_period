"""国内期货项目内模拟券商账户。

不连接真实期货公司。策略的 R（每单位初始风险对应的收益）按固定人民币
风险预算折算为账户盈亏，并持久化已结束的模拟交易供收益页展示。
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

ACCOUNT_FILE = Path(__file__).resolve().parent / ".paper_account.json"
DEFAULT_INITIAL_CAPITAL = 100_000.0
DEFAULT_RISK_PER_UNIT = 1_000.0
MAX_TRADES = 5_000


class PaperBrokerError(RuntimeError):
    """模拟券商账本损坏或无法持久化。"""


def _positive(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) and number > 0 else default


def _env_positive(name: str, default: float) -> float:
    return _positive(os.environ.get(name), default)


class PaperBroker:
    def __init__(self, path: Path | str = ACCOUNT_FILE, *,
                 initial_capital: float | None = None,
                 risk_per_unit: float | None = None):
        self.path = Path(path)
        self.initial_capital = _positive(
            initial_capital,
            _env_positive("PAPER_INITIAL_CAPITAL", DEFAULT_INITIAL_CAPITAL),
        )
        self.risk_per_unit = _positive(
            risk_per_unit,
            _env_positive("PAPER_RISK_PER_UNIT", DEFAULT_RISK_PER_UNIT),
        )
        self._lock = threading.RLock()

    def _initial_account(self) -> dict:
        return {
            "version": 1,
            "initial_capital": self.initial_capital,
            "risk_per_unit": self.risk_per_unit,
            "trades": [],
        }

    def _load(self) -> dict:
        if not self.path.exists():
            return self._initial_account()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PaperBrokerError(f"模拟券商账本读取失败：{exc}") from exc
        if not isinstance(data, dict) or data.get("version") != 1:
            raise PaperBrokerError("模拟券商账本格式或版本无效")
        data["initial_capital"] = _positive(data.get("initial_capital"), self.initial_capital)
        data["risk_per_unit"] = _positive(data.get("risk_per_unit"), self.risk_per_unit)
        trades = data.get("trades")
        if not isinstance(trades, list):
            raise PaperBrokerError("模拟券商成交记录格式无效")
        data["trades"] = trades[-MAX_TRADES:]
        return data

    def _save(self, data: dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_name(self.path.name + ".tmp")
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temp, self.path)
        except OSError as exc:
            raise PaperBrokerError(f"模拟券商账本写入失败：{exc}") from exc

    def record_episode(self, episode_id: str, *, symbol: str, interval: str,
                       outcome: str, result_r: float, units: float = 1.0,
                       closed_at_ms: int | None = None) -> tuple[dict, bool]:
        """记录一局已结束的模拟交易；同一 episode_id 重复调用不会重复入账。"""
        try:
            result = float(result_r)
        except (TypeError, ValueError, OverflowError) as exc:
            raise PaperBrokerError("模拟交易 R 值无效") from exc
        if not math.isfinite(result):
            raise PaperBrokerError("模拟交易 R 值无效")
        size = _positive(units, 1.0)
        eid = str(episode_id)
        with self._lock:
            data = self._load()
            previous = next((row for row in data["trades"]
                             if str(row.get("episode_id")) == eid), None)
            if previous is not None:
                return dict(previous), False
            risk_budget = float(data["risk_per_unit"])
            record = {
                "episode_id": eid,
                "time": int(closed_at_ms if closed_at_ms is not None else time.time() * 1000),
                "symbol": str(symbol),
                "interval": str(interval),
                "outcome": str(outcome or "已平仓"),
                "result_R": round(result, 6),
                "units": round(size, 6),
                "risk_per_unit": risk_budget,
                "pnl": round(result * size * risk_budget, 2),
            }
            data["trades"].append(record)
            data["trades"] = data["trades"][-MAX_TRADES:]
            self._save(data)
            return dict(record), True

    def summary(self, *, position=None, price: float | None = None, risk: float = 0.0,
                symbol: str = "", interval: str = "") -> dict:
        now_ms = int(time.time() * 1000)
        try:
            with self._lock:
                data = self._load()
        except PaperBrokerError as exc:
            return {
                "ok": False,
                "kind": "paper_broker",
                "title": "模拟券商 · 国内期货模拟盘",
                "error": str(exc),
                "updated_at": now_ms,
            }

        initial = float(data["initial_capital"])
        risk_budget = float(data["risk_per_unit"])
        trades = list(data["trades"])
        closed_realized = sum(float(row.get("pnl") or 0.0) for row in trades)

        active = None
        locked_pnl = 0.0
        unrealized_pnl = 0.0
        if position is not None and price is not None:
            entry = float(getattr(position, "entry", 0.0) or 0.0)
            stop_risk = float(risk or getattr(position, "initial_risk", 0.0) or 0.0)
            units = _positive(getattr(position, "units", 1.0), 1.0)
            half_closed = bool(getattr(position, "half_closed", False))
            side = str(getattr(position, "side", "") or "")
            direction = 1.0 if side == "buy" else -1.0
            leg_r = 0.0
            if entry > 0 and stop_risk > 0 and price is not None:
                leg_r = direction * (float(price) - entry) / stop_risk
            remaining_r = leg_r * (0.5 if half_closed else 1.0) * units
            locked_r = float(getattr(position, "realized_R", 0.0) or 0.0) * units
            locked_pnl = locked_r * risk_budget
            unrealized_pnl = remaining_r * risk_budget
            active = {
                "symbol": symbol or str(getattr(position, "symbol", "") or ""),
                "interval": interval,
                "side": side,
                "units": round(units, 6),
                "entry": entry,
                "price": float(price),
                "half_closed": half_closed,
                "remaining_R": round(remaining_r, 6),
                "locked_R": round(locked_r, 6),
                "locked_pnl": round(locked_pnl, 2),
                "unrealized_pnl": round(unrealized_pnl, 2),
                "total_pnl": round(locked_pnl + unrealized_pnl, 2),
            }

        realized_pnl = closed_realized + locked_pnl
        total_pnl = realized_pnl + unrealized_pnl
        equity = initial + total_pnl
        wins = sum(1 for row in trades if float(row.get("pnl") or 0.0) > 0)
        losses = sum(1 for row in trades if float(row.get("pnl") or 0.0) < 0)
        flats = len(trades) - wins - losses
        return {
            "ok": True,
            "kind": "paper_broker",
            "title": "模拟券商 · 国内期货模拟盘",
            "currency": "CNY",
            "updated_at": now_ms,
            "initial_capital": round(initial, 2),
            "risk_per_unit": round(risk_budget, 2),
            "equity": round(equity, 2),
            "realized_pnl": round(realized_pnl, 2),
            "unrealized_pnl": round(unrealized_pnl, 2),
            "total_pnl": round(total_pnl, 2),
            "return_pct": round(total_pnl / initial * 100.0, 4) if initial else 0.0,
            "trade_count": len(trades),
            "wins": wins,
            "losses": losses,
            "flats": flats,
            "position": active,
            "recent_trades": list(reversed(trades[-30:])),
            "note": (
                f"此账户仅模拟国内期货策略成交，不连接真实期货公司。初始资金 "
                f"¥{initial:,.2f}，每单位交易风险预算 ¥{risk_budget:,.2f}；"
                "成交盈亏按策略 R 与合并批次折算为人民币。"
            ),
        }

    def engine_summary(self, engine) -> dict:
        with engine.lock:
            runner = engine.runner
            state = runner.state if runner is not None else None
            position = (
                state.position
                if state is not None and not runner.done
                else None
            )
            risk = float(state.risk or 0.0) if state is not None else 0.0
            return self.summary(
                position=position,
                price=engine.price,
                risk=risk,
                symbol=engine.symbol,
                interval=engine.interval,
            )


BROKER = PaperBroker()
