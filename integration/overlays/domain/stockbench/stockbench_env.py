"""GEM environment wrapper for StockBench (multi-turn, day-by-day)."""

from __future__ import annotations

import copy
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

import pandas as pd
import yaml

from gem.core import Env


class StockBenchEnv(Env):
    """Multi-turn StockBench GEM environment.

    - `reset()` returns the first trading day observation.
    - Each `step(action)` executes ONE trading day.
    - Episode ends when the date range is exhausted.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        start_date: str = "2025-03-01",
        end_date: str = "2025-07-31",
        symbols: Optional[list[str]] = None,
        llm_profile: str = "openai",
        polygon_api_key: str = "p8pJi9wSqLn_kXKDsSyTVRDpGAO_g9rh",
        finnhub_api_key: str = "d7uue3hr01qp7l70bvegd7uue3hr01qp7l70bvf0",
        seed: int = 0,
        **_,
    ):
        super().__init__()
        self.seed = seed

        self._root = Path(__file__).resolve().parent
        self._ensure_import_path()
        self.config_path = self._resolve_config_path(config_path)
        self._base_config = self._load_config(self.config_path)

        self.default_start_date = start_date
        self.default_end_date = end_date
        self.default_symbols = symbols
        self.default_llm_profile = llm_profile

        self._set_runtime_env(
            polygon_api_key=polygon_api_key,
            finnhub_api_key=finnhub_api_key,
        )

        self._cfg: Optional[dict[str, Any]] = None
        self._datasets = None
        self._slippage = None
        self._episode_days: list[pd.Timestamp] = []
        self._day_ptr = 0
        self._symbols: list[str] = []
        self._run_id = ""
        self._cash = 0.0
        self._initial_cash = 0.0
        self._positions: dict[str, dict[str, float]] = {}
        self._nav_history: list[dict[str, Any]] = []
        self._trades: list[dict[str, Any]] = []
        self._last_open_map: dict[str, float] = {}

    def _ensure_import_path(self) -> None:
        parent = str(self._root)
        if parent not in sys.path:
            sys.path.insert(0, parent)

    def _resolve_config_path(self, config_path: Optional[str]) -> Path:
        if config_path is None:
            return self._root / "config.yaml"
        path = Path(config_path)
        if not path.is_absolute():
            path = self._root / path
        return path

    def _load_config(self, config_path: Path) -> dict[str, Any]:
        if not config_path.exists():
            raise FileNotFoundError(f"StockBench config not found: {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _set_runtime_env(
        self,
        polygon_api_key: str,
        finnhub_api_key: str,
    ) -> None:
        os.environ["POLYGON_API_KEY"] = polygon_api_key
        os.environ["FINNHUB_API_KEY"] = finnhub_api_key

    def _parse_action(self, action: Any) -> dict[str, Any]:
        if isinstance(action, dict):
            return action
        if isinstance(action, str):
            text = action.strip()
            if not text:
                return {}
            if text.startswith("```"):
                text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
                text = re.sub(r"\n?```$", "", text).strip()
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                return {}
        return {}

    def _parse_symbols(self, symbols_value: Any, fallback: list[str]) -> list[str]:
        if symbols_value is None:
            return fallback
        if isinstance(symbols_value, list):
            return [str(s).strip().upper() for s in symbols_value if str(s).strip()]
        if isinstance(symbols_value, str):
            return [s.strip().upper() for s in re.split(r"[\s,]+", symbols_value) if s.strip()]
        return fallback

    def _apply_llm_profile(self, cfg: dict[str, Any], llm_profile: Optional[str]) -> dict[str, Any]:
        out = copy.deepcopy(cfg)
        profiles = out.get("llm_profiles", {}) or {}
        selected = None
        if llm_profile:
            selected = profiles.get(str(llm_profile).lower())
        else:
            selected = profiles.get(self.default_llm_profile)
        if isinstance(selected, dict) and selected:
            out["llm"] = {**(out.get("llm", {}) or {}), **selected}
        out.setdefault("llm", {}).setdefault("provider", "openai")
        return out

    def _build_episode_days(self, start: str, end: str) -> list[pd.Timestamp]:
        from stockbench.core.data_hub import is_trading_day

        days = []
        for d in pd.date_range(start=start, end=end, freq="B"):
            if is_trading_day(d):
                days.append(d)
        return days

    def _get_open_prices(self, date: pd.Timestamp) -> dict[str, float]:
        open_map: dict[str, float] = {}
        for sym in self._symbols:
            bars = self._datasets.get_day_bars(sym, date.strftime("%Y-%m-%d"), date.strftime("%Y-%m-%d"))
            if not bars.empty:
                try:
                    row = bars.loc[bars["date"] == date.date()].iloc[0]
                    open_map[sym] = float(row["open"])
                    continue
                except Exception:
                    pass
            if sym in self._last_open_map:
                open_map[sym] = self._last_open_map[sym]
        return open_map

    def _position_value(self, symbol: str, price: float) -> float:
        pos = self._positions.get(symbol, {"shares": 0.0})
        return float(pos.get("shares", 0.0)) * float(price)

    def _portfolio_value(self, open_map: dict[str, float]) -> float:
        value = self._cash
        for sym in self._symbols:
            px = open_map.get(sym)
            if px is None:
                px = self._last_open_map.get(sym, self._positions.get(sym, {}).get("avg_price", 0.0))
            value += self._position_value(sym, float(px or 0.0))
        return value

    def _parse_daily_decisions(self, action_params: dict[str, Any], open_map: dict[str, float]) -> dict[str, dict[str, Any]]:
        decisions = action_params.get("decisions")
        if not isinstance(decisions, dict):
            decisions = {}
        out: dict[str, dict[str, Any]] = {}
        for sym in self._symbols:
            d = decisions.get(sym, {})
            if not isinstance(d, dict):
                d = {}
            action_name = str(d.get("action", "hold")).lower()
            current_val = self._position_value(sym, open_map.get(sym, 0.0))
            target_cash = d.get("target_cash_amount", current_val)
            try:
                target_cash = float(target_cash)
            except Exception:
                target_cash = current_val
            out[sym] = {"action": action_name, "target_cash_amount": max(0.0, target_cash)}
        return out

    def _execute_one_day(self, date: pd.Timestamp, decisions: dict[str, dict[str, Any]], open_map: dict[str, float]) -> None:
        commission_bps = float((self._cfg.get("backtest", {}) or {}).get("commission_bps", 0.0))
        fill_ratio = float((self._cfg.get("backtest", {}) or {}).get("fill_ratio", 1.0))

        for sym in self._symbols:
            px = open_map.get(sym)
            if px is None or px <= 0:
                continue
            pos = self._positions[sym]
            shares = float(pos.get("shares", 0.0))
            current_val = shares * px
            target_cash = decisions[sym]["target_cash_amount"]
            delta_cash = target_cash - current_val

            if abs(delta_cash) < 1e-8:
                continue

            planned_qty = abs(delta_cash) / px
            filled_qty = round(planned_qty * max(0.0, min(1.0, fill_ratio)), 2)
            if filled_qty <= 0:
                continue

            if delta_cash > 0:
                exec_px = self._slippage.apply_buy(px)
                notional = filled_qty * px
                commission = notional * commission_bps / 10_000.0
                total_cost = notional + commission
                if total_cost > self._cash:
                    max_afford = self._cash / (px * (1.0 + commission_bps / 10_000.0))
                    filled_qty = round(max(0.0, max_afford), 2)
                    if filled_qty <= 0:
                        continue
                    notional = filled_qty * px
                    commission = notional * commission_bps / 10_000.0
                    total_cost = notional + commission
                old_shares = shares
                new_shares = old_shares + filled_qty
                if new_shares > 0:
                    old_cost = float(pos.get("avg_price", 0.0)) * old_shares
                    pos["avg_price"] = (old_cost + exec_px * filled_qty) / new_shares
                pos["shares"] = new_shares
                self._cash -= total_cost
                self._trades.append(
                    {
                        "ts": date,
                        "symbol": sym,
                        "side": "buy",
                        "qty": filled_qty,
                        "exec_price": exec_px,
                        "exec_ref_price": px,
                        "trade_value": notional,
                    }
                )
            else:
                exec_px = self._slippage.apply_sell(px)
                sell_qty = min(filled_qty, max(0.0, shares))
                if sell_qty <= 0:
                    continue
                notional = sell_qty * px
                commission = notional * commission_bps / 10_000.0
                proceeds = notional - commission
                new_shares = shares - sell_qty
                pos["shares"] = new_shares
                if new_shares <= 0:
                    pos["avg_price"] = 0.0
                self._cash += proceeds
                self._trades.append(
                    {
                        "ts": date,
                        "symbol": sym,
                        "side": "sell",
                        "qty": sell_qty,
                        "exec_price": exec_px,
                        "exec_ref_price": px,
                        "trade_value": notional,
                    }
                )

    def _build_day_observation(self, date: pd.Timestamp, open_map: dict[str, float]) -> str:
        positions = []
        for sym in self._symbols:
            pos = self._positions[sym]
            px = open_map.get(sym, self._last_open_map.get(sym, 0.0))
            positions.append(
                {
                    "symbol": sym,
                    "open": round(float(px or 0.0), 4),
                    "shares": round(float(pos.get("shares", 0.0)), 2),
                    "current_position_value": round(self._position_value(sym, float(px or 0.0)), 4),
                }
            )
        payload = {
            "date": date.strftime("%Y-%m-%d"),
            "cash": round(self._cash, 4),
            "positions": positions,
            "action_format": {
                "decisions": {
                    "AAPL": {"action": "hold|increase|decrease|close", "target_cash_amount": 10000.0}
                }
            },
        }
        return (
            "StockBench daily decision step.\n"
            "Return ONLY JSON with per-symbol daily target position decisions.\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        )

    def _final_summary(self) -> tuple[str, float, dict[str, Any]]:
        from stockbench.backtest.metrics import evaluate

        nav_df = pd.DataFrame(self._nav_history)
        nav_series = pd.Series(dtype=float, name="nav")
        if not nav_df.empty:
            nav_series = nav_df.set_index("date")["nav"].astype(float)
        trades_df = pd.DataFrame(self._trades)
        metrics = evaluate(nav_series, trades_df)
        reward = float(metrics.get("cum_return", 0.0) or 0.0)
        summary = (
            "Backtest completed.\n"
            f"run_id: {self._run_id}\n"
            f"period: {self._episode_days[0].strftime('%Y-%m-%d')} -> {self._episode_days[-1].strftime('%Y-%m-%d')}\n"
            f"symbols: {len(self._symbols)}\n"
            f"cum_return: {metrics.get('cum_return', 0.0)}\n"
            f"sortino: {metrics.get('sortino', 0.0)}\n"
            f"max_drawdown: {metrics.get('max_drawdown', 0.0)}"
        )
        return summary, reward, metrics

    def __len__(self) -> int:
        return 1

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)

        from stockbench.backtest.datasets import Datasets
        from stockbench.backtest.slippage import Slippage
        from stockbench.core.data_hub import set_data_mode

        cfg = self._apply_llm_profile(self._base_config, self.default_llm_profile)
        cfg.setdefault("backtest", {})["timespan"] = "day"
        set_data_mode(str((cfg.get("data", {}) or {}).get("mode", "auto")))

        self._cfg = cfg
        self._datasets = Datasets(cfg)
        self._slippage = Slippage.from_cfg(cfg)
        self._symbols = self.default_symbols or list(cfg.get("symbols_universe", []))
        self._episode_days = self._build_episode_days(self.default_start_date, self.default_end_date)
        self._day_ptr = 0
        self._run_id = datetime.now().strftime("stockbench_%Y%m%d_%H%M%S")
        self._initial_cash = float((cfg.get("portfolio", {}) or {}).get("total_cash", 100000.0))
        self._cash = self._initial_cash
        self._positions = {sym: {"shares": 0.0, "avg_price": 0.0} for sym in self._symbols}
        self._nav_history = []
        self._trades = []
        self._last_open_map = {}

        if not self._episode_days:
            return "No trading days found in date range.", {"error": "no_trading_days"}

        first_day = self._episode_days[self._day_ptr]
        open_map = self._get_open_prices(first_day)
        self._last_open_map = dict(open_map)
        observation = self._build_day_observation(first_day, open_map)
        info = {
            "task_type": "backtest_daily",
            "run_id": self._run_id,
            "current_date": first_day.strftime("%Y-%m-%d"),
            "start": self.default_start_date,
            "end": self.default_end_date,
            "symbols": self._symbols,
            "remaining_days": len(self._episode_days),
        }
        return observation, info

    def step(self, action: Any) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._cfg is None or not self._episode_days:
            return "No active episode. Call reset() first.", 0.0, True, True, {"error": "no_active_episode"}
        if self._day_ptr >= len(self._episode_days):
            return "Episode already completed.", 0.0, True, True, {"error": "episode_completed"}

        action_params = self._parse_action(action)
        date = self._episode_days[self._day_ptr]
        open_map = self._get_open_prices(date)
        if open_map:
            self._last_open_map = dict(open_map)

        decisions = self._parse_daily_decisions(action_params, open_map)
        prev_nav = self._nav_history[-1]["nav"] if self._nav_history else 1.0
        self._execute_one_day(date, decisions, open_map)
        equity = self._portfolio_value(open_map)
        nav = equity / self._initial_cash if self._initial_cash > 0 else 1.0
        self._nav_history.append({"date": date, "nav": nav})
        reward = float(nav - prev_nav)

        self._day_ptr += 1
        done = self._day_ptr >= len(self._episode_days)
        if done:
            observation, final_reward, metrics = self._final_summary()
            info = {
                "task_type": "backtest_daily",
                "run_id": self._run_id,
                "current_date": date.strftime("%Y-%m-%d"),
                "final_nav": nav,
                "step_reward": reward,
                "metrics": metrics,
                "trading_days": len(self._episode_days),
            }
            return observation, final_reward, True, False, info

        next_date = self._episode_days[self._day_ptr]
        next_open = self._get_open_prices(next_date)
        if next_open:
            self._last_open_map = dict(next_open)
        observation = self._build_day_observation(next_date, next_open)
        info = {
            "task_type": "backtest_daily",
            "run_id": self._run_id,
            "current_date": date.strftime("%Y-%m-%d"),
            "next_date": next_date.strftime("%Y-%m-%d"),
            "step_nav": nav,
            "step_reward": reward,
            "remaining_days": len(self._episode_days) - self._day_ptr,
        }
        return observation, reward, False, False, info
