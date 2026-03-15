# =============================================================================
# backtest.py — Offline Backtesting Harness
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================
#
# Runs either Strategy 1 (Institutional Scalper) or Strategy 2 (AMD Stop Hunt)
# against a historical M15 OHLCV CSV file without requiring MT5 to be running.
#
# Usage:
#   python backtest.py --strategy 1 --file xauusd_m15.csv
#   python backtest.py --strategy 2 --file xauusd_m15.csv --start 2024-01-01 --end 2024-06-30
#   python backtest.py --strategy 1 --file xauusd_m15.csv --balance 10000 --lot 0.1
#
# CSV format expected (header row required):
#   time,open,high,low,close,tick_volume
#   2024-01-01 00:00:00,2063.45,2064.12,2062.80,2063.90,1234
#
# Output:
#   - Rich console report with equity curve stats
#   - backtest_trades.csv  — full trade log
#   - backtest_equity.csv  — bar-by-bar equity curve
# =============================================================================

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.text import Text

import config
from indicators import Indicators
from strategy   import Strategy
from amd_strategy import AMDStrategy

logging.basicConfig(level=logging.WARNING)   # Suppress info noise during backtest
logger    = logging.getLogger(__name__)
console   = Console()


# =============================================================================
# DATA LOADER
# =============================================================================

def load_csv(path: str) -> pd.DataFrame:
    """
    Loads a standard OHLCV CSV into a DataFrame compatible with the indicator stack.

    Accepts both Unix-timestamp and human-readable datetime in the 'time' column.
    """
    df = pd.read_csv(path)

    # Normalise column names to lowercase
    df.columns = [c.strip().lower() for c in df.columns]

    required = {"open", "high", "low", "close"}
    missing  = required - set(df.columns)
    if missing:
        console.print(f"[red]CSV is missing required columns: {missing}[/]")
        sys.exit(1)

    # Parse time column
    if "time" in df.columns:
        try:
            df["time"] = pd.to_datetime(df["time"], utc=True)
        except Exception:
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df.set_index("time", inplace=True)
    else:
        df.index = pd.date_range(start="2020-01-01", periods=len(df), freq="15min", tz="UTC")
        df.index.name = "time"

    # Ensure tick_volume exists
    if "tick_volume" not in df.columns:
        if "volume" in df.columns:
            df.rename(columns={"volume": "tick_volume"}, inplace=True)
        else:
            df["tick_volume"] = 1000  # Placeholder

    for col in ["open", "high", "low", "close", "tick_volume"]:
        df[col] = df[col].astype(float)

    df.sort_index(inplace=True)
    return df


# =============================================================================
# TRADE SIMULATION ENGINE
# =============================================================================

class SimulatedTrade:
    """Represents a single open simulated position."""

    def __init__(
        self,
        ticket:    int,
        direction: str,
        strategy:  str,
        entry:     float,
        sl:        float,
        tp:        float,
        lot:       float,
        bar_index: int,
        open_time: datetime,
    ):
        self.ticket    = ticket
        self.direction = direction
        self.strategy  = strategy
        self.entry     = entry
        self.sl        = sl
        self.tp        = tp
        self.lot       = lot
        self.bar_index = bar_index
        self.open_time = open_time

        # Ladder step tracking (-1 = none reached yet)
        self.ladder_step = -1


class BacktestEngine:

    # XAUUSD: 1 pip = $0.01; contract size = 100 oz; 1 lot = 100 oz
    # PnL = (exit - entry) * lot * contract_size  (for BUY)
    CONTRACT_SIZE   = 100   # oz per standard lot
    SPREAD_PIPS     = 2     # Fixed spread in pips (0.02 price units for XAUUSD)
    COMMISSION_PER_LOT = 3.50  # USD per lot per side (round trip = 7.00)

    def __init__(
        self,
        strategy_mode: int,
        initial_balance: float,
        lot_size: float,
    ):
        self.strategy_mode   = strategy_mode
        self.initial_balance = initial_balance
        self.lot_size        = lot_size

        self.balance    = initial_balance
        self.equity     = initial_balance
        self.peak_equity = initial_balance

        self.open_trades:  list[SimulatedTrade] = []
        self.closed_trades: list[dict] = []
        self.equity_curve:  list[dict] = []

        self._ticket_counter = 1
        self._daily_pnl:  dict[str, float] = {}   # "YYYY-MM-DD" → float

        # AMD strategy state machine
        self._amd = AMDStrategy()

    # ------------------------------------------------------------------
    # Main backtest runner
    # ------------------------------------------------------------------

    def run(self, df: pd.DataFrame) -> None:
        """
        Iterates bar by bar over the DataFrame.
        Uses a rolling window so indicators always have sufficient lookback.
        """
        min_bars = max(
            config.FIB_LOOKBACK,
            max(config.INST_EMA_PERIODS),
            config.ATR_PERIOD,
            50,
        ) + 5

        total = len(df)
        console.print(f"[cyan]Running backtest on {total} bars…[/]")

        for i in range(min_bars, total):
            window = df.iloc[:i + 1].copy()

            # Build indicator stack
            if self.strategy_mode == 1:
                window = Indicators.build_full_stack(window)
            else:
                window = Indicators.build_amd_stack(window)

            current_bar = window.iloc[-1]
            bar_time    = window.index[-1]
            bar_atr     = float(current_bar.get("ATR", 0))
            bar_high    = float(current_bar["high"])
            bar_low     = float(current_bar["low"])
            bar_close   = float(current_bar["close"])

            # ── Manage open trades (SL/TP hit check + Profit Ladder) ──────────
            self._manage_open_trades(bar_high, bar_low, bar_close, bar_atr)

            # ── Risk check ───────────────────────────────────────────────────
            day_str    = bar_time.strftime("%Y-%m-%d")
            daily_pnl  = self._daily_pnl.get(day_str, 0.0)
            max_loss   = self.balance * (config.MAX_DAILY_LOSS_PCT / 100.0)
            risk_ok    = daily_pnl > -max_loss

            # ── Position limit check ──────────────────────────────────────────
            slots_ok = len(self.open_trades) < config.MAX_ACTIVE_TRADES

            # ── Signal generation ─────────────────────────────────────────────
            if risk_ok and slots_ok and bar_atr > 0:

                if self.strategy_mode == 1:
                    # Use a fake H1 window (downsample M15 to H1)
                    df_h1 = self._make_h1(window)
                    candidates = Strategy.get_candidates(window, df_h1, news_score=0.0)

                    # No ML scoring in backtest (model trained on live data only)
                    # Accept all candidates with a random probability passthrough
                    for c in candidates:
                        if len(self.open_trades) >= config.MAX_ACTIVE_TRADES:
                            break
                        ask = bar_close + (self.SPREAD_PIPS * 0.01)
                        bid = bar_close
                        self._open_trade(c, bar_atr, ask, bid, bar_time)

                elif self.strategy_mode == 2:
                    # Inject bar_time into the AMD state machine
                    # We must patch the strategy's internal state manually
                    signal = self._amd_signal_for_bar(window, bar_time)
                    if signal:
                        ask = bar_close + (self.SPREAD_PIPS * 0.01)
                        bid = bar_close
                        self._open_amd_trade(signal, bar_time, ask, bid)

            # ── Record equity curve ───────────────────────────────────────────
            open_pnl = sum(self._calc_pnl(t, bar_close) for t in self.open_trades)
            self.equity = self.balance + open_pnl
            self.peak_equity = max(self.peak_equity, self.equity)

            self.equity_curve.append({
                "time":        bar_time.isoformat(),
                "balance":     round(self.balance, 2),
                "equity":      round(self.equity, 2),
                "open_trades": len(self.open_trades),
            })

        # Force-close any remaining open trades at last bar close
        for trade in list(self.open_trades):
            self._close_trade(trade, bar_close, "Force-Close (end of data)", bar_time)

    # ------------------------------------------------------------------
    # Trade management
    # ------------------------------------------------------------------

    def _manage_open_trades(
        self,
        bar_high:  float,
        bar_low:   float,
        bar_close: float,
        bar_atr:   float,
    ) -> None:
        """
        Checks each open trade for SL/TP hits (pessimistic: SL checked before TP).
        Then applies the Profit Ladder to update SL on surviving trades.
        """
        for trade in list(self.open_trades):
            if trade.direction == "BUY":
                # SL hit (price touched or crossed below SL)
                if bar_low <= trade.sl:
                    self._close_trade(trade, trade.sl, "SL Hit", None)
                    continue
                # TP hit
                if bar_high >= trade.tp:
                    self._close_trade(trade, trade.tp, "TP Hit", None)
                    continue
            else:  # SELL
                if bar_high >= trade.sl:
                    self._close_trade(trade, trade.sl, "SL Hit", None)
                    continue
                if bar_low <= trade.tp:
                    self._close_trade(trade, trade.tp, "TP Hit", None)
                    continue

            # Apply Profit Ladder to surviving trades
            if bar_atr > 0:
                self._apply_ladder(trade, bar_close, bar_atr)

    def _apply_ladder(self, trade: SimulatedTrade, price: float, atr: float) -> None:
        """Mirrors the live Profit Ladder logic for the backtest simulation."""
        entry  = trade.entry
        step   = trade.ladder_step

        if trade.direction == "BUY":
            profit_atr = (price - entry) / atr
        else:
            profit_atr = (entry - price) / atr

        def move_sl(new_sl: float) -> None:
            if trade.direction == "BUY" and new_sl > trade.sl:
                trade.sl = round(new_sl, 2)
            elif trade.direction == "SELL" and new_sl < trade.sl:
                trade.sl = round(new_sl, 2)

        if step < 0 and profit_atr >= config.LADDER_STEP0_TRIGGER:
            move_sl(entry)
            trade.ladder_step = 0
        elif step < 1 and profit_atr >= config.LADDER_STEP1_TRIGGER:
            move_sl(entry)
            trade.ladder_step = 1
        elif step < 2 and profit_atr >= config.LADDER_STEP2_TRIGGER:
            lock = config.LADDER_STEP2_LOCK * atr
            move_sl(entry + lock if trade.direction == "BUY" else entry - lock)
            trade.ladder_step = 2
        elif step < 3 and profit_atr >= config.LADDER_STEP3_TRIGGER:
            lock = config.LADDER_STEP3_LOCK * atr
            move_sl(entry + lock if trade.direction == "BUY" else entry - lock)
            trade.ladder_step = 3
        elif profit_atr >= config.LADDER_STEP4_TRIGGER:
            trail = config.LADDER_TRAIL_DIST * atr
            move_sl(price - trail if trade.direction == "BUY" else price + trail)
            trade.ladder_step = 4

    def _open_trade(
        self,
        signal:   dict,
        atr:      float,
        ask:      float,
        bid:      float,
        bar_time: datetime,
    ) -> None:
        direction = signal["direction"]
        sl_mult   = signal.get("sl_atr_mult", config.SL_ATR_MULTIPLIER)
        tp_mult   = signal.get("tp_atr_mult", config.TP_STANDARD)

        if direction == "BUY":
            entry = ask
            sl    = round(entry - atr * sl_mult, 2)
            tp    = round(entry + atr * tp_mult, 2)
        else:
            entry = bid
            sl    = round(entry + atr * sl_mult, 2)
            tp    = round(entry - atr * tp_mult, 2)

        self._register_trade(
            direction = direction,
            strategy  = signal.get("strategy", "Unknown"),
            entry     = entry,
            sl        = sl,
            tp        = tp,
            bar_time  = bar_time,
        )

    def _open_amd_trade(
        self,
        signal:   dict,
        bar_time: datetime,
        ask:      float,
        bid:      float,
    ) -> None:
        direction = signal["direction"]
        entry     = ask if direction == "BUY" else bid

        self._register_trade(
            direction = direction,
            strategy  = "AMD",
            entry     = entry,
            sl        = signal["sl_price"],
            tp        = signal["tp_price"],
            bar_time  = bar_time,
        )

    def _register_trade(
        self,
        direction: str,
        strategy:  str,
        entry:     float,
        sl:        float,
        tp:        float,
        bar_time:  datetime,
    ) -> None:
        commission = self.COMMISSION_PER_LOT * self.lot_size
        self.balance -= commission   # Entry commission

        trade = SimulatedTrade(
            ticket    = self._ticket_counter,
            direction = direction,
            strategy  = strategy,
            entry     = entry,
            sl        = sl,
            tp        = tp,
            lot       = self.lot_size,
            bar_index = 0,
            open_time = bar_time,
        )
        self.open_trades.append(trade)
        self._ticket_counter += 1

    def _close_trade(
        self,
        trade:     SimulatedTrade,
        exit_price: float,
        reason:    str,
        bar_time:  datetime | None,
    ) -> None:
        self.open_trades.remove(trade)

        # Gross PnL
        pnl_raw = self._calc_pnl(trade, exit_price)
        # Exit commission
        commission = self.COMMISSION_PER_LOT * trade.lot
        net_pnl = pnl_raw - commission

        self.balance += net_pnl

        close_time = bar_time or datetime.now(timezone.utc)
        day_str    = close_time.strftime("%Y-%m-%d")
        self._daily_pnl[day_str] = self._daily_pnl.get(day_str, 0.0) + net_pnl

        self.closed_trades.append({
            "ticket":     trade.ticket,
            "direction":  trade.direction,
            "strategy":   trade.strategy,
            "open_time":  trade.open_time.isoformat() if trade.open_time else "",
            "close_time": close_time.isoformat(),
            "entry":      round(trade.entry, 2),
            "exit":       round(exit_price, 2),
            "sl":         round(trade.sl, 2),
            "tp":         round(trade.tp, 2),
            "lot":        trade.lot,
            "pnl_gross":  round(pnl_raw, 2),
            "pnl_net":    round(net_pnl, 2),
            "reason":     reason,
            "ladder_step": trade.ladder_step,
        })

    @staticmethod
    def _calc_pnl(trade: SimulatedTrade, current_price: float) -> float:
        """PnL in USD: price_diff * lots * contract_size."""
        if trade.direction == "BUY":
            diff = current_price - trade.entry
        else:
            diff = trade.entry - current_price
        return diff * trade.lot * BacktestEngine.CONTRACT_SIZE

    # ------------------------------------------------------------------
    # AMD helper: inject bar time into AMD strategy
    # ------------------------------------------------------------------

    def _amd_signal_for_bar(
        self,
        window:   pd.DataFrame,
        bar_time: datetime,
    ) -> dict | None:
        """
        Patches the AMD strategy's internal clock to match bar_time,
        then calls get_signal() normally.
        """
        import unittest.mock as mock

        with mock.patch("amd_strategy.datetime") as mock_dt:
            mock_dt.now.return_value = bar_time
            mock_dt.side_effect = lambda *args, **kwargs: datetime(*args, **kwargs)
            return self._amd.get_signal(window)

    # ------------------------------------------------------------------
    # Downsample M15 → H1 for macro filter
    # ------------------------------------------------------------------

    @staticmethod
    def _make_h1(df_m15: pd.DataFrame) -> pd.DataFrame:
        """Resamples M15 OHLCV data to H1 for the macro trend filter."""
        df = df_m15[["open", "high", "low", "close", "tick_volume"]].resample("1h").agg({
            "open":        "first",
            "high":        "max",
            "low":         "min",
            "close":       "last",
            "tick_volume": "sum",
        }).dropna()

        if len(df) > 5:
            df = Indicators.build_full_stack(df.copy())

        return df


# =============================================================================
# REPORT GENERATOR
# =============================================================================

class BacktestReport:

    def __init__(self, engine: BacktestEngine, strategy_mode: int):
        self.engine        = engine
        self.strategy_mode = strategy_mode

    def print_report(self) -> None:
        trades  = self.engine.closed_trades
        balance = self.engine.balance
        initial = self.engine.initial_balance

        if not trades:
            console.print("[red]No trades executed during the backtest period.[/]")
            return

        df = pd.DataFrame(trades)

        # Core metrics
        total_trades = len(df)
        wins         = df[df["pnl_net"] > 0]
        losses       = df[df["pnl_net"] <= 0]
        win_rate     = len(wins) / total_trades * 100

        total_pnl     = df["pnl_net"].sum()
        avg_win       = wins["pnl_net"].mean() if len(wins) else 0
        avg_loss      = losses["pnl_net"].mean() if len(losses) else 0
        profit_factor = (wins["pnl_net"].sum() / abs(losses["pnl_net"].sum())
                         if len(losses) and losses["pnl_net"].sum() != 0 else float("inf"))

        # Drawdown
        equity_df  = pd.DataFrame(self.engine.equity_curve)
        peak       = equity_df["equity"].cummax()
        drawdown   = (equity_df["equity"] - peak) / peak * 100
        max_dd_pct = abs(drawdown.min())

        # Expectancy
        expectancy = (win_rate / 100 * avg_win) + ((1 - win_rate / 100) * avg_loss)

        # Sharpe (simplified, daily returns)
        equity_df["return"] = equity_df["balance"].pct_change()
        sharpe = (equity_df["return"].mean() / equity_df["return"].std() * (252 ** 0.5)
                  if equity_df["return"].std() > 0 else 0)

        # Best / worst trade
        best_trade  = df["pnl_net"].max()
        worst_trade = df["pnl_net"].min()

        # Strategy breakdown
        by_strategy = df.groupby("strategy").agg(
            trades  = ("pnl_net", "count"),
            net_pnl = ("pnl_net", "sum"),
            wins    = ("pnl_net", lambda x: (x > 0).sum()),
        )
        by_strategy["win_rate"] = by_strategy["wins"] / by_strategy["trades"] * 100

        # ── Print ──────────────────────────────────────────────────────────
        mode_name = "Institutional Scalper" if self.strategy_mode == 1 else "AMD Stop Hunt"

        console.rule(f"[bold yellow]Backtest Results — {mode_name}[/]")
        console.print()

        # Summary table
        summary = Table(title="Performance Summary", show_header=False, min_width=50)
        summary.add_column("Metric", style="dim")
        summary.add_column("Value",  style="bold")

        def fmt_usd(v):
            color = "green" if v >= 0 else "red"
            return f"[{color}]${v:+,.2f}[/]"

        summary.add_row("Initial Balance",  f"${initial:,.2f}")
        summary.add_row("Final Balance",    f"${balance:,.2f}")
        summary.add_row("Net PnL",          fmt_usd(total_pnl))
        summary.add_row("Return",           f"[{'green' if total_pnl >= 0 else 'red'}]{total_pnl/initial*100:+.2f}%[/]")
        summary.add_row("─" * 20,           "─" * 20)
        summary.add_row("Total Trades",     str(total_trades))
        summary.add_row("Win Rate",         f"[{'green' if win_rate > 50 else 'red'}]{win_rate:.1f}%[/]")
        summary.add_row("Profit Factor",    f"[{'green' if profit_factor > 1 else 'red'}]{profit_factor:.2f}[/]")
        summary.add_row("Expectancy/Trade", fmt_usd(expectancy))
        summary.add_row("─" * 20,           "─" * 20)
        summary.add_row("Avg Win",          fmt_usd(avg_win))
        summary.add_row("Avg Loss",         fmt_usd(avg_loss))
        summary.add_row("Best Trade",       fmt_usd(best_trade))
        summary.add_row("Worst Trade",      fmt_usd(worst_trade))
        summary.add_row("─" * 20,           "─" * 20)
        summary.add_row("Max Drawdown",     f"[red]{max_dd_pct:.2f}%[/]")
        summary.add_row("Sharpe Ratio",     f"[{'green' if sharpe > 1 else 'yellow'}]{sharpe:.2f}[/]")

        console.print(summary)
        console.print()

        # Strategy breakdown
        strat_table = Table(title="Breakdown by Sub-Strategy")
        strat_table.add_column("Strategy",  style="cyan")
        strat_table.add_column("Trades",    justify="right")
        strat_table.add_column("Net PnL",   justify="right")
        strat_table.add_column("Win Rate",  justify="right")

        for strat, row in by_strategy.iterrows():
            strat_table.add_row(
                strat,
                str(int(row["trades"])),
                fmt_usd(row["net_pnl"]),
                f"{row['win_rate']:.1f}%",
            )

        console.print(strat_table)
        console.print()

        # Ladder step breakdown
        if "ladder_step" in df.columns:
            step_labels = {-1: "No step", 0: "Lightning", 1: "Safety",
                           2: "Bank", 3: "Harvest", 4: "Trail"}
            ladder_df = df.groupby("ladder_step")["pnl_net"].agg(["count", "sum", "mean"])
            ladder_table = Table(title="Profit Ladder Exit Distribution")
            ladder_table.add_column("Step",      style="cyan")
            ladder_table.add_column("Trades",    justify="right")
            ladder_table.add_column("Total PnL", justify="right")
            ladder_table.add_column("Avg PnL",   justify="right")
            for step, row in ladder_df.iterrows():
                ladder_table.add_row(
                    step_labels.get(step, str(step)),
                    str(int(row["count"])),
                    fmt_usd(row["sum"]),
                    fmt_usd(row["mean"]),
                )
            console.print(ladder_table)
            console.print()

    def save_csvs(self) -> None:
        """Saves trade log and equity curve to CSV files."""
        trades_path = Path("backtest_trades.csv")
        equity_path = Path("backtest_equity.csv")

        pd.DataFrame(self.engine.closed_trades).to_csv(trades_path, index=False)
        pd.DataFrame(self.engine.equity_curve).to_csv(equity_path, index=False)

        console.print(f"[green]Trade log  → {trades_path}[/]")
        console.print(f"[green]Equity CSV → {equity_path}[/]")


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="XAUUSD Scalper — Offline Backtester"
    )
    parser.add_argument(
        "--strategy", type=int, choices=[1, 2], default=1,
        help="1 = Institutional Scalper, 2 = AMD Stop Hunt",
    )
    parser.add_argument(
        "--file", type=str, required=True,
        help="Path to OHLCV CSV file",
    )
    parser.add_argument(
        "--start", type=str, default=None,
        help="Start date filter: YYYY-MM-DD (UTC)",
    )
    parser.add_argument(
        "--end", type=str, default=None,
        help="End date filter: YYYY-MM-DD (UTC)",
    )
    parser.add_argument(
        "--balance", type=float, default=10000.0,
        help="Starting account balance in USD (default: 10000)",
    )
    parser.add_argument(
        "--lot", type=float, default=0.01,
        help="Lot size per trade (default: 0.01)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    console.print(f"\n[bold cyan]Loading data from:[/] {args.file}")
    df = load_csv(args.file)
    console.print(f"[dim]Loaded {len(df)} bars from {df.index[0]} to {df.index[-1]}[/]")

    # Date filtering
    if args.start:
        start_dt = pd.Timestamp(args.start, tz="UTC")
        df = df[df.index >= start_dt]
    if args.end:
        end_dt = pd.Timestamp(args.end, tz="UTC") + pd.Timedelta(days=1)
        df = df[df.index < end_dt]

    if df.empty:
        console.print("[red]No data in the specified date range.[/]")
        sys.exit(1)

    console.print(
        f"[dim]Backtesting {len(df)} bars | "
        f"Strategy={args.strategy} | Balance=${args.balance:,.2f} | Lot={args.lot}[/]\n"
    )

    # Run
    engine = BacktestEngine(
        strategy_mode   = args.strategy,
        initial_balance = args.balance,
        lot_size        = args.lot,
    )
    engine.run(df)

    # Report
    report = BacktestReport(engine, args.strategy)
    report.print_report()
    report.save_csvs()


if __name__ == "__main__":
    main()
