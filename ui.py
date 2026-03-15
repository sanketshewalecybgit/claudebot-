# =============================================================================
# ui.py — The TUI Front-End
# Institutional XAUUSD MT5 Scalper (Phase 30)
# =============================================================================
#
# Renders a Curses-style live dashboard using the Rich library.
# The UI runs in the main thread via a Live context that main.py
# refreshes every loop iteration.
#
# Layout (top → bottom):
#   ┌─ Header  ──────────────────────────────────────────────────────────┐
#   │  Status Grid: Price | Trend | ADX | RSI | Mood | Daily PnL | ML   │
#   ├─ Open Positions ───────────────────────────────────────────────────┤
#   ├─ Closed Trades (last 15) ──────────────────────────────────────────┤
#   ├─ News Headlines (last 10) ─────────────────────────────────────────┤
#   ├─ Event Log (live logger.info feed) ────────────────────────────────┤
#   └─ Footer: Active strategy name + uptime ────────────────────────────┘
# =============================================================================

import logging
from collections import deque
from datetime import datetime, timezone

from rich.columns import Columns
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rich logging handler — captures log output into the Event Log panel
# ---------------------------------------------------------------------------

class RichLogHandler(logging.Handler):
    """
    Custom logging.Handler that writes records into a fixed-size deque.
    ui.py reads this deque to render the Event Log panel.
    """

    def __init__(self, max_records: int = 100):
        super().__init__()
        self._records: deque[str] = deque(maxlen=max_records)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._records.append(msg)
        except Exception:
            self.handleError(record)

    def get_records(self, n: int = 20) -> list[str]:
        """Returns the most recent `n` log lines."""
        records = list(self._records)
        return records[-n:]


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

class Dashboard:
    """
    Manages the Rich Live context and all panel rendering.
    main.py calls update() on every loop iteration with the latest state dict.
    """

    def __init__(self, log_handler: RichLogHandler):
        self._console     = Console()
        self._log_handler = log_handler
        self._live: Live | None = None
        self._start_time  = datetime.now(timezone.utc)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Starts the Rich Live context. Call once from main.py."""
        self._live = Live(
            self._build_layout({}),
            console=self._console,
            refresh_per_second=int(1 / config.UI_REFRESH_RATE),
            screen=False,
        )
        self._live.start()
        logger.info("[UI] Dashboard started.")

    def stop(self) -> None:
        """Stops the Rich Live context cleanly."""
        if self._live:
            self._live.stop()

    def update(self, state: dict) -> None:
        """
        Refreshes the entire TUI with new state data.

        state dict keys (all optional — missing keys render as 'N/A'):
            price           float   - Current ask price
            trend           str     - "BULL" | "BEAR" | "NEUTRAL"
            adx             float
            rsi             float
            atr             float
            news_score      float
            permission      str     - "ALL" | "BLOCK"
            daily_pnl       float
            daily_blocked   bool
            ml_trained      bool
            ml_history_rows int
            open_positions  list[dict]  - See _build_positions_table()
            closed_trades   list[dict]  - See _build_closed_trades_table()
            headlines       list[str]
            strategy_mode   int     - 1 or 2
            asian_range     dict    - {asian_high, asian_low, asian_mid, built}
        """
        if self._live:
            self._live.update(self._build_layout(state))

    # ------------------------------------------------------------------
    # Layout builder
    # ------------------------------------------------------------------

    def _build_layout(self, state: dict) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(self._render_header(state),           name="header",    size=3),
            Layout(self._render_status_grid(state),      name="status",    size=6),
            Layout(self._render_positions_table(state),  name="positions", size=8),
            Layout(self._render_closed_trades(state),    name="closed",    size=10),
            Layout(self._render_news_panel(state),       name="news",      size=8),
            Layout(self._render_event_log(),             name="log",       size=10),
            Layout(self._render_footer(state),           name="footer",    size=3),
        )
        return layout

    # ------------------------------------------------------------------
    # Panel renderers
    # ------------------------------------------------------------------

    def _render_header(self, state: dict) -> Panel:
        now     = datetime.now(timezone.utc).strftime("%Y-%m-%d  %H:%M:%S UTC")
        mode    = state.get("strategy_mode", 1)
        mode_str = "[bold cyan]Strategy 1: Institutional Scalper[/]" if mode == 1 \
                   else "[bold magenta]Strategy 2: AMD Stop Hunt[/]"
        title   = Text.assemble(
            ("  🏦  XAUUSD Institutional Scalper  —  Phase 30  ", "bold yellow"),
            (f"  |  {now}  ", "dim"),
        )
        return Panel(title, subtitle=mode_str, style="bold")

    def _render_status_grid(self, state: dict) -> Panel:
        price      = state.get("price",         0.0)
        trend      = state.get("trend",         "N/A")
        adx        = state.get("adx",           0.0)
        rsi        = state.get("rsi",           0.0)
        atr        = state.get("atr",           0.0)
        ns         = state.get("news_score",    0.0)
        perm       = state.get("permission",    "ALL")
        dpnl       = state.get("daily_pnl",     0.0)
        blocked    = state.get("daily_blocked", False)
        ml_trained = state.get("ml_trained",    False)
        ml_rows    = state.get("ml_history_rows", 0)

        trend_color = {"BULL": "green", "BEAR": "red"}.get(trend, "yellow")
        perm_color  = "red" if perm == "BLOCK" else "green"
        pnl_color   = "red" if dpnl < 0 else "green"
        block_str   = " [bold red]⛔ BLOCKED[/]" if blocked else ""

        grid = Table.grid(expand=True, padding=(0, 2))
        grid.add_column(justify="center")
        grid.add_column(justify="center")
        grid.add_column(justify="center")
        grid.add_column(justify="center")
        grid.add_column(justify="center")
        grid.add_column(justify="center")
        grid.add_column(justify="center")

        grid.add_row(
            "[dim]Price[/]", "[dim]Trend[/]", "[dim]ADX[/]",
            "[dim]RSI[/]", "[dim]News[/]", "[dim]Daily PnL[/]", "[dim]ML[/]"
        )
        grid.add_row(
            f"[bold white]{price:.2f}[/]",
            f"[bold {trend_color}]{trend}[/]",
            f"[white]{adx:.1f}[/]",
            f"[white]{rsi:.1f}[/]",
            f"[bold {perm_color}]{perm}  ({ns:+.1f})[/]",
            f"[bold {pnl_color}]{dpnl:+.2f}[/]{block_str}",
            f"{'[green]✓ Trained[/]' if ml_trained else '[red]Training…[/]'} ({ml_rows} rows)",
        )

        # AMD sub-row for Asian range when Strategy 2 is active
        if state.get("strategy_mode") == 2:
            ar = state.get("asian_range", {})
            if ar.get("built"):
                grid.add_row(
                    "", "", "",
                    f"[dim]Asian Low:[/] [yellow]{ar.get('asian_low', 0):.2f}[/]",
                    f"[dim]Mid:[/] [cyan]{ar.get('asian_mid', 0):.2f}[/]",
                    f"[dim]High:[/] [yellow]{ar.get('asian_high', 0):.2f}[/]",
                    "",
                )

        return Panel(grid, title="[bold]Market Status[/]", border_style="bright_blue")

    def _render_positions_table(self, state: dict) -> Panel:
        positions = state.get("open_positions", [])
        table = Table(
            show_header=True, header_style="bold cyan",
            expand=True, show_lines=False,
        )
        table.add_column("Ticket",    width=10)
        table.add_column("Direction", width=8)
        table.add_column("Strategy",  width=14)
        table.add_column("Entry",     width=10)
        table.add_column("SL",        width=10)
        table.add_column("TP",        width=10)
        table.add_column("PnL",       width=10)
        table.add_column("Step",      width=8)

        if not positions:
            table.add_row("[dim]No open positions[/]", *[""] * 7)
        else:
            for p in positions:
                pnl = p.get("pnl", 0.0)
                pnl_color = "green" if pnl >= 0 else "red"
                dir_color = "green" if p.get("direction") == "BUY" else "red"
                table.add_row(
                    str(p.get("ticket", "")),
                    f"[{dir_color}]{p.get('direction', '')}[/]",
                    p.get("strategy", ""),
                    f"{p.get('entry', 0):.2f}",
                    f"{p.get('sl', 0):.2f}",
                    f"{p.get('tp', 0):.2f}",
                    f"[{pnl_color}]{pnl:+.2f}[/]",
                    str(p.get("ladder_step", "-")),
                )

        return Panel(table, title="[bold]Open Positions[/]", border_style="green")

    def _render_closed_trades(self, state: dict) -> Panel:
        trades = state.get("closed_trades", [])
        table  = Table(
            show_header=True, header_style="bold magenta",
            expand=True, show_lines=False,
        )
        table.add_column("Time (UTC)", width=18)
        table.add_column("Dir",        width=6)
        table.add_column("Strategy",   width=14)
        table.add_column("Entry",      width=10)
        table.add_column("Exit",       width=10)
        table.add_column("PnL",        width=10)
        table.add_column("Result",     width=8)

        display_trades = trades[-config.UI_CLOSED_TRADES_DISPLAY:]

        if not display_trades:
            table.add_row("[dim]No closed trades this session[/]", *[""] * 6)
        else:
            for t in reversed(display_trades):
                pnl = t.get("pnl", 0.0)
                result_str = "[green]WIN[/]" if pnl >= 0 else "[red]LOSS[/]"
                dir_color  = "green" if t.get("direction") == "BUY" else "red"
                table.add_row(
                    t.get("close_time", ""),
                    f"[{dir_color}]{t.get('direction', '')}[/]",
                    t.get("strategy", ""),
                    f"{t.get('entry', 0):.2f}",
                    f"{t.get('exit', 0):.2f}",
                    f"{'[green]' if pnl >= 0 else '[red]'}{pnl:+.2f}[/]",
                    result_str,
                )

        return Panel(
            table,
            title=f"[bold]Closed Trades (last {config.UI_CLOSED_TRADES_DISPLAY})[/]",
            border_style="magenta",
        )

    def _render_news_panel(self, state: dict) -> Panel:
        headlines = state.get("headlines", [])
        news_text = Text()
        display   = headlines[-config.UI_NEWS_DISPLAY:]

        if not display:
            news_text.append("No headlines fetched yet.", style="dim")
        else:
            for i, h in enumerate(display):
                bullet = "• " if i > 0 else ""
                news_text.append(f"{bullet}{h}\n", style="white" if i % 2 == 0 else "dim")

        return Panel(news_text, title="[bold]News Feed[/]", border_style="yellow")

    def _render_event_log(self) -> Panel:
        records = self._log_handler.get_records(n=12)
        log_text = Text()
        for line in records:
            if "ERROR" in line:
                log_text.append(line + "\n", style="bold red")
            elif "WARNING" in line:
                log_text.append(line + "\n", style="yellow")
            elif "✅" in line or "WIN" in line:
                log_text.append(line + "\n", style="green")
            elif "⛔" in line or "BLOCK" in line or "LOSS" in line:
                log_text.append(line + "\n", style="red")
            else:
                log_text.append(line + "\n", style="dim")

        return Panel(log_text, title="[bold]Event Log[/]", border_style="bright_black")

    def _render_footer(self, state: dict) -> Panel:
        mode = state.get("strategy_mode", 1)
        mode_name = "Institutional Scalper" if mode == 1 else "AMD Stop Hunt"
        uptime = datetime.now(timezone.utc) - self._start_time
        h, rem = divmod(int(uptime.total_seconds()), 3600)
        m, s   = divmod(rem, 60)
        footer_text = (
            f"  Active Strategy: [bold cyan]{mode_name}[/]  |  "
            f"Magic: {config.MAGIC_NUMBER}  |  "
            f"Symbol: {config.SYMBOL}  |  "
            f"Uptime: [dim]{h:02d}:{m:02d}:{s:02d}[/]  |  "
            f"Max Trades: {config.MAX_ACTIVE_TRADES}  |  "
            f"Daily Limit: {config.MAX_DAILY_LOSS_PCT}%"
        )
        return Panel(Text.from_markup(footer_text), style="dim")
