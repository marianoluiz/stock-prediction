"""Streamlit demo with two pages.

* **Investment simulator** (default): enter an initial amount and replay the
  saved out-of-sample test results (the newest
  ``results/benchmark_summary_*_daily.csv`` written by benchmark.py /
  run_thesis.py) to see what each model would have turned it into. Instant,
  no training, and the numbers match the thesis tables exactly.
* **Live training**: pick a ticker, train MSE vs profit-aware GRUs live, and
  inspect the resulting trade log side by side.

The live page reuses the exact same data pipeline, model, and training loop as
``main.py --compare --trade-log`` (same defaults as benchmark.py), so the
numbers shown here match what the CLI would produce for identical
arguments. Data is loaded from the CSV caches under data/. Once
benchmark.py has run, every ticker in the thesis universe (the PSEi
constituents and the index, see benchmark.py's ALL_SYMBOLS) has one, so no network
access is needed for a live defense demo.

Run with:

    streamlit run webapp.py

The theme lives in .streamlit/config.toml.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from benchmark import INDEX_SYMBOL, PSEI_STOCKS, buy_and_hold_return, is_degenerate_signal
from models.gru_model import GRUReturnPredictor
from training.train import TrainingConfig, fit, run_epoch
from utils.baselines import evaluate_price_strategies
from utils.metrics import running_balance, sharpe_like, trade_log_records
from utils.pipeline import cache_path_for, prepare_data
from utils.preprocessing import load_stock_data
from utils.plotting import format_date
from utils.chart_style import COLOR_MSE, COLOR_PA, COLOR_REF
from utils.trading import PH_BUY_COST, PH_SELL_COST, calibrate_alpha

STRATEGY_LABELS = {"sma_crossover": "SMA crossover", "rsi": "RSI", "macd": "MACD"}
STRATEGY_COLORS = ["#8a5fbf", "#4fa07a", "#c94f6d"]

# Shared thesis palette (utils.chart_style): blue = MSE, orange = profit-aware,
# gray = buy & hold. The three TA baselines are secondary context.

st.set_page_config(page_title="GRU trading study", page_icon=":material/query_stats:", layout="wide")


def ticker_catalog() -> list[dict]:
    """Every symbol in the thesis universe: the PSEi index (the primary series,
    selected by default), then the constituent stocks."""
    return [{"symbol": INDEX_SYMBOL, "kind": "PSEi index"}] + [
        {"symbol": s, "kind": "PSEi stock"} for s in PSEI_STOCKS
    ]


def run_side(loss_type: str, data, alpha: float, device: torch.device, cfg: dict) -> dict:
    """Train one loss variant and return its test metrics + trade log."""
    split = data.split
    output_scale = (cfg["output_cap_std"] / alpha) if cfg["output_cap_std"] > 0 else None

    torch.manual_seed(cfg["seed"])
    model = GRUReturnPredictor(
        input_size=split.x_train.shape[-1],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        output_scale=output_scale,
    ).to(device)

    config = TrainingConfig(
        loss_type=loss_type,
        alpha=alpha,
        loss_lambda=cfg["loss_lambda"],
        buy_cost_rate=cfg["buy_cost"],
        sell_cost_rate=cfg["sell_cost"],
        learning_rate=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        batch_size=64,
        epochs=cfg["epochs"],
    )
    fit(model, data.train_loader, data.val_loader, config, device, capital=cfg["capital"])

    test_metrics = run_epoch(
        model, data.test_loader, None, alpha, cfg["buy_cost"], cfg["sell_cost"], device, loss_type=loss_type,
    )
    test_metrics["degenerate"] = is_degenerate_signal(test_metrics["signal_np"])
    records, summary = trade_log_records(
        test_metrics["signal_np"], test_metrics["actual_np"], test_metrics["pred_np"],
        split.dates_test, cfg["capital"], buy_cost_rate=cfg["buy_cost"], sell_cost_rate=cfg["sell_cost"],
    )
    test_metrics["records"] = records
    test_metrics["summary"] = summary
    return test_metrics


@st.cache_resource(show_spinner=False)
def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_comparison(symbol: str, cfg: dict) -> dict:
    device = _device()
    data = prepare_data(symbol, cfg["start"], None, cfg["sequence_length"], 64)
    alpha = cfg["alpha"] if cfg["alpha"] else calibrate_alpha(data.split.y_train)

    mse_metrics = run_side("mse", data, alpha, device, cfg)
    pa_metrics = run_side("profit-aware", data, alpha, device, cfg)

    buy_hold_return = buy_and_hold_return(mse_metrics["actual_np"])
    buy_hold_balance = cfg["capital"] * np.cumprod(1.0 + mse_metrics["actual_np"])
    buy_hold_sharpe = sharpe_like(mse_metrics["actual_np"])

    price_df = load_stock_data(symbol, cfg["start"], None, cache_path_for(symbol, cfg["start"], None))
    strategies = evaluate_price_strategies(
        price_df["Close"], data.split.dates_test, mse_metrics["actual_np"],
        buy_cost_rate=cfg["buy_cost"], sell_cost_rate=cfg["sell_cost"],
    )
    strategy_balances = {
        name: running_balance(m["signal"], mse_metrics["actual_np"], cfg["capital"], cfg["buy_cost"], cfg["sell_cost"])
        for name, m in strategies.items()
    }

    return {
        "symbol": symbol,
        "split": data.split,
        "alpha": alpha,
        "capital": cfg["capital"],
        "mse": mse_metrics,
        "pa": pa_metrics,
        "buy_hold_return": buy_hold_return,
        "buy_hold_balance": buy_hold_balance,
        "buy_hold_sharpe": buy_hold_sharpe,
        "strategies": strategies,
        "strategy_balances": strategy_balances,
    }


def side_switches(signal: np.ndarray) -> int:
    """How many times the executed position changes side (long <-> short)."""
    sides = np.sign(signal)
    sides = sides[sides != 0]
    return int(np.sum(sides[1:] != sides[:-1]))


def metrics_table(result: dict) -> pd.DataFrame:
    """One row per policy on the shared test window."""
    rows = []
    for name, m in (("MSE baseline", result["mse"]), ("Profit-aware", result["pa"])):
        rows.append({
            "Policy": name, "Directional accuracy": m["directional_acc"], "Cumulative return": m["cum_profit"],
            "Geometric return": m["cum_profit_geo"], "Sharpe-like": m["sharpe_like"], "RMSE": m["rmse"],
            "Side switches": side_switches(m["signal_np"]),
        })
    rows.append({"Policy": "Buy & hold", "Geometric return": result["buy_hold_return"],
                 "Sharpe-like": result["buy_hold_sharpe"]})
    for name, m in result["strategies"].items():
        rows.append({
            "Policy": STRATEGY_LABELS[name], "Directional accuracy": m["directional_acc"],
            "Cumulative return": m["cum_profit"], "Geometric return": m["cum_profit_geo"],
            "Sharpe-like": m["sharpe_like"],
        })
    return pd.DataFrame(rows).set_index("Policy")


def render_trade_log(m: dict) -> None:
    summary = m["summary"]
    with st.container(horizontal=True):
        st.metric("Wins / losses", f"{summary['wins']} / {summary['losses']}", border=True)
        st.metric("Best day", f"{summary['best_trade']*100:+.2f}%", summary["best_date"] or None,
                  delta_color="off", delta_arrow="off", border=True)
        st.metric("Worst day", f"{summary['worst_trade']*100:+.2f}%", summary["worst_date"] or None,
                  delta_color="off", delta_arrow="off", border=True)
        st.metric("Final balance", f"{summary['final_geo_balance']:,.0f} PHP", border=True)

    df = pd.DataFrame(m["records"])
    df["side"] = np.where(df["signal"] > 0, "Long", np.where(df["signal"] < 0, "Short", "Flat"))
    df["return"] *= 100
    df.index = range(1, len(df) + 1)
    df = df[["date", "return", "pred", "signal", "side", "trade_pnl", "add_balance", "geo_balance"]]
    st.dataframe(
        df,
        height=420,
        column_config={
            "date": st.column_config.TextColumn("Date"),
            "return": st.column_config.NumberColumn("Actual return", format="%.2f%%"),
            "pred": st.column_config.NumberColumn("Predicted return", format="%.4f"),
            "signal": st.column_config.NumberColumn("Position", format="%.3f"),
            "side": st.column_config.TextColumn("Side"),
            "trade_pnl": st.column_config.NumberColumn("Day P&L (PHP)", format="localized"),
            "add_balance": st.column_config.NumberColumn("Additive balance (PHP)", format="localized"),
            "geo_balance": st.column_config.NumberColumn("Compounded balance (PHP)", format="localized"),
        },
    )


RESULTS_DIR = Path(__file__).resolve().parent / "results"
SIM_MODELS = {
    "profit-aware": ("Profit-aware GRU", COLOR_PA),
    "mse": ("MSE GRU", COLOR_MSE),
    "buy_hold": ("Buy & hold", COLOR_REF),
    "sma_crossover": ("SMA crossover", STRATEGY_COLORS[0]),
    "rsi": ("RSI", STRATEGY_COLORS[1]),
    "macd": ("MACD", STRATEGY_COLORS[2]),
}


def latest_daily_csv() -> Path | None:
    """Newest ``benchmark_summary_*_daily.csv`` (same mtime rule as ``latest_csv()``)."""
    matches = list(RESULTS_DIR.glob("benchmark_summary_*_daily.csv"))
    return max(matches, key=lambda p: p.stat().st_mtime) if matches else None


@st.cache_data(show_spinner=False)
def load_daily(path: str, mtime: float) -> pd.DataFrame:
    """Per-day test results written by benchmark.py (``mtime`` busts the cache on rerun)."""
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(["symbol", "model", "fold", "date"]).reset_index(drop=True)


def simulate_balances(daily: pd.DataFrame, symbol: str, folds: list[int], capital: float) -> pd.DataFrame:
    """Balance after every test day for each policy, starting from ``capital``.

    ``net_return`` in the daily CSV is already after the asymmetric PH costs
    (benchmark.py computes it with ``utils.trading.position_change_cost``), so
    the balance is just ``capital * cumprod(1 + net_return)``. Folds are
    chained back to back: whatever is left at the end of one fold is
    reinvested in the next. Each fold's model was retrained from scratch and
    starts flat, so its first-day entry cost is included.
    """
    rows = daily[(daily["symbol"] == symbol) & (daily["fold"].isin(folds))]
    wide = rows.pivot_table(index="date", columns="model", values="net_return", aggfunc="first").sort_index()
    wide = wide[[m for m in SIM_MODELS if m in wide.columns]]
    return capital * (1.0 + wide).cumprod()


def simulator_page() -> None:
    st.title("Investment simulator")
    st.caption("Enter a starting amount and see what each model would have turned it into on the thesis "
               "test data. No training needed: this replays the saved out-of-sample results day by day.")

    csv = latest_daily_csv()
    if csv is None:
        st.error("No `results/benchmark_summary_*_daily.csv` found. Run `python run_thesis.py` "
                 "(or `python benchmark.py`) first.", icon=":material/error:")
        return
    daily = load_daily(str(csv), csv.stat().st_mtime)

    symbols = list(dict.fromkeys(
        ([INDEX_SYMBOL] if INDEX_SYMBOL in set(daily["symbol"]) else [])
        + sorted(s for s in daily["symbol"].unique() if s != INDEX_SYMBOL)
    ))
    fold_windows = (daily.groupby("fold")["date"].agg(["min", "max"]))

    with st.sidebar:
        st.header("Simulation")
        capital = st.number_input("Initial amount (PHP)", min_value=1.0, max_value=1e12, value=100_000.0,
                                  step=10_000.0, format="%.2f")
        symbol = st.selectbox("Ticker", symbols, format_func=lambda s: s.split(":")[-1]
                              + ("  (PSEi index)" if s == INDEX_SYMBOL else ""))
        sym_folds = sorted(daily.loc[daily["symbol"] == symbol, "fold"].unique().tolist())
        period_opts = ["all"] + sym_folds

        def period_label(o):
            if o == "all":
                return f"All {len(sym_folds)} folds (full test)"
            lo, hi = fold_windows.loc[o]
            return f"Fold {o}: {lo:%b %Y} to {hi:%b %Y}"

        period = st.selectbox("Test period", period_opts, format_func=period_label)
        st.caption(f"Source: `{csv.relative_to(RESULTS_DIR.parent).as_posix()}`")

    folds = sym_folds if period == "all" else [period]
    bal = simulate_balances(daily, symbol, folds, float(capital))
    if bal.empty:
        st.warning("No test days for this selection.", icon=":material/warning:")
        return
    final = bal.iloc[-1]
    start, end = bal.index[0], bal.index[-1]

    st.markdown(
        f":gray-badge[{symbol}] "
        f":gray-badge[:material/date_range: {start:%d %b %Y} to {end:%d %b %Y}] "
        f":gray-badge[{len(bal)} trading days] "
        f":gray-badge[costs {PH_BUY_COST:.3%} buy, {PH_SELL_COST:.3%} sell]"
    )

    def card(model: str, note: str | None = None) -> None:
        if model not in final:
            return
        gain = final[model] - capital
        st.metric(SIM_MODELS[model][0], f"{final[model]:,.2f} PHP",
                  f"{gain:+,.2f} PHP ({gain / capital:+.2%})", border=True, help=note)

    with st.container(horizontal=True):
        card("profit-aware", "GRU trained with the profit-aware trading loss.")
        card("mse", "Same GRU, trained with plain MSE.")
        card("buy_hold", "Buy on day one and hold, shown without trading costs.")

    if "profit-aware" in final and "mse" in final:
        diff = final["profit-aware"] - final["mse"]
        st.caption(f"With {capital:,.2f} PHP, the profit-aware GRU ends "
                   f"{abs(diff):,.2f} PHP {'ahead of' if diff >= 0 else 'behind'} the MSE GRU.")

    names = [SIM_MODELS[m][0] for m in bal.columns]
    long_df = (bal.rename(columns=dict(zip(bal.columns, names))).rename_axis("Date").reset_index()
               .melt("Date", var_name="Policy", value_name="Balance"))
    chart = alt.Chart(long_df).mark_line(strokeWidth=1.6).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Balance:Q", title="Balance (PHP)", scale=alt.Scale(zero=False), axis=alt.Axis(format=",.0f")),
        color=alt.Color("Policy:N", scale=alt.Scale(domain=names, range=[SIM_MODELS[m][1] for m in bal.columns]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("Date:T"), "Policy:N", alt.Tooltip("Balance:Q", format=",.2f")],
    )
    rule = alt.Chart(pd.DataFrame({"y": [capital]})).mark_rule(strokeDash=[4, 4], color="#9aa0a6").encode(y="y:Q")
    st.altair_chart((chart + rule).interactive(bind_y=False), width="stretch")
    st.caption("Dashed line = your initial amount. Drag to pan, scroll to zoom.")

    summary = pd.DataFrame({
        "Final balance (PHP)": final,
        "Profit (PHP)": final - capital,
        "Return": final / capital - 1.0,
        "Lowest balance (PHP)": bal.min(),
        "Max drawdown": (bal / bal.cummax() - 1.0).min(),
    })
    summary.index = [SIM_MODELS[m][0] for m in summary.index]
    summary[["Final balance (PHP)", "Profit (PHP)", "Lowest balance (PHP)"]] = summary[
        ["Final balance (PHP)", "Profit (PHP)", "Lowest balance (PHP)"]].round(2)
    st.dataframe(summary, column_config={
        "Final balance (PHP)": st.column_config.NumberColumn(format="localized"),
        "Profit (PHP)": st.column_config.NumberColumn(format="localized"),
        "Lowest balance (PHP)": st.column_config.NumberColumn(format="localized"),
        "Return": st.column_config.NumberColumn(format="percent"),
        "Max drawdown": st.column_config.NumberColumn(format="percent"),
    })

    with st.expander("Day-by-day log", icon=":material/receipt_long:"):
        model = st.segmented_control("Model", [m for m in ("profit-aware", "mse") if m in bal.columns],
                                     default="profit-aware", format_func=lambda m: SIM_MODELS[m][0],
                                     label_visibility="collapsed") or "profit-aware"
        log = daily[(daily["symbol"] == symbol) & (daily["fold"].isin(folds)) & (daily["model"] == model)]
        log = log.sort_values("date").assign(balance=bal[model].values)
        log["pnl"] = log["balance"].diff().fillna(log["balance"].iloc[0] - capital)
        log[["pnl", "balance"]] = log[["pnl", "balance"]].round(2)
        st.dataframe(
            log[["date", "fold", "actual_return", "position", "net_return", "pnl", "balance"]],
            hide_index=True, height=380,
            column_config={
                "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                "fold": st.column_config.NumberColumn("Fold", format="%d"),
                "actual_return": st.column_config.NumberColumn("Market return", format="percent"),
                "position": st.column_config.NumberColumn(
                    "Position", format="%.3f", help="-1 = fully short, 0 = flat, +1 = fully long"),
                "net_return": st.column_config.NumberColumn("Return after costs", format="percent"),
                "pnl": st.column_config.NumberColumn("Day P&L (PHP)", format="localized"),
                "balance": st.column_config.NumberColumn("Balance (PHP)", format="localized"),
            },
        )

    st.info(
        "**How to read this.** These are out-of-sample results: each fold's model only saw data before "
        "its test window. The balance grows by the model's position times the market return, minus the "
        "PH trading costs, compounded daily. Because everything scales with the starting amount, doubling "
        "it doubles the profit. Positions can be short (negative) and the backtest ignores slippage, "
        "minimum board lots and short-selling limits on the PSE, so treat this as a research estimate, "
        "not a promise of returns.",
        icon=":material/info:",
    )


def live_training_page() -> None:
    """Retrain both GRUs on demand (the original demo)."""
    catalog = ticker_catalog()
    labels = [f"{c['symbol'].split(':')[-1]}  ({c['kind']})" for c in catalog]

    with st.sidebar:
        st.header("Setup")
        idx = st.selectbox("Ticker", options=range(len(catalog)), format_func=lambda i: labels[i])
        symbol = catalog[idx]["symbol"]

        capital = st.number_input("Initial amount (PHP)", 1_000.0, 10_000_000.0, 100_000.0, step=10_000.0)

        with st.expander("Advanced settings", icon=":material/tune:"):
            sequence_length = st.number_input("Sequence length", 5, 120, 30)
            epochs = st.slider("Epochs", 5, 100, 50, step=5)
            hidden_size = st.number_input("Hidden size", 8, 256, 64, step=8)
            num_layers = st.number_input("GRU layers", 1, 4, 2)
            dropout = st.slider("Dropout", 0.0, 0.6, 0.2, step=0.05)
            buy_cost = st.number_input("Buy cost rate", 0.0, 0.05, PH_BUY_COST, step=0.0001, format="%.5f",
                                       help="Commission, VAT and PSE/SCCP fees per unit of position increase")
            sell_cost = st.number_input("Sell cost rate", 0.0, 0.05, PH_SELL_COST, step=0.0001, format="%.5f",
                                        help="Buy-side fees plus the 0.1% stock transaction tax, per unit of position decrease")
            loss_lambda = st.number_input("MSE calibration weight (lambda)", 0.0, 5.0, 0.7, step=0.1)
            seed = st.number_input("Random seed", 0, 10_000, 42)

        run_clicked = st.button("Train both models", type="primary", icon=":material/play_arrow:", width="stretch")
        st.caption("Single chronological 70/15/15 split for a live demo. The thesis results use "
                   "4-fold walk-forward evaluation; see `results/`.")

    cfg = dict(
        start="2018-01-01",
        sequence_length=int(sequence_length),
        epochs=int(epochs),
        hidden_size=int(hidden_size),
        num_layers=int(num_layers),
        dropout=float(dropout),
        capital=float(capital),
        buy_cost=float(buy_cost),
        sell_cost=float(sell_cost),
        loss_lambda=float(loss_lambda),
        output_cap_std=5.0,
        lr=1e-3,
        weight_decay=1e-3,
        seed=int(seed),
        alpha=None,
    )

    st.title("GRU return forecasting: MSE vs profit-aware loss")
    st.caption("Both models share the data, architecture, seed and chronological split. "
               "Only the training loss differs.")

    if run_clicked:
        with st.spinner(f"Training both GRUs on {symbol} ({epochs} epochs each)..."):
            t0 = time.time()
            st.session_state["result"] = run_comparison(symbol, cfg)
            st.session_state["elapsed"] = time.time() - t0
            st.session_state["cfg"] = cfg

    result = st.session_state.get("result")
    if result is None:
        st.info("Choose a ticker in the sidebar, then select **Train both models**.", icon=":material/info:")
        return

    run_cfg = st.session_state.get("cfg", cfg)
    split = result["split"]
    mse, pa = result["mse"], result["pa"]
    capital = result["capital"]

    st.subheader(result["symbol"])
    st.markdown(
        f":gray-badge[:material/date_range: {format_date(split.dates_test[0])} to {format_date(split.dates_test[-1])}] "
        f":gray-badge[{len(split.dates_test)} test days] "
        f":gray-badge[alpha {result['alpha']:.2f}] "
        f":gray-badge[lambda {run_cfg['loss_lambda']:g}] "
        f":gray-badge[costs {run_cfg['buy_cost']:.3%} buy, {run_cfg['sell_cost']:.3%} sell] "
        f":gray-badge[:material/timer: {st.session_state.get('elapsed', 0):.0f}s on {_device()}]"
    )

    with st.container(horizontal=True):
        st.metric("Profit-aware return", f"{pa['cum_profit_geo']:+.2%}",
                  f"{(pa['cum_profit_geo'] - mse['cum_profit_geo']) * 100:+.2f} pp vs MSE", border=True)
        st.metric("MSE baseline return", f"{mse['cum_profit_geo']:+.2%}",
                  f"{mse['cum_profit_geo'] * capital:+,.0f} PHP", border=True)
        st.metric("Buy & hold return", f"{result['buy_hold_return']:+.2%}", "always long, no costs",
                  delta_color="off", delta_arrow="off", border=True)
        st.metric("Profit-aware directional accuracy", f"{pa['directional_acc']:.1%}",
                  f"{(pa['directional_acc'] - mse['directional_acc']) * 100:+.1f} pp vs MSE", border=True)
    st.caption("Returns are compounded over the test window, after trading costs.")

    one_sided = [name for name, m in (("the MSE baseline", mse), ("the profit-aware model", pa)) if m.get("degenerate")]
    if one_sided:
        subject = " and ".join(one_sided)
        verb = "never changes" if len(one_sided) == 1 else "never change"
        st.warning(
            f"{subject[0].upper()}{subject[1:]} {verb} side over the test window, so the return reflects the "
            "market's drift in that direction rather than day-to-day forecasting.", icon=":material/warning:",
        )

    tab_balance, tab_metrics, tab_log = st.tabs([
        ":material/show_chart: Balance", ":material/table_chart: All metrics", ":material/receipt_long: Trade log",
    ])

    with tab_balance:
        dates = [format_date(d) for d in split.dates_test]
        chart_df = pd.DataFrame(
            {
                "MSE baseline": [r["geo_balance"] for r in mse["records"]],
                "Profit-aware": [r["geo_balance"] for r in pa["records"]],
                "Buy & hold": result["buy_hold_balance"],
                **{STRATEGY_LABELS[name]: bal for name, bal in result["strategy_balances"].items()},
            },
            index=pd.Index(dates, name="Date"),
        )
        st.line_chart(chart_df, color=[COLOR_MSE, COLOR_PA, COLOR_REF, *STRATEGY_COLORS], y_label="Balance (PHP)")
        st.caption(f"Growth of {capital:,.0f} PHP, compounded daily after costs. "
                   "Buy & hold is shown without costs, as context.")

    with tab_metrics:
        st.dataframe(
            metrics_table(result),
            column_config={
                "Directional accuracy": st.column_config.NumberColumn(format="percent"),
                "Cumulative return": st.column_config.NumberColumn(format="percent"),
                "Geometric return": st.column_config.NumberColumn(format="percent"),
                "Sharpe-like": st.column_config.NumberColumn(format="%.2f"),
                "RMSE": st.column_config.NumberColumn(format="%.5f"),
                "Side switches": st.column_config.NumberColumn(format="%d"),
            },
        )
        st.caption("Cumulative return adds the daily net returns; geometric return compounds them. "
                   "SMA crossover, RSI and MACD trade the same window under the same costs.")

    with tab_log:
        which = st.segmented_control("Model", ["Profit-aware", "MSE baseline"], default="Profit-aware",
                                     label_visibility="collapsed")
        render_trade_log(mse if which == "MSE baseline" else pa)


st.navigation([
    st.Page(simulator_page, title="Investment simulator", icon=":material/savings:", default=True),
    st.Page(live_training_page, title="Live training", icon=":material/model_training:", url_path="live"),
]).run()
