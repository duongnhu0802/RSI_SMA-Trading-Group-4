import io
import itertools
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import brentq, minimize
from sklearn.covariance import LedoitWolf
import streamlit as st


# ==============================================================================
# 1. CẤU HÌNH TRANG & GIAO DIỆN
# ==============================================================================
st.set_page_config(
    page_title="Tối ưu hóa Danh mục | RSI-SMA Min Variance",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }
    .hero-box {
        padding: 1.15rem 1.4rem;
        border-radius: 14px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.08), rgba(16, 185, 129, 0.06));
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.94rem;
        opacity: 0.82;
        margin: 0;
    }
    .badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-top: 0.55rem;
        border: 1px solid transparent;
    }
    .badge-demo {
        background: rgba(245, 158, 11, 0.16);
        color: #d97706;
        border-color: rgba(245, 158, 11, 0.35);
    }
    .badge-real {
        background: rgba(16, 185, 129, 0.16);
        color: #059669;
        border-color: rgba(16, 185, 129, 0.35);
    }
    .badge-info {
        background: rgba(59, 130, 246, 0.14);
        color: #2563eb;
        border-color: rgba(59, 130, 246, 0.30);
    }
    .kpi-card {
        padding: 0.9rem 1.05rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.20);
        background: rgba(128, 128, 128, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        opacity: 0.72;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.28rem;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
    }
    .kpi-delta {
        font-size: 0.78rem;
        margin-top: 0.25rem;
        opacity: 0.8;
    }
    .check-card {
        padding: 0.75rem 1rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.20);
        margin-bottom: 0.55rem;
        font-size: 0.92rem;
    }
    .check-pass {
        border-left: 4px solid #10b981;
        background: rgba(16, 185, 129, 0.07);
    }
    .check-warn {
        border-left: 4px solid #f59e0b;
        background: rgba(245, 158, 11, 0.08);
    }
    .check-fail {
        border-left: 4px solid #ef4444;
        background: rgba(239, 68, 68, 0.08);
    }
    div[data-testid="stTabs"] button {
        font-weight: 600;
        font-size: 0.92rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

EXIT_MODE_LABELS = {
    "A": "A — RSI cắt xuống ngưỡng Exit",
    "B": "B — Close < SMA ngắn hạn",
    "C": "C — Cả hai (RSI cắt xuống Exit HOẶC Close < SMA ngắn hạn)",
}

PLOT_COLORS = {
    "min_var": "#2563eb",
    "equal": "#f97316",
    "train": "#10b981",
    "danger": "#ef4444",
    "cash": "#64748b",
}


# ==============================================================================
# 2. CẤU TRÚC THAM SỐ & HÀM XỬ LÝ DỮ LIỆU
# ==============================================================================
@dataclass(frozen=True)
class Config:
    rsi_period: int = 14
    sma_short: int = 50
    sma_long: int = 200
    rsi_pullback_thresh: float = 40.0
    rsi_recovery_thresh: float = 45.0
    pullback_lookback: int = 10
    rsi_exit_thresh: float = 50.0
    weight_rsi: float = 0.5
    top_n: int = 5
    max_weight: float = 0.25
    lookback: int = 126


@st.cache_data(show_spinner=False)
def make_demo_data() -> pd.DataFrame:
    """Tạo dữ liệu mô phỏng (giống logic trong notebook) để kiểm thử kỹ thuật."""
    rng = np.random.default_rng(42)
    dates_range = pd.bdate_range("2017-01-02", "2023-12-29")
    tickers = [f"DEMO{i:02d}" for i in range(1, 21)]
    market = rng.normal(0.00025, 0.009, len(dates_range))
    frames = []
    for j, ticker in enumerate(tickers):
        phase = np.sin(np.arange(len(dates_range)) / 65 + j) * 0.0014
        r = market + phase + rng.normal(0.00025, 0.009 + j * 0.00035, len(dates_range))
        close = (15 + j * 1.2) * np.exp(np.cumsum(r))
        op = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, len(dates_range)))
        vol = rng.integers(50_000, 1_500_000, len(dates_range))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates_range,
                    "ticker": ticker,
                    "Open": np.round(op, 2),
                    "Close": np.round(close, 2),
                    "Volume": vol,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _detect_price_cols(columns: List[str], adjusted_mode: str) -> Tuple[str, str]:
    col_set = set(columns)
    has_adj = {"adj_open", "adj_close"}.issubset(col_set)
    has_raw = {"open", "close"}.issubset(col_set)

    if adjusted_mode == "adj":
        if not has_adj:
            raise ValueError(
                "Đã chọn 'Giá điều chỉnh' nhưng file thiếu cột `adj_open` / `adj_close`."
            )
        return "adj_open", "adj_close"
    if adjusted_mode == "raw":
        if not has_raw:
            raise ValueError("Đã chọn 'Giá gốc' nhưng file thiếu cột `open` / `close`.")
        return "open", "close"

    # Auto detect
    if has_adj:
        return "adj_open", "adj_close"
    if has_raw:
        return "open", "close"
    raise ValueError(
        "File CSV cần chứa cặp cột `open`, `close` hoặc `adj_open`, `adj_close`."
    )


def _parse_dates(series: pd.Series, date_format: Optional[str]) -> pd.Series:
    if date_format:
        return pd.to_datetime(series, format=date_format, errors="raise")

    # Thử các định dạng phổ biến trước để tránh mơ hồ ngày/tháng
    candidates = ["%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y"]
    cleaned = series.astype(str).str.strip()
    for fmt in candidates:
        try:
            parsed = pd.to_datetime(cleaned, format=fmt, errors="raise")
            if parsed.notna().all():
                return parsed
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(cleaned, errors="raise")


def prepare_data(
    raw: pd.DataFrame,
    date_format: Optional[str] = None,
    adjusted_mode: str = "auto",
) -> Tuple[pd.DataFrame, Dict]:
    df = raw.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()

    op_col, cl_col = _detect_price_cols(list(df.columns), adjusted_mode)
    required = ["date", "ticker", op_col, cl_col]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {sorted(missing)}")

    keep_cols = list(required)
    has_volume = "volume" in df.columns
    if has_volume:
        keep_cols.append("volume")

    df = df[keep_cols].rename(
        columns={op_col: "Open", cl_col: "Close", "volume": "Volume"}
    )

    if df["date"].isna().any() or df["ticker"].isna().any():
        raise ValueError("Dữ liệu bị thiếu giá trị `date` hoặc `ticker`.")

    df["date"] = _parse_dates(df["date"], date_format)
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    if df["ticker"].eq("").any():
        raise ValueError("Phát hiện mã cổ phiếu (`ticker`) rỗng.")

    for col in ["Open", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if (~np.isfinite(df[col]) | (df[col] <= 0)).any():
            raise ValueError(f"Cột giá `{col}` chứa giá trị thiếu, không hữu hạn hoặc <= 0.")

    if has_volume:
        df["Volume"] = pd.to_numeric(df["Volume"], errors="raise")
        if (~np.isfinite(df["Volume"]) | (df["Volume"] < 0)).any():
            raise ValueError("Cột khối lượng (`Volume`) chứa giá trị thiếu hoặc âm.")

    if df.duplicated(["date", "ticker"]).any():
        dup_count = int(df.duplicated(["date", "ticker"]).sum())
        raise ValueError(
            f"Phát hiện {dup_count} dòng trùng cặp (`date`, `ticker`). Vui lòng kiểm tra lại file dữ liệu."
        )

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    meta = {
        "price_type": "adj_open / adj_close" if op_col == "adj_open" else "open / close",
        "has_volume": has_volume,
    }
    return df, meta


def parse_membership(raw_members: pd.DataFrame) -> Dict[pd.Timestamp, set]:
    df = raw_members.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()
    if not {"date", "ticker"}.issubset(df.columns):
        raise ValueError("File membership cần có 2 cột: `date`, `ticker`.")
    df["date"] = _parse_dates(df["date"], None)
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    return {day: set(g["ticker"]) for day, g in df.groupby("date")}


# ==============================================================================
# 3. ĐỘNG CƠ ĐỊNH LƯỢNG (INDICATORS, SCREENING, MIN-VARIANCE, BACKTEST)
# ==============================================================================
def compute_indicators(price_panel: pd.DataFrame, cfg: Config) -> Dict[str, pd.DataFrame]:
    if not (0 < cfg.sma_short < cfg.sma_long and cfg.rsi_period > 0):
        raise ValueError("Chu kỳ chỉ báo không hợp lệ (cần 0 < SMA ngắn < SMA dài và RSI > 0).")

    delta = price_panel.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_up = gains.ewm(
        alpha=1 / cfg.rsi_period, adjust=False, min_periods=cfg.rsi_period
    ).mean()
    avg_down = losses.ewm(
        alpha=1 / cfg.rsi_period, adjust=False, min_periods=cfg.rsi_period
    ).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_up / avg_down
        rsi = 100.0 - 100.0 / (1.0 + rs)

    rsi = rsi.mask((avg_up > 0) & (avg_down == 0), 100.0)
    rsi = rsi.mask((avg_up == 0) & (avg_down > 0), 0.0)
    rsi = rsi.mask((avg_up == 0) & (avg_down == 0), 50.0)

    sma_s = price_panel.rolling(window=cfg.sma_short, min_periods=cfg.sma_short).mean()
    sma_l = price_panel.rolling(window=cfg.sma_long, min_periods=cfg.sma_long).mean()

    return {"rsi": rsi, "sma_s": sma_s, "sma_l": sma_l}


class PortfolioEngine:
    def __init__(
        self,
        closes: pd.DataFrame,
        opens: pd.DataFrame,
        volumes: Optional[pd.DataFrame],
        membership: Optional[Dict[pd.Timestamp, set]],
        initial_cash: float,
        cost_rate: float,
        risk_free_annual: float,
        exit_mode: str,
        allow_notebook_cap_35: bool = False,
    ):
        self.closes = closes
        self.opens = opens
        self.volumes = volumes
        self.dates = closes.index
        self.returns = closes.pct_change(fill_method=None)
        self.membership = membership
        self.initial_cash = float(initial_cash)
        self.cost_rate = float(cost_rate)
        self.risk_free_annual = float(risk_free_annual)
        self.exit_mode = exit_mode
        self.allow_notebook_cap_35 = allow_notebook_cap_35
        self.indicator_cache: Dict[Tuple[int, int, int], Dict[str, pd.DataFrame]] = {}

        month_end = self.dates.to_series().groupby(self.dates.to_period("M")).last()
        self.schedule = {
            self.dates[self.dates.get_loc(t) + 1]: t
            for t in month_end
            if self.dates.get_loc(t) + 1 < len(self.dates)
        }

    def allowed_at(self, day: pd.Timestamp) -> set:
        if self.membership is None:
            return set(self.closes.columns)
        known = [d for d in self.membership if d <= day]
        return self.membership[max(known)] if known else set()

    def get_indicators(self, cfg: Config) -> Dict[str, pd.DataFrame]:
        key = (cfg.rsi_period, cfg.sma_short, cfg.sma_long)
        if key not in self.indicator_cache:
            self.indicator_cache[key] = compute_indicators(self.closes, cfg)
        return self.indicator_cache[key]

    def effective_max_weight(self, cfg: Config) -> float:
        return max(cfg.max_weight, 0.35) if self.allow_notebook_cap_35 else cfg.max_weight

    def screen_snapshot(
        self, day: pd.Timestamp, cfg: Config, ind: Optional[Dict[str, pd.DataFrame]] = None
    ) -> pd.DataFrame:
        """Trả về bảng kiểm tra chi tiết từng điều kiện lọc cho mọi mã tại ngày tín hiệu."""
        if ind is None:
            ind = self.get_indicators(cfg)
        rsi, sma_s, sma_l = ind["rsi"], ind["sma_s"], ind["sma_l"]
        idx = self.dates.get_loc(day)
        if idx < max(5, cfg.pullback_lookback):
            return pd.DataFrame()

        prev_day = self.dates[idx - 1]
        day_t5 = self.dates[idx - 5]

        trend_filter = (
            (self.closes.loc[day] > sma_s.loc[day])
            & (sma_s.loc[day] > sma_l.loc[day])
            & (sma_s.loc[day] > sma_s.loc[day_t5])
        )
        rsi_past_min = rsi.loc[:day].tail(cfg.pullback_lookback).min()
        pullback_cond = rsi_past_min <= cfg.rsi_pullback_thresh
        recovery_cond = (rsi.loc[day] > cfg.rsi_recovery_thresh) & (
            rsi.loc[prev_day] <= cfg.rsi_recovery_thresh
        )
        price_up = self.closes.loc[day] > self.closes.loc[prev_day]

        past_rets = self.returns.loc[:day].tail(cfg.lookback)
        enough_data = (
            past_rets.notna().all()
            if len(past_rets) == cfg.lookback
            else pd.Series(False, index=self.closes.columns)
        )
        active_universe = self.allowed_at(day)
        in_universe = pd.Series(
            self.closes.columns.isin(active_universe), index=self.closes.columns
        )

        snap = pd.DataFrame(
            {
                "ticker": self.closes.columns,
                "close": self.closes.loc[day].values,
                "sma_short": sma_s.loc[day].values,
                "sma_long": sma_l.loc[day].values,
                "rsi": rsi.loc[day].values,
                "rsi_prev": rsi.loc[prev_day].values,
                "rsi_min_N": rsi_past_min.values,
                "trend_strength": (sma_s.loc[day] / sma_l.loc[day] - 1.0).values,
                "cond_trend": trend_filter.values,
                "cond_pullback": pullback_cond.values,
                "cond_recovery": recovery_cond.values,
                "cond_price_up": price_up.values,
                "cond_cov_data": enough_data.values,
                "in_universe": in_universe.values,
            }
        )
        snap["eligible"] = (
            snap["cond_trend"]
            & snap["cond_pullback"]
            & snap["cond_recovery"]
            & snap["cond_price_up"]
            & snap["cond_cov_data"]
            & snap["in_universe"]
            & snap["close"].notna()
        )
        snap["score"] = np.nan
        elig_mask = snap["eligible"]
        if elig_mask.any():
            r_rsi = snap.loc[elig_mask, "rsi"].rank(pct=True)
            r_trend = snap.loc[elig_mask, "trend_strength"].rank(pct=True)
            snap.loc[elig_mask, "score"] = (
                cfg.weight_rsi * r_rsi + (1.0 - cfg.weight_rsi) * r_trend
            )
        return snap.sort_values(
            ["eligible", "score", "cond_trend", "ticker"],
            ascending=[False, False, False, True],
        ).reset_index(drop=True)

    def select_stocks(
        self, day: pd.Timestamp, cfg: Config, ind: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        if cfg.top_n < 1 or not (0.0 <= cfg.weight_rsi <= 1.0):
            raise ValueError("top_n phải >= 1 và weight_rsi phải thuộc [0, 1].")

        rsi, sma_s, sma_l = ind["rsi"], ind["sma_s"], ind["sma_l"]
        idx = self.dates.get_loc(day)
        if idx < max(5, cfg.pullback_lookback):
            return pd.DataFrame(columns=["ticker", "score"])

        prev_day = self.dates[idx - 1]
        day_t5 = self.dates[idx - 5]

        trend_filter = (
            (self.closes.loc[day] > sma_s.loc[day])
            & (sma_s.loc[day] > sma_l.loc[day])
            & (sma_s.loc[day] > sma_s.loc[day_t5])
        )
        rsi_past_min = rsi.loc[:day].tail(cfg.pullback_lookback).min()
        pullback_cond = rsi_past_min <= cfg.rsi_pullback_thresh
        recovery_cond = (rsi.loc[day] > cfg.rsi_recovery_thresh) & (
            rsi.loc[prev_day] <= cfg.rsi_recovery_thresh
        )
        price_up = self.closes.loc[day] > self.closes.loc[prev_day]
        eligible = trend_filter & pullback_cond & recovery_cond & price_up

        past_rets = self.returns.loc[:day].tail(cfg.lookback)
        enough_data = (
            past_rets.notna().all()
            if len(past_rets) == cfg.lookback
            else pd.Series(False, index=self.closes.columns)
        )
        active_universe = self.allowed_at(day)
        candidates = self.closes.columns[
            eligible
            & enough_data
            & self.closes.columns.isin(active_universe)
            & self.closes.loc[day].notna()
        ]
        if len(candidates) == 0:
            return pd.DataFrame(columns=["ticker", "score"])

        frame = pd.DataFrame(index=candidates)
        frame["rsi_val"] = rsi.loc[day, candidates]
        frame["trend_strength"] = (
            sma_s.loc[day, candidates] / sma_l.loc[day, candidates]
        ) - 1.0
        frame["rank_rsi"] = frame["rsi_val"].rank(pct=True)
        frame["rank_trend"] = frame["trend_strength"].rank(pct=True)
        frame["score"] = (
            cfg.weight_rsi * frame["rank_rsi"]
            + (1.0 - cfg.weight_rsi) * frame["rank_trend"]
        )
        frame = frame.rename_axis("ticker").reset_index()
        return frame.sort_values(
            ["score", "ticker"], ascending=[False, True]
        ).head(cfg.top_n)

    def optimize_weights(
        self,
        day: pd.Timestamp,
        selected: pd.DataFrame,
        cfg: Config,
        method: str = "min_variance",
    ) -> pd.Series:
        names = selected["ticker"].tolist()
        if not names:
            return pd.Series(dtype=float)

        max_w = self.effective_max_weight(cfg)
        n = len(names)
        invested = min(1.0, n * max_w)
        initial = np.full(n, invested / n)

        if method == "equal" or n == 1:
            return pd.Series(initial, index=names)
        if method != "min_variance":
            raise ValueError(f"Phương pháp không hỗ trợ: {method}")

        r = self.returns.loc[:day, names].tail(cfg.lookback)
        if len(r) != cfg.lookback or r.isna().any().any():
            raise ValueError("Thiếu dữ liệu covariance.")

        cov = LedoitWolf().fit(r.to_numpy()).covariance_
        scale = max(float(np.trace(cov) / n), 1e-12)
        cov = cov / scale

        if np.isclose(invested, n * max_w):
            return pd.Series(initial, index=names)

        min_w = 0.01 if 0.01 * n <= invested else 0.0
        sol = minimize(
            lambda w: float(w @ cov @ w),
            initial,
            jac=lambda w: 2.0 * cov @ w,
            method="SLSQP",
            bounds=[(min_w, max_w)] * n,
            constraints=[
                {
                    "type": "eq",
                    "fun": lambda w: float(w.sum() - invested),
                    "jac": lambda w: np.ones(n),
                }
            ],
            options={"ftol": 1e-11, "maxiter": 500},
        )
        if not sol.success or not np.isfinite(sol.x).all():
            return pd.Series(initial, index=names)
        w = sol.x
        if (
            abs(w.sum() - invested) > 1e-7
            or (w < -1e-8).any()
            or (w > max_w + 1e-7).any()
        ):
            return pd.Series(initial, index=names)
        return pd.Series(w, index=names)

    def backtest(
        self,
        cfg: Config,
        start: pd.Timestamp,
        end: pd.Timestamp,
        method: str = "min_variance",
        keep_details: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if not 0 <= self.cost_rate < 1:
            raise ValueError("COST_RATE không hợp lệ.")
        ind = self.get_indicators(cfg)
        cash = float(self.initial_cash)
        holdings = pd.Series(dtype=float)
        daily, rebals, trades = [], [], []

        period = self.dates[(self.dates >= pd.Timestamp(start)) & (self.dates <= pd.Timestamp(end))]
        if len(period) == 0:
            raise ValueError("Kỳ đánh giá rỗng.")

        pending_exits: List[str] = []

        for day in period:
            day_cost = 0.0
            idx = self.dates.get_loc(day)
            prev_day = self.dates[idx - 1] if idx > 0 else day

            # 1. Thực hiện lệnh bán Exit được báo cuối phiên trước (Open T+1)
            if pending_exits and len(holdings) > 0:
                op = self.opens.loc[day]
                still_pending: List[str] = []
                for tick in list(pending_exits):
                    if tick in holdings.index:
                        can_sell = pd.notna(op[tick]) and (
                            self.volumes is None
                            or (
                                pd.notna(self.volumes.at[day, tick])
                                and self.volumes.at[day, tick] > 0
                            )
                        )
                        if not can_sell:
                            still_pending.append(tick)
                            continue
                        sell_val = float(holdings[tick] * op[tick])
                        fee = sell_val * self.cost_rate
                        cash += sell_val - fee
                        day_cost += fee
                        if keep_details:
                            trades.append(
                                {
                                    "date": day,
                                    "signal_date": prev_day,
                                    "ticker": tick,
                                    "side": "SELL_EXIT",
                                    "value": sell_val,
                                    "open_price": float(op[tick]),
                                    "quantity": float(holdings[tick]),
                                    "cost": fee,
                                    "method": method,
                                }
                            )
                        holdings = holdings.drop(tick)
                pending_exits = still_pending

            # 2. Quét tín hiệu Exit cuối ngày T
            if len(holdings) > 0:
                active_holdings = list(holdings.index)
                close_t = self.closes.loc[day, active_holdings]
                rsi_t = ind["rsi"].loc[day, active_holdings]
                rsi_prev = ind["rsi"].loc[prev_day, active_holdings]
                sma_s_t = ind["sma_s"].loc[day, active_holdings]

                for tick in active_holdings:
                    cond_rsi_exit = bool(
                        (rsi_t[tick] < cfg.rsi_exit_thresh)
                        and (rsi_prev[tick] >= cfg.rsi_exit_thresh)
                    )
                    cond_sma_exit = bool(close_t[tick] < sma_s_t[tick])

                    if self.exit_mode == "A":
                        exit_cond = cond_rsi_exit
                    elif self.exit_mode == "B":
                        exit_cond = cond_sma_exit
                    else:
                        exit_cond = cond_rsi_exit or cond_sma_exit

                    if exit_cond and tick not in pending_exits:
                        pending_exits.append(tick)

            # 3. Kiểm tra tái cân bằng hàng tháng (khớp tại Open ngày đầu tháng)
            blocked = (
                day in self.schedule
                and self.volumes is not None
                and len(holdings) > 0
                and self.volumes.loc[day].reindex(holdings.index).fillna(0).le(0).any()
            )

            if day in self.schedule and not blocked:
                signal_day = self.schedule[day]
                selected = self.select_stocks(signal_day, cfg, ind)
                weights = self.optimize_weights(signal_day, selected, cfg, method)
                op = self.opens.loc[day]

                if op.reindex(holdings.index).isna().any():
                    raise ValueError(
                        f"Thiếu giá Open của mã đang nắm giữ tại ngày {day.date()}."
                    )

                unavailable = op.reindex(weights.index).isna()
                if self.volumes is not None and len(weights) > 0:
                    unavailable |= (
                        self.volumes.loc[day].reindex(weights.index).fillna(0).le(0)
                    )
                missing_buy = weights.index[unavailable] if len(weights) > 0 else pd.Index([])
                if len(missing_buy):
                    weights.loc[missing_buy] = 0.0

                all_names = holdings.index.union(weights.index)
                old_value = holdings.reindex(all_names, fill_value=0.0) * op.reindex(
                    all_names
                ).fillna(0.0)
                w = weights.reindex(all_names, fill_value=0.0)
                before = float(cash + old_value.sum())
                if before <= 0:
                    raise RuntimeError("Giá trị danh mục (Equity) không dương.")

                def balance(net: float) -> float:
                    return (
                        net
                        + self.cost_rate * (net * w - old_value).abs().sum()
                        - before
                    )

                net = brentq(balance, 0.0, before) if self.cost_rate > 0 else before
                target = net * w
                trade_values = target - old_value
                rebal_cost = float(self.cost_rate * trade_values.abs().sum())
                day_cost += rebal_cost
                cash = before - rebal_cost - float(target.sum())
                if cash < -1e-5:
                    raise RuntimeError("Tiền mặt bị âm sau tái cân bằng.")
                cash = max(float(cash), 0.0)
                active = target[target > 1e-9]
                holdings = active / op.reindex(active.index)

                # Nếu một mã vừa bị bán hoàn toàn thì gỡ khỏi pending_exits
                pending_exits = [t for t in pending_exits if t in holdings.index]

                if keep_details:
                    scores = (
                        selected.set_index("ticker")["score"]
                        if not selected.empty
                        else pd.Series(dtype=float)
                    )
                    for ticker in all_names:
                        rebals.append(
                            {
                                "signal_date": signal_day,
                                "execution_date": day,
                                "ticker": ticker,
                                "score": float(scores.get(ticker, np.nan)),
                                "prior_weight": float(old_value[ticker] / before),
                                "target_weight": float(w[ticker]),
                                "method": method,
                                "cash_weight": float(cash / net) if net > 0 else 1.0,
                                "unfilled_buy": bool(ticker in missing_buy),
                            }
                        )
                        if abs(trade_values[ticker]) > 1e-9:
                            trades.append(
                                {
                                    "date": day,
                                    "signal_date": signal_day,
                                    "ticker": ticker,
                                    "side": "BUY" if trade_values[ticker] > 0 else "SELL",
                                    "value": float(abs(trade_values[ticker])),
                                    "open_price": float(op[ticker]),
                                    "quantity": float(abs(trade_values[ticker]) / op[ticker]),
                                    "cost": float(abs(trade_values[ticker]) * self.cost_rate),
                                    "method": method,
                                }
                            )
                    if len(all_names) == 0:
                        rebals.append(
                            {
                                "signal_date": signal_day,
                                "execution_date": day,
                                "ticker": "CASH",
                                "score": np.nan,
                                "prior_weight": 0.0,
                                "target_weight": 1.0,
                                "cash_weight": 1.0,
                                "method": method,
                                "unfilled_buy": False,
                            }
                        )
                turnover = float(trade_values.abs().sum() / before)
            else:
                turnover = 0.0
                if blocked and keep_details:
                    rebals.append(
                        {
                            "signal_date": self.schedule[day],
                            "execution_date": day,
                            "ticker": "BLOCKED",
                            "score": np.nan,
                            "prior_weight": np.nan,
                            "target_weight": np.nan,
                            "cash_weight": np.nan,
                            "method": method,
                            "unfilled_buy": False,
                            "reason": "Cổ phiếu đang nắm giữ có Volume = 0; tạm hoãn tái cân bằng",
                        }
                    )

            marks = self.closes.loc[day].reindex(holdings.index)
            if marks.isna().any():
                raise ValueError(
                    f"Thiếu giá Close của mã đang nắm giữ tại ngày {day.date()}."
                )
            equity = float(cash + (holdings * marks).sum())
            daily.append(
                {
                    "date": day,
                    "equity": equity,
                    "cash": cash,
                    "cost": day_cost,
                    "turnover": turnover,
                    "holdings": int(len(holdings)),
                    "blocked_rebalance": bool(blocked),
                }
            )

        curve = pd.DataFrame(daily).set_index("date")
        curve["return"] = curve["equity"].pct_change()
        curve.iloc[0, curve.columns.get_loc("return")] = (
            curve["equity"].iloc[0] / self.initial_cash - 1.0
        )
        peak = curve["equity"].cummax().clip(lower=self.initial_cash)
        curve["drawdown"] = curve["equity"] / peak - 1.0
        return curve, pd.DataFrame(rebals), pd.DataFrame(trades)

    def metrics(self, curve: pd.DataFrame) -> Dict[str, float]:
        r = curve["return"]
        rf_daily = (1.0 + self.risk_free_annual) ** (1.0 / 252.0) - 1.0
        excess = r - rf_daily
        sigma = float(r.std(ddof=1)) if len(r) > 1 else 0.0
        sharpe = (
            float(np.sqrt(252.0) * excess.mean() / sigma) if sigma > 0 else np.nan
        )
        total = float(curve["equity"].iloc[-1] / self.initial_cash - 1.0)
        cagr = float((1.0 + total) ** (252.0 / len(curve)) - 1.0) if total > -1 else -1.0
        return {
            "Return": total,
            "CAGR": cagr,
            "Volatility": float(sigma * np.sqrt(252.0)),
            "Sharpe": sharpe,
            "MaxDrawdown": float(curve["drawdown"].min()),
            "TotalCost": float(curve["cost"].sum()),
            "TotalTurnover": float(curve["turnover"].sum()),
            "AvgHoldings": float(curve["holdings"].mean()),
            "InvestedDays": int(curve["holdings"].gt(0).sum()),
            "BlockedRebalances": int(curve["blocked_rebalance"].sum()),
        }


# ==============================================================================
# 4. KIỂM ĐỊNH & XUẤT EXCEL
# ==============================================================================
def run_integrity_checks(
    engine: PortfolioEngine,
    cfg: Config,
    test_start: pd.Timestamp,
    test_curve: pd.DataFrame,
    test_rebals: pd.DataFrame,
    train_trades: pd.DataFrame,
    test_trades: pd.DataFrame,
    equal_trades: pd.DataFrame,
) -> List[Dict[str, str]]:
    checks = []
    active_max_w = engine.effective_max_weight(cfg)

    ok_start = bool(test_curve.index.min() >= pd.Timestamp(test_start))
    checks.append(
        {
            "name": "Ngày bắt đầu ngoài mẫu (Out-of-Sample)",
            "status": "PASS" if ok_start else "FAIL",
            "detail": f"Ngày đầu test_curve = {test_curve.index.min().date()} (>= {pd.Timestamp(test_start).date()})",
        }
    )

    ok_cash = bool((test_curve["cash"] >= -1e-6).all())
    checks.append(
        {
            "name": "Tiền mặt không âm",
            "status": "PASS" if ok_cash else "FAIL",
            "detail": f"Tiền mặt thấp nhất = {test_curve['cash'].min():,.2f}",
        }
    )

    ok_holdings = bool((test_curve["holdings"] <= cfg.top_n).all())
    checks.append(
        {
            "name": f"Số mã nắm giữ <= Top N ({cfg.top_n})",
            "status": "PASS" if ok_holdings else "FAIL",
            "detail": f"Tối đa {int(test_curve['holdings'].max())} mã nắm giữ đồng thời.",
        }
    )

    if not test_rebals.empty:
        ok_la = bool((test_rebals["signal_date"] < test_rebals["execution_date"]).all())
        checks.append(
            {
                "name": "Không Look-ahead Bias (signal_date < execution_date)",
                "status": "PASS" if ok_la else "FAIL",
                "detail": "Tất cả lệnh tái cân bằng đều phát sinh tín hiệu trước ngày khớp lệnh.",
            }
        )

        noncash = test_rebals[~test_rebals["ticker"].isin(["CASH", "BLOCKED"])]
        if not noncash.empty:
            max_seen = float(noncash["target_weight"].max())
            ok_cap = max_seen <= active_max_w + 1e-6
            checks.append(
                {
                    "name": f"Trần tỷ trọng <= {active_max_w * 100:.1f}%",
                    "status": "PASS" if ok_cap else "FAIL",
                    "detail": f"Tỷ trọng mục tiêu cao nhất ghi nhận: {max_seen * 100:.2f}%.",
                }
            )

            sum_ok = True
            worst_diff = 0.0
            for _, grp in noncash.groupby("execution_date"):
                eff_sum = float(grp["target_weight"].sum() + grp["cash_weight"].iloc[0])
                diff = abs(eff_sum - 1.0)
                worst_diff = max(worst_diff, diff)
                if eff_sum > 1.0 + 1e-5:
                    sum_ok = False
                if not grp["unfilled_buy"].any() and diff >= 1e-2:
                    sum_ok = False
            checks.append(
                {
                    "name": "Tổng tỷ trọng cổ phiếu + tiền mặt = 100%",
                    "status": "PASS" if sum_ok else "WARN",
                    "detail": f"Sai lệch lớn nhất so với 100%: {worst_diff * 100:.4f}%.",
                }
            )
        else:
            checks.append(
                {
                    "name": "Trần tỷ trọng & Tổng phân bổ",
                    "status": "WARN",
                    "detail": "Không phát sinh mua cổ phiếu nào trong kỳ Test (danh mục giữ 100% tiền mặt).",
                }
            )
    else:
        checks.append(
            {
                "name": "Lịch tái cân bằng",
                "status": "WARN",
                "detail": "Không có bản ghi tái cân bằng trong kỳ Test.",
            }
        )

    if engine.volumes is not None:
        all_ok = True
        zero_vol_trades = 0
        for logs in [train_trades, test_trades, equal_trades]:
            if not logs.empty:
                for row in logs.itertuples():
                    if engine.volumes.at[row.date, row.ticker] <= 0:
                        all_ok = False
                        zero_vol_trades += 1
        checks.append(
            {
                "name": "Thanh khoản giao dịch (Volume > 0)",
                "status": "PASS" if all_ok else "FAIL",
                "detail": "Tất cả giao dịch phát sinh ở các phiên có thanh khoản."
                if all_ok
                else f"Phát hiện {zero_vol_trades} giao dịch có Volume = 0.",
            }
        )
    else:
        checks.append(
            {
                "name": "Thanh khoản giao dịch (Volume)",
                "status": "WARN",
                "detail": "File dữ liệu không có cột Volume; bỏ qua kiểm tra thanh khoản.",
            }
        )

    return checks


def build_excel_report(
    summary: pd.DataFrame,
    best_cfg: Config,
    grid_results: pd.DataFrame,
    train_curve: pd.DataFrame,
    test_curve: pd.DataFrame,
    equal_curve: pd.DataFrame,
    train_rebals: pd.DataFrame,
    train_trades: pd.DataFrame,
    test_rebals: pd.DataFrame,
    test_trades: pd.DataFrame,
    equal_rebals: pd.DataFrame,
    equal_trades: pd.DataFrame,
    meta: Dict,
) -> bytes:
    config_table = pd.DataFrame(
        [
            {
                **asdict(best_cfg),
                "demo": meta["demo"],
                "exit_mode": meta["exit_mode"],
                "allow_notebook_cap_35": meta["allow_notebook_cap_35"],
                "initial_cash": meta["initial_cash"],
                "cost_rate": meta["cost_rate"],
                "risk_free": meta["risk_free"],
                "train_start": meta["train_start"],
                "train_end": meta["train_end"],
                "test_start": meta["test_start"],
                "test_end": meta["test_end"],
                "membership_history": meta["membership_history"],
            }
        ]
    )

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary")
        config_table.to_excel(writer, sheet_name="Config", index=False)
        grid_results.replace([np.inf, -np.inf], np.nan).to_excel(
            writer, sheet_name="Training_Grid", index=False
        )
        train_curve.to_excel(writer, sheet_name="Train_Equity")
        test_curve.to_excel(writer, sheet_name="Test_Equity")
        equal_curve.to_excel(writer, sheet_name="Equal_Equity")
        test_rebals.to_excel(writer, sheet_name="Test_Weights", index=False)
        test_trades.to_excel(writer, sheet_name="Test_Trades", index=False)
        train_rebals.to_excel(writer, sheet_name="Train_Weights", index=False)
        train_trades.to_excel(writer, sheet_name="Train_Trades", index=False)
        equal_rebals.to_excel(writer, sheet_name="Equal_Weights", index=False)
        equal_trades.to_excel(writer, sheet_name="Equal_Trades", index=False)
    buffer.seek(0)
    return buffer.getvalue()


# ==============================================================================
# 5. HÀM VẼ BIỂU ĐỒ PLOTLY
# ==============================================================================
def plot_equity_and_drawdown(
    test_curve: pd.DataFrame,
    equal_curve: pd.DataFrame,
    initial_cash: float,
    demo_mode: bool,
    train_curve: Optional[pd.DataFrame] = None,
) -> go.Figure:
    prefix = "[DEMO] " if demo_mode else ""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.66, 0.34],
        subplot_titles=(
            f"{prefix}Đường cong giá trị danh mục (Base = 100)",
            "Sụt giảm tối đa — Drawdown (%)",
        ),
    )

    if train_curve is not None:
        fig.add_trace(
            go.Scatter(
                x=train_curve.index,
                y=train_curve["equity"] / initial_cash * 100.0,
                mode="lines",
                name="Train Min Variance",
                line=dict(color=PLOT_COLORS["train"], width=2, dash="dot"),
                hovertemplate="Ngày: %{x|%Y-%m-%d}<br>Equity: %{y:.2f}<extra>Train Min Var</extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=train_curve.index,
                y=train_curve["drawdown"] * 100.0,
                mode="lines",
                name="Train DD",
                line=dict(color=PLOT_COLORS["train"], width=1.4, dash="dot"),
                showlegend=False,
                hovertemplate="Ngày: %{x|%Y-%m-%d}<br>DD: %{y:.2f}%<extra>Train</extra>",
            ),
            row=2,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=test_curve.index,
            y=test_curve["equity"] / initial_cash * 100.0,
            mode="lines",
            name="Test Min Variance",
            line=dict(color=PLOT_COLORS["min_var"], width=2.6),
            hovertemplate="Ngày: %{x|%Y-%m-%d}<br>Equity: %{y:.2f}<extra>Min Variance</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equal_curve.index,
            y=equal_curve["equity"] / initial_cash * 100.0,
            mode="lines",
            name="Test Equal Weight",
            line=dict(color=PLOT_COLORS["equal"], width=2.1, dash="dash"),
            hovertemplate="Ngày: %{x|%Y-%m-%d}<br>Equity: %{y:.2f}<extra>Equal Weight</extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=test_curve.index,
            y=test_curve["drawdown"] * 100.0,
            mode="lines",
            name="DD Min Variance",
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.14)",
            line=dict(color=PLOT_COLORS["min_var"], width=1.8),
            showlegend=False,
            hovertemplate="Ngày: %{x|%Y-%m-%d}<br>DD: %{y:.2f}%<extra>Min Variance</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equal_curve.index,
            y=equal_curve["drawdown"] * 100.0,
            mode="lines",
            name="DD Equal Weight",
            line=dict(color=PLOT_COLORS["equal"], width=1.5, dash="dash"),
            showlegend=False,
            hovertemplate="Ngày: %{x|%Y-%m-%d}<br>DD: %{y:.2f}%<extra>Equal Weight</extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=560,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=60, b=30),
        template="plotly_white",
    )
    fig.update_yaxes(title_text="Chỉ số (Base 100)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    return fig


def plot_monthly_heatmap(curve: pd.DataFrame, title: str) -> go.Figure:
    monthly_eq = curve["equity"].resample("ME").last()
    monthly_ret = monthly_eq.pct_change()
    if len(monthly_ret) > 0:
        monthly_ret.iloc[0] = (
            monthly_eq.iloc[0] / curve["equity"].iloc[0] - 1.0
            if curve["equity"].iloc[0] > 0
            else 0.0
        )
    df_m = monthly_ret.to_frame("ret")
    df_m["Year"] = df_m.index.year
    df_m["Month"] = df_m.index.month
    pivot = df_m.pivot(index="Year", columns="Month", values="ret") * 100.0
    pivot = pivot.reindex(columns=list(range(1, 13)))
    month_labels = [f"T{m}" for m in range(1, 13)]

    z = pivot.to_numpy()
    text = np.where(np.isnan(z), "", np.vectorize(lambda v: f"{v:+.2f}%")(z))

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=month_labels,
            y=[str(y) for y in pivot.index],
            text=text,
            texttemplate="%{text}",
            colorscale="RdYlGn",
            zmid=0.0,
            colorbar=dict(title="%"),
            hovertemplate="Năm %{y} - %{x}: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        height=max(220, 90 + 48 * len(pivot.index)),
        margin=dict(l=40, r=20, t=50, b=30),
        template="plotly_white",
    )
    return fig


def plot_allocation_over_time(rebals: pd.DataFrame) -> Optional[go.Figure]:
    if rebals.empty:
        return None
    df = rebals[rebals["ticker"] != "BLOCKED"].copy()
    if df.empty:
        return None

    rows = []
    for exec_date, grp in df.groupby("execution_date"):
        non_cash = grp[grp["ticker"] != "CASH"]
        for _, r in non_cash.iterrows():
            if r["target_weight"] > 1e-6:
                rows.append(
                    {
                        "execution_date": exec_date.strftime("%Y-%m-%d"),
                        "ticker": r["ticker"],
                        "weight": r["target_weight"] * 100.0,
                    }
                )
        cash_w = float(grp["cash_weight"].iloc[0]) * 100.0
        rows.append(
            {
                "execution_date": exec_date.strftime("%Y-%m-%d"),
                "ticker": "CASH",
                "weight": cash_w,
            }
        )
    plot_df = pd.DataFrame(rows)
    fig = px.bar(
        plot_df,
        x="execution_date",
        y="weight",
        color="ticker",
        title="Phân bổ tỷ trọng mục tiêu qua các kỳ tái cân bằng (%)",
        labels={"execution_date": "Ngày khớp lệnh", "weight": "Tỷ trọng (%)", "ticker": "Mã"},
        color_discrete_map={"CASH": PLOT_COLORS["cash"]},
        template="plotly_white",
    )
    fig.update_layout(
        barmode="stack",
        height=380,
        margin=dict(l=40, r=20, t=50, b=40),
        yaxis=dict(range=[0, 102]),
    )
    return fig


def plot_stock_signals(
    ticker: str,
    closes: pd.DataFrame,
    ind: Dict[str, pd.DataFrame],
    cfg: Config,
    trades: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> go.Figure:
    mask = (closes.index >= start_date) & (closes.index <= end_date)
    c = closes.loc[mask, ticker]
    sma_s = ind["sma_s"].loc[mask, ticker]
    sma_l = ind["sma_l"].loc[mask, ticker]
    rsi = ind["rsi"].loc[mask, ticker]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            f"{ticker} — Giá đóng cửa & Đường SMA ({cfg.sma_short}/{cfg.sma_long})",
            f"RSI({cfg.rsi_period}) Wilder & Các ngưỡng tín hiệu",
        ),
    )

    fig.add_trace(
        go.Scatter(x=c.index, y=c, name="Close", line=dict(color="#1e293b", width=2)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sma_s.index,
            y=sma_s,
            name=f"SMA{cfg.sma_short}",
            line=dict(color="#2563eb", width=1.6),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sma_l.index,
            y=sma_l,
            name=f"SMA{cfg.sma_long}",
            line=dict(color="#f97316", width=1.6),
        ),
        row=1,
        col=1,
    )

    if not trades.empty:
        tk_trades = trades[
            (trades["ticker"] == ticker)
            & (trades["date"] >= start_date)
            & (trades["date"] <= end_date)
        ]
        buys = tk_trades[tk_trades["side"] == "BUY"]
        sells = tk_trades[tk_trades["side"].isin(["SELL", "SELL_EXIT"])]
        if not buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=buys["date"],
                    y=buys["open_price"],
                    mode="markers",
                    name="Điểm MUA",
                    marker=dict(symbol="triangle-up", size=12, color="#10b981"),
                ),
                row=1,
                col=1,
            )
        if not sells.empty:
            fig.add_trace(
                go.Scatter(
                    x=sells["date"],
                    y=sells["open_price"],
                    mode="markers",
                    name="Điểm BÁN / EXIT",
                    marker=dict(symbol="triangle-down", size=12, color="#ef4444"),
                ),
                row=1,
                col=1,
            )

    fig.add_trace(
        go.Scatter(x=rsi.index, y=rsi, name=f"RSI({cfg.rsi_period})", line=dict(color="#7c3aed", width=1.8)),
        row=2,
        col=1,
    )
    fig.add_hline(
        y=cfg.rsi_pullback_thresh,
        line_dash="dot",
        line_color="#10b981",
        annotation_text=f"Pullback ({cfg.rsi_pullback_thresh:.0f})",
        row=2,
        col=1,
    )
    fig.add_hline(
        y=cfg.rsi_recovery_thresh,
        line_dash="dash",
        line_color="#2563eb",
        annotation_text=f"Recovery ({cfg.rsi_recovery_thresh:.0f})",
        row=2,
        col=1,
    )
    fig.add_hline(
        y=cfg.rsi_exit_thresh,
        line_dash="dashdot",
        line_color="#ef4444",
        annotation_text=f"Exit ({cfg.rsi_exit_thresh:.0f})",
        row=2,
        col=1,
    )

    fig.update_layout(
        height=560,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=60, b=30),
        template="plotly_white",
    )
    fig.update_yaxes(title_text="Giá", row=1, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    return fig


def kpi_card_html(label: str, value: str, delta: str = "", color: str = "") -> str:
    val_style = f"color:{color};" if color else ""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" style="{val_style}">{value}</div>'
        f"{delta_html}"
        f"</div>"
    )


def format_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["Return", "CAGR", "Volatility", "MaxDrawdown", "TotalTurnover"]:
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—")
    for col in ["Sharpe", "AvgHoldings"]:
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{v:.4f}" if pd.notna(v) else "—")
    if "TotalCost" in out.columns:
        out["TotalCost"] = out["TotalCost"].map(lambda v: f"{v:,.2f}" if pd.notna(v) else "—")
    for col in ["InvestedDays", "BlockedRebalances"]:
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{int(v)}" if pd.notna(v) else "—")
    return out


# ==============================================================================
# 6. THANH ĐIỀU KHIỂN SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown("## ⚙️ Cấu hình Hệ thống")

    with st.expander("1. Nguồn dữ liệu", expanded=True):
        source_mode = st.radio(
            "Chọn nguồn dữ liệu",
            options=["Dữ liệu Demo (mô phỏng)", "Tải lên file CSV"],
            index=0,
            help="Dùng dữ liệu Demo để kiểm thử nhanh, hoặc tải lên HOSE_2020_2023.csv của bạn.",
        )
        uploaded_csv = None
        uploaded_membership = None
        date_fmt_choice = "Tự động phát hiện"
        custom_date_fmt = ""
        price_col_choice = "Tự động nhận diện"

        if source_mode == "Tải lên file CSV":
            uploaded_csv = st.file_uploader(
                "Tải file CSV giá cổ phiếu",
                type=["csv"],
                help="Cần cột: date, ticker, open/close hoặc adj_open/adj_close, volume (tùy chọn).",
            )
            date_fmt_choice = st.selectbox(
                "Định dạng ngày (DATE_FORMAT)",
                options=["Tự động phát hiện", "%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y", "Tùy chỉnh"],
                index=1,
                help="Notebook gốc dùng `%m/%d/%Y` cho file HOSE_2020_2023.csv.",
            )
            if date_fmt_choice == "Tùy chỉnh":
                custom_date_fmt = st.text_input("Nhập định dạng strptime", value="%m/%d/%Y")

            price_col_choice = st.selectbox(
                "Cột giá sử dụng",
                options=[
                    "Tự động nhận diện",
                    "Giá điều chỉnh (adj_open/adj_close)",
                    "Giá gốc (open/close)",
                ],
                index=0,
            )

            uploaded_membership = st.file_uploader(
                "File Membership lịch sử (tùy chọn)",
                type=["csv"],
                help="Nếu có lịch sử thành viên rổ chỉ số (date, ticker) để tránh survivorship bias.",
            )

    with st.expander("2. Vốn, Phí & Chiến lược thoát lệnh", expanded=True):
        initial_cash = st.number_input(
            "Vốn ban đầu (INITIAL_CASH)",
            min_value=10_000,
            max_value=1_000_000_000_000,
            value=1_000_000,
            step=100_000,
            format="%d",
        )
        cost_rate_pct = st.number_input(
            "Phí giao dịch mỗi chiều (%)",
            min_value=0.0,
            max_value=5.0,
            value=0.15,
            step=0.05,
            format="%.2f",
            help="0.15% tương đương COST_RATE = 0.0015 trong notebook.",
        )
        rf_pct = st.number_input(
            "Lãi suất phi rủi ro năm (%)",
            min_value=0.0,
            max_value=20.0,
            value=0.0,
            step=0.5,
            format="%.2f",
        )
        train_ratio = st.slider(
            "Tỷ lệ dữ liệu Training (TRAIN_RATIO)",
            min_value=0.50,
            max_value=0.85,
            value=0.70,
            step=0.05,
        )
        exit_mode = st.selectbox(
            "Chế độ thoát lệnh (EXIT_MODE)",
            options=["C", "A", "B"],
            format_func=lambda k: EXIT_MODE_LABELS[k],
            index=0,
        )

    with st.expander("3. Tham số cơ sở (Base Config)", expanded=False):
        c1, c2 = st.columns(2)
        base_rsi_period = c1.number_input("RSI period", 5, 50, 14, 1)
        base_pullback_lb = c2.number_input("Pullback lookback", 2, 30, 10, 1)

        c3, c4 = st.columns(2)
        base_sma_short = c3.number_input("SMA ngắn", 10, 120, 50, 5)
        base_sma_long = c4.number_input("SMA dài", 50, 300, 200, 10)

        c5, c6 = st.columns(2)
        base_rsi_pullback = c5.number_input("Ngưỡng Pullback", 10.0, 60.0, 40.0, 1.0)
        base_rsi_recovery = c6.number_input("Ngưỡng Recovery", 20.0, 70.0, 45.0, 1.0)

        base_rsi_exit = st.number_input("Ngưỡng Exit RSI", 20.0, 80.0, 50.0, 1.0)
        base_weight_rsi = st.slider("Trọng số xếp hạng RSI (weight_rsi)", 0.0, 1.0, 0.5, 0.05)

        c7, c8 = st.columns(2)
        base_top_n = c7.number_input("Top N mã", 2, 10, 5, 1)
        base_lookback = c8.number_input("Covariance lookback", 30, 252, 126, 21)

        base_max_weight = st.slider("Trần tỷ trọng tối đa (max_weight)", 0.10, 1.00, 0.25, 0.05)
        allow_notebook_cap_35 = st.checkbox(
            "Cho phép nới trần tối thiểu 35% (giống Notebook gốc)",
            value=False,
            help=(
                "Trong notebook gốc, `optimize_weights` đặt `adjusted_max_weight = max(max_weight, 0.35)` "
                "để tạo không gian tối ưu hóa khi ít mã vượt lọc. Mặc định ứng dụng giữ đúng `max_weight` bạn chọn."
            ),
        )

    with st.expander("4. Tối ưu hóa Grid Search", expanded=False):
        run_grid_search = st.checkbox("Chạy Grid Search trên tập Training", value=True)
        grid_sma_short = st.multiselect(
            "SMA ngắn (Grid)", [20, 30, 40, 50, 60], default=[40, 50]
        )
        grid_sma_long = st.multiselect(
            "SMA dài (Grid)", [100, 120, 150, 200, 250], default=[150, 200]
        )
        grid_rsi_pullback = st.multiselect(
            "RSI Pullback (Grid)", [30.0, 35.0, 40.0, 45.0], default=[35.0, 40.0]
        )
        grid_rsi_recovery = st.multiselect(
            "RSI Recovery (Grid)", [40.0, 45.0, 50.0, 55.0], default=[45.0]
        )
        grid_pullback_lb = st.multiselect(
            "Pullback lookback (Grid)", [5, 10, 15, 20], default=[10]
        )
        grid_max_weight = st.multiselect(
            "Max weight (Grid)", [0.20, 0.25, 0.30, 0.35], default=[0.20, 0.25]
        )
        grid_lookback = st.multiselect(
            "Covariance lookback (Grid)", [63, 126, 189, 252], default=[126]
        )

        # Đếm số tổ hợp dự kiến
        if run_grid_search:
            n_combos = (
                max(1, len(grid_sma_short))
                * max(1, len(grid_sma_long))
                * max(1, len(grid_rsi_pullback))
                * max(1, len(grid_rsi_recovery))
                * max(1, len(grid_pullback_lb))
                * max(1, len(grid_max_weight))
                * max(1, len(grid_lookback))
            )
            st.caption(f"Số tổ hợp Grid dự kiến: **{n_combos}** cấu hình.")
            if n_combos > 96:
                st.warning("Số tổ hợp khá lớn; thời gian chạy có thể lâu trên Streamlit Cloud.")

    run_clicked = st.button("🚀 Chạy tối ưu hóa & Backtest", type="primary", width="stretch")


# ==============================================================================
# 7. ĐỌC DỮ LIỆU & KIỂM TRA HỢP LỆ
# ==============================================================================
demo_mode = source_mode == "Dữ liệu Demo (mô phỏng)"

if demo_mode:
    raw_df = make_demo_data()
    data = raw_df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data_meta = {"price_type": "Open / Close (giả định)", "has_volume": True}
    membership = None
else:
    if uploaded_csv is None:
        st.markdown(
            """
            <div class="hero-box">
                <div class="hero-title">📈 Tối ưu hóa Danh mục Đầu tư — RSI Pullback + SMA Trend Filter → Minimum Variance</div>
                <div class="hero-subtitle">Nền tảng Web App định lượng trên Streamlit: sàng lọc cổ phiếu, tối ưu hóa tỷ trọng Ledoit-Wolf Minimum Variance, Grid Search & Backtest ngoài mẫu không Look-ahead Bias.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info(
            "👈 Vui lòng tải lên file CSV dữ liệu giá (ví dụ `HOSE_2020_2023.csv`) ở thanh bên trái, "
            "hoặc chuyển sang **Dữ liệu Demo (mô phỏng)** để trải nghiệm ngay."
        )
        c_left, c_right = st.columns([1.4, 1])
        with c_left:
            st.markdown("#### Định dạng CSV yêu cầu")
            st.markdown(
                """
                - Bắt buộc: `date`, `ticker`, và cặp cột `open`, `close` (hoặc `adj_open`, `adj_close`).
                - Khuyến nghị: `volume` (để kiểm tra thanh khoản, bỏ qua mã có khối lượng giao dịch bằng 0).
                - Định dạng ngày mặc định của `HOSE_2020_2023.csv`: `%m/%d/%Y` (ứng dụng hỗ trợ tự động nhận diện).
                - Không có giá trị thiếu, giá `<= 0`, khối lượng `< 0` hoặc trùng lặp cặp (`date`, `ticker`).
                """
            )
            sample_csv = make_demo_data().to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ Tải file CSV mẫu để tham khảo",
                data=sample_csv,
                file_name="demo_stock_data.csv",
                mime="text/csv",
            )
        with c_right:
            st.markdown("#### Xem trước cấu trúc dữ liệu mẫu")
            st.dataframe(make_demo_data().head(8), width="stretch", hide_index=True)
        st.stop()

    try:
        date_fmt = None
        if date_fmt_choice == "Tùy chỉnh":
            date_fmt = custom_date_fmt.strip() or None
        elif date_fmt_choice != "Tự động phát hiện":
            date_fmt = date_fmt_choice

        adj_mode = "auto"
        if price_col_choice.startswith("Giá điều chỉnh"):
            adj_mode = "adj"
        elif price_col_choice.startswith("Giá gốc"):
            adj_mode = "raw"

        raw_uploaded = pd.read_csv(uploaded_csv, encoding="utf-8-sig", low_memory=False)
        data, data_meta = prepare_data(raw_uploaded, date_format=date_fmt, adjusted_mode=adj_mode)
    except Exception as exc:
        st.error(f"❌ Lỗi khi đọc file CSV giá: {exc}")
        st.stop()

    membership = None
    if uploaded_membership is not None:
        try:
            raw_mem = pd.read_csv(uploaded_membership, encoding="utf-8-sig")
            membership = parse_membership(raw_mem)
        except Exception as exc:
            st.error(f"❌ Lỗi khi đọc file Membership: {exc}")
            st.stop()

# Kiểm tra Base Config
if base_sma_short >= base_sma_long:
    st.error("❌ Tham số không hợp lệ: `SMA ngắn` phải nhỏ hơn `SMA dài`.")
    st.stop()

closes = data.pivot(index="date", columns="ticker", values="Close").sort_index()
opens = data.pivot(index="date", columns="ticker", values="Open").reindex_like(closes)
volumes = (
    data.pivot(index="date", columns="ticker", values="Volume").reindex_like(closes)
    if "Volume" in data.columns
    else None
)
dates = closes.index

base_cfg = Config(
    rsi_period=int(base_rsi_period),
    sma_short=int(base_sma_short),
    sma_long=int(base_sma_long),
    rsi_pullback_thresh=float(base_rsi_pullback),
    rsi_recovery_thresh=float(base_rsi_recovery),
    pullback_lookback=int(base_pullback_lb),
    rsi_exit_thresh=float(base_rsi_exit),
    weight_rsi=float(base_weight_rsi),
    top_n=int(base_top_n),
    max_weight=float(base_max_weight),
    lookback=int(base_lookback),
)

# ==============================================================================
# 8. HEADER BANNER
# ==============================================================================
badge_src = (
    '<span class="badge badge-demo">⚠️ DỮ LIỆU DEMO GIẢ ĐỊNH</span>'
    if demo_mode
    else '<span class="badge badge-real">✓ DỮ LIỆU THỰC (CSV)</span>'
)
badge_dates = f'<span class="badge badge-info">{dates.min().date()} → {dates.max().date()}</span>'
badge_size = f'<span class="badge badge-info">{len(dates)} phiên · {closes.shape[1]} mã</span>'
badge_exit = f'<span class="badge badge-info">Exit Mode: {exit_mode}</span>'

st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">📈 Tối ưu hóa Danh mục Đầu tư — RSI-SMA Minimum Variance</div>
        <div class="hero-subtitle">
            Quy trình: Lọc xu hướng SMA & RSI Pullback/Recovery → Chấm điểm Top {base_cfg.top_n} →
            Tối ưu Minimum Variance (Ledoit-Wolf) → Tái cân bằng hàng tháng (Open T+1) → Backtest ngoài mẫu & Đối chứng Equal Weight.
        </div>
        <div>{badge_src}{badge_dates}{badge_size}{badge_exit}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Tính chia Train / Test
grid_dict = {
    "rsi_period": [int(base_rsi_period)],
    "sma_short": [int(x) for x in (grid_sma_short or [base_sma_short])],
    "sma_long": [int(x) for x in (grid_sma_long or [base_sma_long])],
    "rsi_pullback_thresh": [float(x) for x in (grid_rsi_pullback or [base_rsi_pullback])],
    "rsi_recovery_thresh": [float(x) for x in (grid_rsi_recovery or [base_rsi_recovery])],
    "pullback_lookback": [int(x) for x in (grid_pullback_lb or [base_pullback_lb])],
    "max_weight": [float(x) for x in (grid_max_weight or [base_max_weight])],
    "lookback": [int(x) for x in (grid_lookback or [base_lookback])],
}

max_sma_l_needed = max(grid_dict["sma_long"]) if run_grid_search else base_cfg.sma_long
max_lb_needed = max(grid_dict["lookback"]) if run_grid_search else base_cfg.lookback
warmup = max(252, max_lb_needed + 1, max_sma_l_needed + 1)

if len(dates) < warmup + 126:
    st.error(
        f"❌ Dữ liệu quá ngắn ({len(dates)} phiên). Cần tối thiểu **{warmup + 126}** phiên "
        f"(warm-up {warmup} phiên + ít nhất 126 phiên đánh giá). "
        "Bạn có thể giảm `SMA dài` hoặc `Covariance lookback`."
    )
    st.stop()

evaluation_dates = dates[warmup:]
months = evaluation_dates.to_period("M").unique()
split_idx = int(len(months) * train_ratio)
if not (2 <= split_idx <= len(months) - 2):
    st.error("❌ Không đủ số tháng để chia Training và Test. Hãy điều chỉnh `TRAIN_RATIO`.")
    st.stop()

train_start = evaluation_dates[0]
train_end = evaluation_dates[evaluation_dates.to_period("M") == months[split_idx - 1]][-1]
test_start = evaluation_dates[evaluation_dates.to_period("M") == months[split_idx]][0]
test_end = evaluation_dates[-1]

# ==============================================================================
# 9. CHẠY MÔ HÌNH (GRID SEARCH + BACKTEST)
# ==============================================================================
def build_configs(base: Config, grid: Dict[str, list], do_grid: bool) -> List[Config]:
    cfgs = [base]
    seen = {base}
    if do_grid:
        keys = list(grid.keys())
        for vals in itertools.product(*(grid[k] for k in keys)):
            params = dict(zip(keys, vals))
            if params["sma_short"] >= params["sma_long"]:
                continue
            cand = replace(base, **params)
            if cand not in seen:
                seen.add(cand)
                cfgs.append(cand)
    return cfgs


engine = PortfolioEngine(
    closes=closes,
    opens=opens,
    volumes=volumes,
    membership=membership,
    initial_cash=initial_cash,
    cost_rate=cost_rate_pct / 100.0,
    risk_free_annual=rf_pct / 100.0,
    exit_mode=exit_mode,
    allow_notebook_cap_35=allow_notebook_cap_35,
)

# Khóa trạng thái chạy để tái sử dụng mượt mà khi người dùng đổi tab/chart
run_signature = (
    demo_mode,
    uploaded_csv.name if uploaded_csv is not None else "",
    uploaded_csv.size if uploaded_csv is not None else 0,
    len(data),
    str(dates.min()),
    str(dates.max()),
    tuple(closes.columns),
    uploaded_membership.name if uploaded_membership is not None else "",
    initial_cash,
    cost_rate_pct,
    rf_pct,
    train_ratio,
    exit_mode,
    allow_notebook_cap_35,
    asdict(base_cfg),
    run_grid_search,
    tuple((k, tuple(v)) for k, v in grid_dict.items()),
)

if run_clicked or st.session_state.get("last_signature") != run_signature:
    configs = build_configs(base_cfg, grid_dict, run_grid_search)
    search_rows = []
    best_cfg: Optional[Config] = None
    best_score = -np.inf

    progress_bar = st.progress(0, text="Đang chạy tối ưu hóa danh mục trên tập Training...")
    total_cfgs = len(configs)
    for i, cfg in enumerate(configs, 1):
        try:
            curve, _, _ = engine.backtest(cfg, train_start, train_end, method="min_variance", keep_details=False)
            m = engine.metrics(curve)
            score = (
                m["Sharpe"]
                if (m["InvestedDays"] > 0 and np.isfinite(m["Sharpe"]))
                else -np.inf
            )
            search_rows.append({**asdict(cfg), **m, "objective": score})
            if score > best_score:
                best_cfg, best_score = cfg, score
        except Exception as exc:
            search_rows.append({**asdict(cfg), "objective": -np.inf, "error": str(exc)})
        progress_bar.progress(
            i / total_cfgs,
            text=f"Đang kiểm định cấu hình {i}/{total_cfgs} | Best Sharpe = {best_score:.4f}"
            if np.isfinite(best_score)
            else f"Đang kiểm định cấu hình {i}/{total_cfgs}...",
        )
    progress_bar.empty()

    grid_results = pd.DataFrame(search_rows).sort_values("objective", ascending=False).reset_index(drop=True)
    no_signal_fallback = False
    if best_cfg is None:
        best_cfg = base_cfg
        no_signal_fallback = True

    with st.spinner("Đang chạy backtest chi tiết In-Sample & Out-of-Sample..."):
        train_curve, train_rebals, train_trades = engine.backtest(
            best_cfg, train_start, train_end, method="min_variance", keep_details=True
        )
        test_curve, test_rebals, test_trades = engine.backtest(
            best_cfg, test_start, test_end, method="min_variance", keep_details=True
        )
        equal_curve, equal_rebals, equal_trades = engine.backtest(
            best_cfg, test_start, test_end, method="equal", keep_details=True
        )
        summary = pd.DataFrame(
            {
                "Training Min Variance": engine.metrics(train_curve),
                "Test Min Variance": engine.metrics(test_curve),
                "Test Equal Weight": engine.metrics(equal_curve),
            }
        ).T
        checks = run_integrity_checks(
            engine,
            best_cfg,
            test_start,
            test_curve,
            test_rebals,
            train_trades,
            test_trades,
            equal_trades,
        )

    st.session_state["last_signature"] = run_signature
    st.session_state["results"] = {
        "best_cfg": best_cfg,
        "no_signal_fallback": no_signal_fallback,
        "grid_results": grid_results,
        "train_curve": train_curve,
        "train_rebals": train_rebals,
        "train_trades": train_trades,
        "test_curve": test_curve,
        "test_rebals": test_rebals,
        "test_trades": test_trades,
        "equal_curve": equal_curve,
        "equal_rebals": equal_rebals,
        "equal_trades": equal_trades,
        "summary": summary,
        "checks": checks,
    }

res = st.session_state["results"]
best_cfg: Config = res["best_cfg"]
grid_results: pd.DataFrame = res["grid_results"]
train_curve: pd.DataFrame = res["train_curve"]
train_rebals: pd.DataFrame = res["train_rebals"]
train_trades: pd.DataFrame = res["train_trades"]
test_curve: pd.DataFrame = res["test_curve"]
test_rebals: pd.DataFrame = res["test_rebals"]
test_trades: pd.DataFrame = res["test_trades"]
equal_curve: pd.DataFrame = res["equal_curve"]
equal_rebals: pd.DataFrame = res["equal_rebals"]
equal_trades: pd.DataFrame = res["equal_trades"]
summary: pd.DataFrame = res["summary"]
checks: List[Dict[str, str]] = res["checks"]

if res["no_signal_fallback"]:
    st.warning(
        "⚠️ Không có cấu hình nào phát sinh giao dịch có Sharpe hữu hạn trên tập Training. "
        "Ứng dụng tạm giữ `Base Config` để hiển thị — hãy thử nới lỏng `RSI Pullback` (ví dụ 45–50), "
        "tăng `Pullback lookback`, hoặc giảm `RSI Recovery`."
    )

# Chuẩn bị Excel Report sẵn sàng tải về ở mọi lúc
excel_bytes = build_excel_report(
    summary=summary,
    best_cfg=best_cfg,
    grid_results=grid_results,
    train_curve=train_curve,
    test_curve=test_curve,
    equal_curve=equal_curve,
    train_rebals=train_rebals,
    train_trades=train_trades,
    test_rebals=test_rebals,
    test_trades=test_trades,
    equal_rebals=equal_rebals,
    equal_trades=equal_trades,
    meta={
        "demo": demo_mode,
        "exit_mode": exit_mode,
        "allow_notebook_cap_35": allow_notebook_cap_35,
        "initial_cash": initial_cash,
        "cost_rate": cost_rate_pct / 100.0,
        "risk_free": rf_pct / 100.0,
        "train_start": train_start,
        "train_end": train_end,
        "test_start": test_start,
        "test_end": test_end,
        "membership_history": bool(membership),
    },
)

# ==============================================================================
# 10. NỘI DUNG CHÍNH (5 TAB)
# ==============================================================================
tab_overview, tab_grid, tab_trades, tab_signals, tab_checks = st.tabs(
    [
        "📊 Tổng quan & Hiệu suất",
        "🔎 Grid Search (Training)",
        "🔄 Tái cân bằng & Giao dịch",
        "📈 Chỉ báo & Quét tín hiệu",
        "✅ Kiểm định & Xuất báo cáo",
    ]
)

# -------------------------------- TAB 1 ---------------------------------------
with tab_overview:
    tm = summary.loc["Test Min Variance"]
    em = summary.loc["Test Equal Weight"]

    ret_delta = (tm["Return"] - em["Return"]) * 100.0
    sharpe_delta = tm["Sharpe"] - em["Sharpe"] if pd.notna(tm["Sharpe"]) and pd.notna(em["Sharpe"]) else np.nan

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.markdown(
            kpi_card_html(
                "Lợi nhuận Test",
                f"{tm['Return'] * 100:+.2f}%",
                f"vs Equal Weight: {ret_delta:+.2f}%",
                "#10b981" if tm["Return"] >= 0 else "#ef4444",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            kpi_card_html(
                "CAGR (Năm hóa)",
                f"{tm['CAGR'] * 100:+.2f}%",
                f"Kỳ Test: {test_start.date()} → {test_end.date()}",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            kpi_card_html(
                "Sharpe Ratio",
                f"{tm['Sharpe']:.3f}" if pd.notna(tm["Sharpe"]) else "N/A",
                f"vs Equal Weight: {sharpe_delta:+.3f}" if pd.notna(sharpe_delta) else "Không đủ biến động",
                "#2563eb",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            kpi_card_html(
                "Độ biến động năm",
                f"{tm['Volatility'] * 100:.2f}%",
                f"Equal Weight: {em['Volatility'] * 100:.2f}%",
            ),
            unsafe_allow_html=True,
        )
    with k5:
        st.markdown(
            kpi_card_html(
                "Max Drawdown",
                f"{tm['MaxDrawdown'] * 100:.2f}%",
                f"Equal Weight: {em['MaxDrawdown'] * 100:.2f}%",
                "#ef4444" if tm["MaxDrawdown"] < -0.15 else "",
            ),
            unsafe_allow_html=True,
        )
    with k6:
        st.markdown(
            kpi_card_html(
                "Số ngày đầu tư",
                f"{int(tm['InvestedDays'])} / {len(test_curve)}",
                f"Tổng phí: {tm['TotalCost']:,.0f}",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("")
    col_ctrl, col_info = st.columns([1.2, 2.8])
    with col_ctrl:
        show_train_line = st.checkbox("Hiển thị thêm đường Training trên biểu đồ", value=False)
    with col_info:
        st.caption(
            f"📌 **Bộ tham số khóa trước Test:** SMA({best_cfg.sma_short}/{best_cfg.sma_long}) · "
            f"RSI({best_cfg.rsi_period}) Pullback ≤ {best_cfg.rsi_pullback_thresh:.0f} / "
            f"Recovery > {best_cfg.rsi_recovery_thresh:.0f} (lookback {best_cfg.pullback_lookback}) · "
            f"Exit RSI < {best_cfg.rsi_exit_thresh:.0f} · Max Weight = {best_cfg.max_weight * 100:.0f}% "
            f"(thực tế: {engine.effective_max_weight(best_cfg) * 100:.0f}%) · Cov = {best_cfg.lookback} phiên"
        )

    st.plotly_chart(
        plot_equity_and_drawdown(
            test_curve,
            equal_curve,
            initial_cash=initial_cash,
            demo_mode=demo_mode,
            train_curve=train_curve if show_train_line else None,
        ),
        width="stretch",
    )

    st.markdown("#### Bảng tổng hợp hiệu suất (In-Sample vs Out-of-Sample)")
    st.dataframe(format_metrics_table(summary), width="stretch")

    c_heat, c_last = st.columns([1.35, 1])
    with c_heat:
        heat_scope = st.radio(
            "Xem lợi suất hàng tháng cho kỳ:",
            ["Test Min Variance", "Training Min Variance"],
            horizontal=True,
        )
        heat_curve = test_curve if heat_scope == "Test Min Variance" else train_curve
        st.plotly_chart(
            plot_monthly_heatmap(heat_curve, f"Bản đồ nhiệt lợi suất tháng — {heat_scope} (%)"),
            width="stretch",
        )

    with c_last:
        st.markdown("#### Danh mục kỳ tái cân bằng cuối cùng (Test)")
        if not test_rebals.empty:
            completed = test_rebals[test_rebals["ticker"] != "BLOCKED"]
            if not completed.empty:
                last_exec = completed["execution_date"].max()
                latest = completed[completed["execution_date"] == last_exec].copy()
                bars_dict = {}
                for _, r in latest.iterrows():
                    if r["ticker"] != "CASH" and r["target_weight"] > 1e-6:
                        bars_dict[r["ticker"]] = float(r["target_weight"]) * 100.0
                bars_dict["CASH"] = float(latest["cash_weight"].iloc[0]) * 100.0

                pie_df = pd.DataFrame(
                    {"Tài sản": list(bars_dict.keys()), "Tỷ trọng (%)": list(bars_dict.values())}
                )
                fig_pie = px.pie(
                    pie_df,
                    names="Tài sản",
                    values="Tỷ trọng (%)",
                    hole=0.48,
                    title=f"Ngày khớp lệnh: {last_exec.date()}",
                    color="Tài sản",
                    color_discrete_map={"CASH": PLOT_COLORS["cash"]},
                    template="plotly_white",
                )
                fig_pie.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_pie, width="stretch")
                display_cols = [c for c in ["execution_date", "ticker", "score", "target_weight", "cash_weight"] if c in latest.columns]
                st.dataframe(latest[display_cols], width="stretch", hide_index=True)
            else:
                st.info("Kỳ tái cân bằng cuối bị hoãn do thanh khoản (Volume = 0).")
        else:
            st.info("Chưa có dữ liệu tái cân bằng trong kỳ Test.")

# -------------------------------- TAB 2 ---------------------------------------
with tab_grid:
    st.markdown("#### Kết quả tối ưu hóa Grid Search trên tập Training")
    st.caption(
        f"Tập Training: **{train_start.date()} → {train_end.date()}** | "
        f"Đã kiểm thử **{len(grid_results)}** cấu hình | Mục tiêu chọn tham số: **Sharpe Ratio sau phí**."
    )

    valid_grid = grid_results[np.isfinite(grid_results["objective"])].copy()
    if valid_grid.empty:
        st.warning("Không có cấu hình nào đạt Sharpe hữu hạn trên tập Training.")
    else:
        valid_grid["label"] = (
            "SMA "
            + valid_grid["sma_short"].astype(str)
            + "/"
            + valid_grid["sma_long"].astype(str)
            + " | PB "
            + valid_grid["rsi_pullback_thresh"].astype(int).astype(str)
            + " | MW "
            + (valid_grid["max_weight"] * 100).astype(int).astype(str)
            + "%"
        )
        top_plot = valid_grid.head(15).iloc[::-1]
        c_bar, c_scatter = st.columns(2)
        with c_bar:
            fig_g = px.bar(
                top_plot,
                x="Sharpe",
                y="label",
                orientation="h",
                color="Return",
                color_continuous_scale="Blues",
                title="Top 15 cấu hình theo Sharpe Ratio (Training)",
                labels={"label": "Cấu hình", "Sharpe": "Sharpe Ratio", "Return": "Return"},
                template="plotly_white",
            )
            fig_g.update_layout(height=420, margin=dict(l=20, r=20, t=50, b=30))
            st.plotly_chart(fig_g, width="stretch")
        with c_scatter:
            fig_s = px.scatter(
                valid_grid,
                x="Volatility",
                y="Return",
                color="Sharpe",
                size=np.clip(valid_grid["InvestedDays"].fillna(1), 5, None),
                hover_data=["sma_short", "sma_long", "rsi_pullback_thresh", "max_weight", "MaxDrawdown"],
                color_continuous_scale="Viridis",
                title="Đánh đổi Lợi nhuận vs Độ biến động (Training Grid)",
                labels={"Volatility": "Độ biến động năm", "Return": "Tổng lợi nhuận"},
                template="plotly_white",
            )
            fig_s.update_layout(height=420, margin=dict(l=20, r=20, t=50, b=30))
            st.plotly_chart(fig_s, width="stretch")

    show_cols = [
        c
        for c in [
            "sma_short",
            "sma_long",
            "rsi_period",
            "rsi_pullback_thresh",
            "rsi_recovery_thresh",
            "pullback_lookback",
            "max_weight",
            "lookback",
            "Sharpe",
            "Return",
            "CAGR",
            "Volatility",
            "MaxDrawdown",
            "TotalCost",
            "InvestedDays",
        ]
        if c in grid_results.columns
    ]
    st.dataframe(
        grid_results[show_cols].style.format(
            {
                "Sharpe": "{:.4f}",
                "Return": "{:.2%}",
                "CAGR": "{:.2%}",
                "Volatility": "{:.2%}",
                "MaxDrawdown": "{:.2%}",
                "TotalCost": "{:,.0f}",
                "max_weight": "{:.0%}",
                "InvestedDays": "{:.0f}",
            },
            na_rep="—",
        ),
        width="stretch",
        height=380,
    )

# -------------------------------- TAB 3 ---------------------------------------
with tab_trades:
    st.markdown("#### Lịch sử tái cân bằng & Nhật ký giao dịch chi tiết")
    scope = st.selectbox(
        "Chọn tập kết quả để xem",
        ["Test Min Variance", "Test Equal Weight", "Training Min Variance"],
    )
    if scope == "Test Min Variance":
        sel_rebals, sel_trades = test_rebals, test_trades
    elif scope == "Test Equal Weight":
        sel_rebals, sel_trades = equal_rebals, equal_trades
    else:
        sel_rebals, sel_trades = train_rebals, train_trades

    alloc_fig = plot_allocation_over_time(sel_rebals)
    if alloc_fig is not None:
        st.plotly_chart(alloc_fig, width="stretch")

    c_r, c_t = st.columns(2)
    with c_r:
        st.markdown("##### Bảng phân bổ tỷ trọng mục tiêu")
        if sel_rebals.empty:
            st.info("Không có bản ghi tái cân bằng.")
        else:
            st.dataframe(sel_rebals, width="stretch", height=340)
            st.download_button(
                "⬇️ Tải Weights CSV",
                data=sel_rebals.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"{scope.lower().replace(' ', '_')}_weights.csv",
                mime="text/csv",
            )
    with c_t:
        st.markdown("##### Nhật ký khớp lệnh (BUY / SELL / SELL_EXIT)")
        if sel_trades.empty:
            st.info("Không phát sinh giao dịch trong kỳ này.")
        else:
            sides = st.multiselect(
                "Lọc loại lệnh",
                options=sorted(sel_trades["side"].unique()),
                default=sorted(sel_trades["side"].unique()),
            )
            filtered_t = sel_trades[sel_trades["side"].isin(sides)]
            st.dataframe(filtered_t, width="stretch", height=295)
            st.download_button(
                "⬇️ Tải Trades CSV",
                data=filtered_t.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"{scope.lower().replace(' ', '_')}_trades.csv",
                mime="text/csv",
            )

# -------------------------------- TAB 4 ---------------------------------------
with tab_signals:
    st.markdown("#### Phân tích Chỉ báo Kỹ thuật & Quét Tín hiệu Mua")
    ind_best = engine.get_indicators(best_cfg)

    all_trades_all = pd.concat(
        [t for t in [train_trades, test_trades] if not t.empty], ignore_index=True
    ) if (not train_trades.empty or not test_trades.empty) else pd.DataFrame()

    c_tk, c_rng = st.columns([1.2, 2.8])
    with c_tk:
        traded_tickers = sorted(all_trades_all["ticker"].unique()) if not all_trades_all.empty else []
        ordered_tickers = traded_tickers + [t for t in closes.columns if t not in traded_tickers]
        selected_ticker = st.selectbox(
            "Chọn mã cổ phiếu",
            options=ordered_tickers,
            index=0,
            help="Các mã đã từng phát sinh giao dịch được xếp lên đầu danh sách.",
        )
    with c_rng:
        view_range = st.slider(
            "Khoảng thời gian hiển thị",
            min_value=dates.min().to_pydatetime(),
            max_value=dates.max().to_pydatetime(),
            value=(max(dates.min(), test_start - pd.Timedelta(days=180)).to_pydatetime(), dates.max().to_pydatetime()),
            format="YYYY-MM-DD",
        )

    st.plotly_chart(
        plot_stock_signals(
            selected_ticker,
            closes,
            ind_best,
            best_cfg,
            all_trades_all,
            pd.Timestamp(view_range[0]),
            pd.Timestamp(view_range[1]),
        ),
        width="stretch",
    )

    st.markdown("##### Quét tín hiệu cổ phiếu tại một ngày bất kỳ")
    rebal_signal_days = sorted(engine.schedule.values(), reverse=True)
    default_sig_day = rebal_signal_days[0] if rebal_signal_days else dates[-1]
    sig_date_pick = st.date_input(
        "Chọn ngày quét tín hiệu",
        value=default_sig_day.date(),
        min_value=dates[warmup].date(),
        max_value=dates[-1].date(),
    )
    # Tìm ngày giao dịch gần nhất <= ngày đã chọn
    valid_sig_dates = dates[dates <= pd.Timestamp(sig_date_pick)]
    if len(valid_sig_dates) > 0:
        actual_sig_day = valid_sig_dates[-1]
        st.caption(f"Đang quét tại phiên giao dịch: **{actual_sig_day.date()}** (sử dụng cấu hình tối ưu `{best_cfg.sma_short}/{best_cfg.sma_long}`).")
        snap = engine.screen_snapshot(actual_sig_day, best_cfg, ind_best)
        if not snap.empty:
            n_trend = int(snap["cond_trend"].sum())
            n_pb = int((snap["cond_trend"] & snap["cond_pullback"]).sum())
            n_elig = int(snap["eligible"].sum())
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Tổng số mã", len(snap))
            sc2.metric("Đạt Trend Filter", n_trend)
            sc3.metric("Đạt Trend + Pullback", n_pb)
            sc4.metric("Đủ tín hiệu MUA", n_elig)

            only_elig = st.checkbox("Chỉ hiển thị mã đủ điều kiện mua", value=False)
            disp_snap = snap[snap["eligible"]] if only_elig else snap
            st.dataframe(disp_snap, width="stretch", height=340, hide_index=True)

# -------------------------------- TAB 5 ---------------------------------------
with tab_checks:
    col_ck, col_exp = st.columns([1.45, 1])
    with col_ck:
        st.markdown("#### Kiểm định tính toàn vẹn mô hình (Assertions)")
        for ck in checks:
            cls = (
                "check-pass"
                if ck["status"] == "PASS"
                else ("check-warn" if ck["status"] == "WARN" else "check-fail")
            )
            icon = "✅" if ck["status"] == "PASS" else ("⚠️" if ck["status"] == "WARN" else "❌")
            st.markdown(
                f'<div class="check-card {cls}">'
                f"<strong>{icon} {ck['name']}</strong> — <code>{ck['status']}</code><br>"
                f"<span style='opacity:0.86'>{ck['detail']}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

    with col_exp:
        st.markdown("#### Xuất báo cáo & Dữ liệu")
        st.info(
            "File Excel bao gồm **12 sheet** giống hệt notebook gốc: "
            "`Summary`, `Config`, `Training_Grid`, `Train_Equity`, `Test_Equity`, "
            "`Equal_Equity`, `Test_Weights`, `Test_Trades`, `Train_Weights`, "
            "`Train_Trades`, `Equal_Weights`, `Equal_Trades`."
        )
        st.download_button(
            "📥 Tải Báo cáo Excel (SMA_RSI_Portfolio_Results.xlsx)",
            data=excel_bytes,
            file_name="SMA_RSI_Portfolio_Results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            width="stretch",
        )
        st.download_button(
            "⬇️ Tải Dữ liệu đang chạy (CSV)",
            data=data.to_csv(index=False).encode("utf-8-sig"),
            file_name="portfolio_input_data.csv",
            mime="text/csv",
            width="stretch",
        )

    st.markdown("#### Thông tin chất lượng dữ liệu đầu vào")
    dq1, dq2, dq3, dq4 = st.columns(4)
    dq1.metric("Số phiên giao dịch", f"{len(dates)}")
    dq2.metric("Số mã cổ phiếu", f"{closes.shape[1]}")
    zero_vol = int(volumes.eq(0).sum().sum()) if volumes is not None else 0
    dq3.metric("Dòng Volume = 0", f"{zero_vol}" if volumes is not None else "Không có cột")
    missing_cells = int(closes.isna().sum().sum())
    dq4.metric("Ô giá Close bị thiếu", f"{missing_cells}")

    st.caption(
        f"• Nguồn giá: `{data_meta['price_type']}` | "
        f"Universe lịch sử (Membership): `{'Có' if membership else 'Không (dùng các mã trong CSV)'}` | "
        f"Train: `{train_start.date()} → {train_end.date()}` | "
        f"Test: `{test_start.date()} → {test_end.date()}`"
    )
    if membership is None:
        st.warning(
            "CẢNH BÁO: Không có file lịch sử thành viên rổ chỉ số (`MEMBERSHIP_PATH`). "
            "Universe hợp lệ được lấy trực tiếp từ các mã có mặt trong file CSV."
        )
    st.dataframe(data.head(15), width="stretch", hide_index=True)
