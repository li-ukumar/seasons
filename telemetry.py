"""
telemetry.py — SeasonShift TelemetryStore abstraction

The agent depends on this interface, not directly on CSV files or Arize.
Two implementations:
  LocalTelemetryStore  — CSV-backed, always available, used as fallback.
  ArizeTelemetryStore  — wraps Arize SDK; used when ARIZE_* env vars are set.

Column naming convention (honest):
  rolling_feature_target_correlation — raw Pearson r of feature vs target
  feature_signal_strength            — abs(correlation); used as the proxy
                                       for "how much this feature moves with
                                       the target in this window."
  NOTE: this is NOT the same as model feature importance (SHAP/gain).
  It is a correlation-based proxy that is computable without the model.
"""

import os
import pathlib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

PERF_STORE_PATH = pathlib.Path("data") / "feature_performance.csv"
STORE_COLS = [
    "date", "feature",
    "rolling_feature_target_correlation",
    "feature_signal_strength",
    "pack",
]

# Threshold: a feature is considered "active" in a given month if its
# feature_signal_strength exceeds this value for that window.
ACTIVE_SIGNAL_THRESHOLD = 0.25


# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------

class TelemetryStore:
    """Abstract interface the agent depends on."""

    def log_window(
        self,
        df: pd.DataFrame,
        predictions: pd.Series,
        pack: str,
        simulation_date: pd.Timestamp,
    ) -> None:
        raise NotImplementedError

    def get_feature_performance(
        self,
        feature: str,
        current_date: str | pd.Timestamp,
    ) -> dict:
        """
        Return per-feature signal history visible up to current_date only.
        No record dated after current_date is ever returned.
        """
        raise NotImplementedError

    def scan_active_features(
        self,
        current_date: str | pd.Timestamp,
        top_n: int = 6,
    ) -> list[dict]:
        """
        Return top_n features ranked by recent signal strength, bounded by
        current_date.  Features with negligible signal are excluded.
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# LocalTelemetryStore — CSV backed
# ---------------------------------------------------------------------------

class LocalTelemetryStore(TelemetryStore):

    def __init__(self, path: pathlib.Path = PERF_STORE_PATH):
        self.path = path

    # ── internal helpers ────────────────────────────────────────────────────

    def _load(self) -> pd.DataFrame:
        if self.path.exists():
            df = pd.read_csv(self.path, parse_dates=["date"])
            # Back-compat: rename old column names if present
            df = df.rename(columns={
                "correlation_with_target": "rolling_feature_target_correlation",
                "feature_importance":      "feature_signal_strength",
            })
            for col in STORE_COLS:
                if col not in df.columns:
                    df[col] = np.nan
            return df[STORE_COLS]
        return pd.DataFrame(columns=STORE_COLS)

    def _save(self, df: pd.DataFrame) -> None:
        self.path.parent.mkdir(exist_ok=True)
        df.to_csv(self.path, index=False)

    def _visible(self, df: pd.DataFrame, current_date: pd.Timestamp) -> pd.DataFrame:
        """Hard filter: only records on or before current_date."""
        return df[df["date"] <= current_date]

    # ── logging ─────────────────────────────────────────────────────────────

    def log_window(
        self,
        df: pd.DataFrame,
        predictions: pd.Series,
        pack: str,
        simulation_date: pd.Timestamp,
    ) -> None:
        store = self._load()
        target = df["sales"]
        features = [c for c in df.columns if c != "sales"]

        rows = []
        for feat in features:
            series = df[feat]
            corr = float(series.corr(target)) if series.std() > 0 else 0.0
            rows.append({
                "date":    simulation_date,
                "feature": feat,
                "rolling_feature_target_correlation": round(corr, 4),
                "feature_signal_strength":            round(abs(corr), 4),
                "pack":    pack,
            })

        store = pd.concat([store, pd.DataFrame(rows)], ignore_index=True)
        self._save(store)

    # ── read path ────────────────────────────────────────────────────────────

    def get_feature_performance(
        self,
        feature: str,
        current_date: str | pd.Timestamp,
    ) -> dict:
        """
        All records returned are strictly <= current_date.
        recent window: [current_date - 45d, current_date].
        recurrence: count distinct prior years (< current year) in the same
        calendar month with feature_signal_strength > ACTIVE_SIGNAL_THRESHOLD.
        """
        current_date = pd.Timestamp(current_date)
        store = self._load()

        if store.empty:
            return _empty_perf(feature, current_date)

        # --- Hard upper bound: no future data ---
        all_records = self._visible(store, current_date)
        feat_records = all_records[all_records["feature"] == feature].copy()

        assert (feat_records["date"] <= current_date).all(), (
            f"[LEAKAGE] Future dates found in telemetry for {feature} "
            f"at cursor {current_date}"
        )

        if feat_records.empty:
            return _empty_perf(feature, current_date)

        # Recent: last 45 days up to current_date
        recent_cutoff = current_date - pd.Timedelta(days=45)
        recent = feat_records[feat_records["date"] >= recent_cutoff]
        recent_signal = float(recent["feature_signal_strength"].mean()) if not recent.empty else 0.0

        # Monthly aggregates (only visible history)
        feat_records["year"]  = feat_records["date"].dt.year
        feat_records["month"] = feat_records["date"].dt.month
        monthly = (
            feat_records.groupby(["year", "month"])["feature_signal_strength"]
            .mean()
            .reset_index()
            .rename(columns={"feature_signal_strength": "avg_signal"})
        )

        # Recurrence: prior years (< current_year) where the same calendar
        # month had avg_signal > threshold.  We exclude the current year so
        # the agent reasons from past evidence, not the present spike itself.
        current_month = current_date.month
        current_year  = current_date.year

        same_month = monthly[
            (monthly["month"] == current_month) &
            (monthly["year"]  <  current_year)
        ]
        peak_years = same_month[
            same_month["avg_signal"] > ACTIVE_SIGNAL_THRESHOLD
        ]["year"].tolist()

        # Season-band recurrence: prior years where ANY month in a ±2-month
        # band around current_month had elevated signal.  This lets seasonal
        # signals (e.g. days_until_christmas which peaks Oct-Jan) be detected
        # regardless of the exact cursor month.
        band_months = set()
        for delta in range(-2, 3):
            m_ = ((current_month - 1 + delta) % 12) + 1
            band_months.add(m_)
        band_hist = monthly[
            monthly["month"].isin(band_months) &
            (monthly["year"] < current_year)
        ]
        peak_years_band = (
            band_hist[band_hist["avg_signal"] > ACTIVE_SIGNAL_THRESHOLD]["year"]
            .unique().tolist()
        )

        return {
            "feature":              feature,
            "current_date":         str(current_date.date()),
            "current_month":        current_month,
            "current_year":         current_year,
            "recent_signal":        round(recent_signal, 4),
            # expose clearly-named proxy
            "feature_signal_proxy": "abs(rolling_pearson_r with target, 45-day window)",
            "monthly_history":      monthly.to_dict(orient="records"),
            "peak_prior_years_same_month": peak_years,
            "peak_prior_years_season_band": peak_years_band,
            "recurrence_count":     len(peak_years),
            "season_band_recurrence_count": len(peak_years_band),
            # debug: show upper-bound enforcement
            "_telemetry_upper_bound": str(current_date.date()),
            "_record_count_visible":  len(feat_records),
        }

    def scan_active_features(
        self,
        current_date: str | pd.Timestamp,
        top_n: int = 6,
    ) -> list[dict]:
        """
        Return top_n numeric features with the highest recent signal strength,
        bounded by current_date.  Excludes constant/binary columns with no
        meaningful correlation.
        """
        current_date = pd.Timestamp(current_date)
        store = self._load()

        if store.empty:
            return []

        visible = self._visible(store, current_date)
        if visible.empty:
            return []

        recent_cutoff = current_date - pd.Timedelta(days=45)
        recent = visible[visible["date"] >= recent_cutoff]

        if recent.empty:
            return []

        ranked = (
            recent.groupby("feature")["feature_signal_strength"]
            .mean()
            .reset_index()
            .rename(columns={"feature_signal_strength": "recent_signal"})
            .sort_values("recent_signal", ascending=False)
        )

        # Drop features with negligible signal (pure noise)
        ranked = ranked[ranked["recent_signal"] >= 0.05]

        results = []
        for _, row in ranked.head(top_n).iterrows():
            results.append({
                "feature":       row["feature"],
                "recent_signal": round(float(row["recent_signal"]), 4),
            })
        return results


# ---------------------------------------------------------------------------
# ArizeTelemetryStore — wraps Arize SDK (placeholder if keys not set)
# ---------------------------------------------------------------------------

class ArizeTelemetryStore(TelemetryStore):
    """
    Logs to Arize when ARIZE_API_KEY + ARIZE_SPACE_KEY are configured.
    Reads fall back to LocalTelemetryStore (Arize's read API requires
    the Arize MCP server; this class handles the log-only path).
    """

    MODEL_ID      = "seasonshift-demand-forecaster"
    MODEL_VERSION = "1.0"

    def __init__(self, local_fallback: LocalTelemetryStore | None = None):
        self._local = local_fallback or LocalTelemetryStore()
        self._client = self._init_client()

    def _init_client(self):
        api_key   = os.getenv("ARIZE_API_KEY", "")
        space_key = os.getenv("ARIZE_SPACE_KEY", "")
        if not api_key or not space_key:
            return None
        try:
            from arize.api import Client as ArizeClient
            return ArizeClient(space_key=space_key, api_key=api_key)
        except Exception as e:
            print(f"[arize] Client init failed: {e}. Local-only mode.")
            return None

    def log_window(
        self,
        df: pd.DataFrame,
        predictions: pd.Series,
        pack: str,
        simulation_date: pd.Timestamp,
    ) -> None:
        # Always write to local store (source of truth for read path)
        self._local.log_window(df, predictions, pack, simulation_date)

        if not self._client:
            return
        try:
            from arize.utils.types import Environments, ModelTypes, Schema
            log_df = df.copy()
            log_df["predicted_sales"] = predictions.values
            log_df["prediction_id"]   = [
                f"{self.MODEL_ID}-{d.strftime('%Y%m%d')}" for d in log_df.index
            ]
            schema = Schema(
                prediction_id_column_name="prediction_id",
                prediction_label_column_name="predicted_sales",
                actual_label_column_name="sales",
                feature_column_names=[c for c in df.columns if c != "sales"],
            )
            resp = self._client.log(
                dataframe=log_df,
                schema=schema,
                model_id=self.MODEL_ID,
                model_version=f"{self.MODEL_VERSION}-{pack}",
                model_type=ModelTypes.REGRESSION,
                environment=Environments.PRODUCTION,
            )
            print(f"[arize] Logged {len(log_df)} rows. HTTP {resp.status_code}")
        except Exception as e:
            print(f"[arize] Log error: {e}")

    # Read path: always through local store (Arize MCP read is separate)
    def get_feature_performance(self, feature, current_date) -> dict:
        return self._local.get_feature_performance(feature, current_date)

    def scan_active_features(self, current_date, top_n=6) -> list[dict]:
        return self._local.scan_active_features(current_date, top_n=top_n)


# ---------------------------------------------------------------------------
# Factory — returns the right store based on env config
# ---------------------------------------------------------------------------

def get_telemetry_store() -> TelemetryStore:
    api_key = os.getenv("ARIZE_API_KEY", "")
    if api_key:
        return ArizeTelemetryStore(local_fallback=LocalTelemetryStore())
    return LocalTelemetryStore()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _empty_perf(feature: str, current_date: pd.Timestamp) -> dict:
    return {
        "feature":              feature,
        "current_date":         str(current_date.date()),
        "current_month":        current_date.month,
        "current_year":         current_date.year,
        "recent_signal":        0.0,
        "feature_signal_proxy": "abs(rolling_pearson_r with target, 45-day window)",
        "monthly_history":      [],
        "peak_prior_years_same_month": [],
        "recurrence_count":     0,
        "_telemetry_upper_bound": str(current_date.date()),
        "_record_count_visible":  0,
    }


# ---------------------------------------------------------------------------
# Seed: run a full month-by-month simulation log (called from setup.sh)
# ---------------------------------------------------------------------------

def seed_simulation_log(df: pd.DataFrame, store: TelemetryStore | None = None) -> None:
    """
    Walk through history month-by-month and log performance using only the
    data available up to that month.  This correctly seeds the recurrence
    evidence without leaking future windows.

    Each window is a rolling 45-day slice ending at sim_date — the same
    horizon that get_feature_performance() uses for recent_signal.  This
    ensures binary features (e.g. banner_red) span across the month boundary
    and have enough variance for a meaningful correlation to be recorded.
    """
    import model as mod
    if store is None:
        store = get_telemetry_store()

    months = pd.period_range(df.index.min(), df.index.max(), freq="M")
    for month in months:
        mask = (df.index.year == month.year) & (df.index.month == month.month)
        month_df = df[mask]
        if len(month_df) == 0:
            continue
        sim_date = month_df.index[-1]

        # 45-day window ending at sim_date (same as read-path horizon)
        window_start = sim_date - pd.Timedelta(days=45)
        window_df = df[(df.index >= window_start) & (df.index <= sim_date)]

        preds = mod.predict(window_df, pack="pack_default")
        store.log_window(window_df, preds, pack="pack_default", simulation_date=sim_date)

    print(f"[telemetry] Seed complete — {len(months)} months logged.")


# ---------------------------------------------------------------------------
# __main__ — quick read-path test with leakage assertion
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    csv = pathlib.Path("data") / "season_shift_dataset.csv"
    df  = pd.read_csv(csv, index_col=0, parse_dates=True)

    store = get_telemetry_store()

    # Seed if store is empty
    if not PERF_STORE_PATH.exists():
        print("[telemetry] Store empty — seeding...")
        seed_simulation_log(df, store)

    # Test read path at a specific cursor (Dec 2014 — should see Dec 2013 history)
    test_date = pd.Timestamp("2014-12-15")
    print(f"\n--- Read-path test at cursor {test_date.date()} ---")

    for feat in ["days_until_christmas", "banner_red", "month", "is_promo"]:
        result = store.get_feature_performance(feat, test_date)
        # Leakage assertion
        for rec in result["monthly_history"]:
            yr, mo = rec["year"], rec["month"]
            rec_date = pd.Timestamp(year=int(yr), month=int(mo), day=28)
            assert rec_date <= test_date, (
                f"LEAKAGE: {feat} history contains {yr}-{mo:02d} > cursor {test_date.date()}"
            )
        print(
            f"  {feat:30s}  recent_signal={result['recent_signal']:.3f}  "
            f"recurrence_count={result['recurrence_count']}  "
            f"peak_prior_years={result['peak_prior_years_same_month']}  "
            f"visible_records={result['_record_count_visible']}  "
            f"upper_bound={result['_telemetry_upper_bound']}"
        )

    print("\n--- scan_active_features at 2014-12-15 ---")
    candidates = store.scan_active_features(test_date, top_n=6)
    for c in candidates:
        print(f"  {c['feature']:30s}  recent_signal={c['recent_signal']:.3f}")

    print("\n[telemetry] No leakage assertions fired. ✓")
