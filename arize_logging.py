"""
arize_logging.py — compatibility shim
All logic has moved to telemetry.py.
This file keeps backward-compat for any code that still imports arize_logging.
"""

from telemetry import (
    get_telemetry_store,
    seed_simulation_log,
    LocalTelemetryStore,
    ArizeTelemetryStore,
    PERF_STORE_PATH,
)

# ---------------------------------------------------------------------------
# Module-level singleton used by server.py (via `import arize_logging as al`)
# ---------------------------------------------------------------------------
_store = get_telemetry_store()


def get_feature_performance(feature: str, current_date) -> dict:
    """Backward-compat wrapper — see telemetry.LocalTelemetryStore.get_feature_performance."""
    return _store.get_feature_performance(feature, current_date)


def log_predictions(df, predictions, pack: str, simulation_date) -> None:
    """Backward-compat wrapper — see telemetry.TelemetryStore.log_window."""
    _store.log_window(df, predictions, pack=pack, simulation_date=simulation_date)


def run_simulation_log(df, predictions_default, predictions_holiday) -> None:
    """Backward-compat wrapper — seeds the store month by month."""
    seed_simulation_log(df, _store)
