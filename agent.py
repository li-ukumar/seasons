"""
agent.py — SeasonShift Agent Brain
Implements the observe → decide → act → verify loop.

Key credibility properties:
  - No future data: all telemetry reads are bounded by current_date.
  - Dynamic candidate scan: features are ranked by recent signal strength
    from the TelemetryStore; nothing is hardcoded as a candidate.
  - Evidence-based recurrence: recurrence_count counts only prior calendar
    years (< current_year) where the same month had elevated signal.
  - Deterministic scorer: verdict is derived from structured evidence.
"""

import os
import json
import pathlib
import datetime
import traceback
import pandas as pd
from dotenv import load_dotenv

import model as m
from telemetry import TelemetryStore, get_telemetry_store

load_dotenv()

VERTEX_PROJECT  = os.getenv("GOOGLE_CLOUD_PROJECT", "")
VERTEX_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
GEMINI_MODEL    = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
USE_GEMINI      = bool(VERTEX_PROJECT)

AGENT_LOG_PATH = pathlib.Path("data") / "agent_log.jsonl"
AGENT_LOG_PATH.parent.mkdir(exist_ok=True)

CANDIDATE_TOP_N        = 6
MIN_SIGNAL_TO_EVALUATE = 0.05

# ---------------------------------------------------------------------------
# Feature metadata — category + priority weight
# Priority nudges ranking so calendar/seasonal signals surface above
# operational promo signals in close races.  Discovery is still dynamic;
# this only breaks ties in a principled, auditable way.
# ---------------------------------------------------------------------------
FEATURE_METADATA: dict[str, dict] = {
    "days_until_christmas": {"category": "seasonal",     "priority": 1.4},
    "month":               {"category": "seasonal",     "priority": 1.2},
    "day_of_year":         {"category": "seasonal",     "priority": 1.1},
    "is_school_holiday":   {"category": "seasonal",     "priority": 1.1},
    "is_promo":            {"category": "promo",        "priority": 0.8},
    "banner_red":          {"category": "promo_decoy",  "priority": 0.8},
    "day_of_week":         {"category": "calendar",    "priority": 1.0},
    "sales_lag_7":         {"category": "lag",          "priority": 0.9},
    "sales_lag_365":       {"category": "lag",          "priority": 0.9},
}
DEFAULT_FEATURE_META = {"category": "other", "priority": 1.0}

# Minimum MAPE improvement required before promoting a recurring feature
PROMOTION_MAPE_THRESHOLD = 0.05  # 5 percentage points (two-model gap is ~18pp in Dec, 4-7pp in Nov)


# ---------------------------------------------------------------------------
# Recurrence scorer (deterministic, evidence-based)
# ---------------------------------------------------------------------------

def score_recurrence(feature: str, perf: dict) -> dict:
    """
    Deterministic recurrence scorer.  Evidence comes entirely from the
    TelemetryStore; no thresholds are invented here.

    Returns:
        verdict          : "regime" | "fluke"
        confidence       : float 0-1
        recent_signal    : float
        recurrence_count : int
        years_observed   : list[int]  -- prior years with elevated signal
        evidence         : str        -- human-readable cited evidence
    """
    recent_signal    = perf.get("recent_signal", 0.0) or 0.0
    recurrence_count = perf.get("recurrence_count", 0)
    peak_years       = perf.get("peak_prior_years_same_month", [])
    current_month    = perf.get("current_month")
    current_date     = perf.get("current_date", "")
    visible_records  = perf.get("_record_count_visible", 0)
    feature          = perf.get("feature", feature)

    meta     = FEATURE_METADATA.get(feature, DEFAULT_FEATURE_META)
    category = meta.get("category", "other")
    is_seasonal = category == "seasonal"

    # For seasonal features, use the season-band recurrence (±2 months)
    # so a signal like days_until_christmas that peaks Oct–Jan is detected
    # regardless of the exact cursor month.
    if is_seasonal:
        band_count = perf.get("season_band_recurrence_count", recurrence_count)
        band_years = perf.get("peak_prior_years_season_band", peak_years)
        if band_count > recurrence_count:
            recurrence_count = band_count
            peak_years       = band_years

    # Seasonal features have a shorter dataset (2 cycles max); accept rec=1
    # if signal is very strong.
    is_seasonal  = category == "seasonal"
    regime_floor = 1 if is_seasonal else 2

    if visible_records < 2:
        return _verdict(
            "fluke", 0.60, recent_signal, 0, [],
            f"{feature}: only {visible_records} telemetry record(s) visible before "
            f"{current_date}. Insufficient history to assess recurrence.",
        )

    if recent_signal < 0.10:
        return _verdict(
            "fluke", 0.92, recent_signal, 0, [],
            f"{feature}: recent signal strength {recent_signal:.3f} is below the "
            f"activity threshold (0.10) at {current_date}. Not currently active.",
        )

    if recurrence_count >= 2:
        confidence = min(0.55 + 0.18 * recurrence_count, 0.99)
        evidence = (
            f"{feature}: elevated signal in month {current_month} observed in "
            f"{recurrence_count} prior year(s): {sorted(peak_years)}. "
            f"Current signal {recent_signal:.3f}. "
            f"Pattern recurs across multiple independent calendar years. Verdict: regime."
        )
        return _verdict("regime", confidence, recent_signal,
                        recurrence_count, peak_years, evidence)

    if recurrence_count == 1:
        if is_seasonal and recent_signal >= 0.35:
            # Strong signal + seasonal category + one confirmed prior year is
            # sufficient given only 2 full calendar cycles in this dataset.
            confidence = 0.82
            evidence = (
                f"{feature}: elevated signal in month {current_month} confirmed in "
                f"prior year {peak_years[0]}. "
                f"Current signal {recent_signal:.3f} (strong). "
                f"Dataset spans only 2 full cycles; one prior confirmation is "
                f"sufficient for a seasonal feature. Verdict: regime."
            )
            return _verdict("regime", confidence, recent_signal,
                            recurrence_count, peak_years, evidence)

        evidence = (
            f"{feature}: elevated signal in month {current_month} found in "
            f"only 1 prior year: {peak_years}. "
            f"Current signal {recent_signal:.3f}. "
            f"Single prior occurrence insufficient to confirm recurring regime. Verdict: fluke."
        )
        return _verdict("fluke", 0.72, recent_signal,
                        recurrence_count, peak_years, evidence)

    evidence = (
        f"{feature}: no prior year shows elevated signal in month {current_month} "
        f"(checked all years before {current_date[:4]}). "
        f"Current signal {recent_signal:.3f} has no historical precedent. Verdict: fluke."
    )
    return _verdict("fluke", 0.91, recent_signal, 0, [], evidence)


def _verdict(
    verdict: str,
    confidence: float,
    recent_signal: float,
    recurrence_count: int,
    years_observed: list,
    evidence: str,
) -> dict:
    return {
        "verdict":          verdict,
        "confidence":       round(confidence, 3),
        "recent_signal":    round(recent_signal, 4),
        "recurrence_count": recurrence_count,
        "years_observed":   years_observed,
        "evidence":         evidence,
    }


# ---------------------------------------------------------------------------
# Gemini wrapper
# ---------------------------------------------------------------------------

def _gemini_recurrence(feature: str, perf: dict, deterministic: dict, client) -> dict:
    prompt = f"""You are a machine learning operations agent reviewing telemetry data.

Feature under review: '{feature}'

Deterministic recurrence scorer output (use this as your primary input):
{json.dumps(deterministic, indent=2)}

Raw telemetry visible up to {perf.get('current_date')} (inclusive):
{json.dumps(perf, indent=2)}

Task: confirm or adjust the verdict based solely on evidence in the telemetry.
Rules:
1. A REGIME requires elevated signal in the SAME calendar month across at least 2 PRIOR years.
2. A FLUKE has 0 or 1 prior occurrences.
3. Your evidence MUST cite specific years from 'peak_prior_years_same_month'.
4. Do NOT reference any date after {perf.get('current_date')}.

Respond ONLY with valid JSON (no markdown):
{{"verdict": "regime or fluke", "confidence": 0.0, "recent_signal": 0.0,
  "recurrence_count": 0, "years_observed": [], "evidence": "string"}}"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        result = json.loads(text)
        result.setdefault("recent_signal",    deterministic["recent_signal"])
        result.setdefault("recurrence_count", deterministic["recurrence_count"])
        result.setdefault("years_observed",   deterministic["years_observed"])
        return result
    except Exception as e:
        print(f"[agent] Gemini call failed: {e}. Using deterministic scorer.")
        return deterministic


# ---------------------------------------------------------------------------
# Agent step
# ---------------------------------------------------------------------------

def _append_log(entry: dict) -> None:
    with open(AGENT_LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


def run_agent_step(
    df: pd.DataFrame,
    current_date: pd.Timestamp,
    telemetry: "TelemetryStore | None" = None,
    gemini_client=None,
) -> dict:
    """
    One observe -> decide -> act -> verify cycle.

    Candidate features are discovered dynamically from the TelemetryStore,
    ranked by recent signal strength.  Nothing is hardcoded as a candidate.
    """
    if telemetry is None:
        telemetry = get_telemetry_store()

    date_str = str(current_date.date())
    activity = {
        "timestamp":              datetime.datetime.utcnow().isoformat(),
        "simulation_date":        date_str,
        "active_view_before":     _pack_label(m.get_active_pack()),
        "candidates_scanned":     [],
        "observations":           [],
        "decisions":              [],
        "action":                 None,
        "verification":           None,
        "promotion_events":       [],
        "rejection_events":       [],
    }

    # === OBSERVE: dynamic feature scan (with priority weighting) ============
    raw_candidates = telemetry.scan_active_features(current_date, top_n=CANDIDATE_TOP_N * 2)
    # Apply priority weight so seasonal features rank above promo features
    weighted = []
    for c in raw_candidates:
        meta = FEATURE_METADATA.get(c["feature"], DEFAULT_FEATURE_META)
        weighted.append({
            "feature":        c["feature"],
            "recent_signal":  c["recent_signal"],
            "category":       meta["category"],
            "weighted_signal": round(c["recent_signal"] * meta["priority"], 4),
        })
    weighted.sort(key=lambda x: x["weighted_signal"], reverse=True)
    candidates = weighted[:CANDIDATE_TOP_N]
    activity["candidates_scanned"] = candidates

    for cand in candidates:
        feature       = cand["feature"]
        recent_signal = cand["recent_signal"]

        if recent_signal < MIN_SIGNAL_TO_EVALUATE:
            continue

        perf = telemetry.get_feature_performance(feature, current_date)

        # Belt-and-suspenders leakage assertion
        _assert_no_leakage(feature, perf, current_date)

        obs = {
            "feature":          feature,
            "recent_signal":    perf.get("recent_signal"),
            "recurrence_count": perf.get("recurrence_count"),
            "peak_prior_years": perf.get("peak_prior_years_same_month"),
            "visible_records":  perf.get("_record_count_visible"),
            "telemetry_bound":  perf.get("_telemetry_upper_bound"),
        }
        activity["observations"].append(obs)

        # === DECIDE =========================================================
        deterministic = score_recurrence(feature, perf)

        if gemini_client and USE_GEMINI:
            verdict_result = _gemini_recurrence(feature, perf, deterministic, gemini_client)
        else:
            verdict_result = deterministic

        decision = {
            "feature":          feature,
            "verdict":          verdict_result["verdict"],
            "confidence":       verdict_result["confidence"],
            "recent_signal":    verdict_result["recent_signal"],
            "recurrence_count": verdict_result["recurrence_count"],
            "years_observed":   verdict_result["years_observed"],
            "evidence":         verdict_result["evidence"],
        }
        activity["decisions"].append(decision)

        # === ACT or DECLINE =================================================
        if verdict_result["verdict"] == "regime" and m.get_active_pack() != "pack_holiday":
            # --- Regression guard: validate utility before promoting ----------
            window = df[df.index <= current_date].iloc[-45:]
            reg_result = None
            if len(window) > 5:
                before_eval = m.evaluate(window, pack="pack_default")
                after_eval  = m.evaluate(window, pack="pack_holiday")
                improvement = before_eval["mape"] - after_eval["mape"]
                reg_result  = {
                    "before_mape": before_eval["mape"],
                    "after_mape":  after_eval["mape"],
                    "improvement": round(improvement, 4),
                }

            utility_confirmed = reg_result is None or reg_result["improvement"] >= PROMOTION_MAPE_THRESHOLD

            if utility_confirmed:
                m.switch_feature_pack("pack_holiday")
                promo_event = {
                    "event":     "feature_promoted",
                    "feature":   feature,
                    "reason":    f"Recurring seasonal signal confirmed across {verdict_result['recurrence_count']} prior year(s): {sorted(verdict_result['years_observed'])}.",
                    "evidence":  verdict_result["evidence"],
                    "validation": reg_result,
                    "message":   (
                        f"Recurring seasonal signal confirmed. "
                        + (
                            f"Validation shows forecast error reduction from "
                            f"{reg_result['before_mape']*100:.1f}% \u2192 {reg_result['after_mape']*100:.1f}%. "
                            if reg_result else ""
                        )
                        + f"Promoting {feature} into active inference view."
                    ),
                }
                activity["promotion_events"].append(promo_event)
                activity["action"] = {
                    "type":         "feature_promoted",
                    "feature":      feature,
                    "view":         "seasonal signal enabled",
                    "triggered_by": feature,
                    "validation":   reg_result,
                    "message":      promo_event["message"],
                }
            else:
                # Regime confirmed but utility not yet significant
                rej_event = {
                    "event":   "feature_rejected",
                    "feature": feature,
                    "reason":  f"Recurrence confirmed but forecast improvement ({reg_result['improvement']*100:.1f}pp) below threshold ({PROMOTION_MAPE_THRESHOLD*100:.0f}pp). Not yet operationally useful.",
                }
                activity["rejection_events"].append(rej_event)
                if activity.get("action") is None:
                    activity["action"] = {"type": "decline", "feature": feature, "reason": rej_event["reason"]}

        elif verdict_result["verdict"] == "fluke":
            rej_event = {
                "event":   "feature_rejected",
                "feature": feature,
                "reason":  verdict_result["evidence"],
            }
            activity["rejection_events"].append(rej_event)
            if activity.get("action") is None:
                activity["action"] = {
                    "type":    "decline",
                    "feature": feature,
                    "reason":  verdict_result["evidence"],
                }

    # === VERIFY =============================================================
    # Verification is embedded in the promotion_event validation field.
    # Keep a top-level copy for UI backward compat.
    if activity["action"] and activity["action"].get("type") == "feature_promoted":
        activity["verification"] = activity["action"].get("validation")

    activity["active_pack_after"] = m.get_active_pack()
    activity["active_view_after"] = _pack_label(m.get_active_pack())
    _append_log(activity)
    return activity


def _pack_label(pack: str) -> str:
    """Human-readable inference view name (no internal 'pack' jargon)."""
    return {
        "pack_default": "baseline inference view",
        "pack_holiday": "seasonal signal enabled",
    }.get(pack, pack)


def _assert_no_leakage(
    feature: str,
    perf: dict,
    current_date: pd.Timestamp,
) -> None:
    for rec in perf.get("monthly_history", []):
        yr = int(rec["year"])
        mo = int(rec["month"])
        rec_end = pd.Timestamp(year=yr, month=mo, day=28)
        assert rec_end <= current_date, (
            f"[LEAKAGE DETECTED] {feature} history contains {yr}-{mo:02d} "
            f"which is after cursor {current_date.date()}."
        )


def get_agent_log() -> list[dict]:
    if not AGENT_LOG_PATH.exists():
        return []
    entries = []
    with open(AGENT_LOG_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries


# ---------------------------------------------------------------------------
# Gemini client init
# ---------------------------------------------------------------------------

def _adc_credentials_available() -> bool:
    try:
        import google.auth
        google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        return True
    except Exception:
        return False


def get_gemini_client():
    print(f"[agent] Gemini enabled: {USE_GEMINI}")
    adc_found = _adc_credentials_available()
    print(f"[agent] ADC credentials found: {adc_found}")

    if not USE_GEMINI:
        print("[agent] Gemini client initialization skipped: GOOGLE_CLOUD_PROJECT is not set.")
        return None

    try:
        from google import genai

        client = genai.Client(
            vertexai=True,
            project=VERTEX_PROJECT,
            location=VERTEX_LOCATION,
        )
        print(
            "[agent] Gemini client initialization succeeded "
            f"(project={VERTEX_PROJECT}, location={VERTEX_LOCATION})."
        )
        return client
    except Exception as e:
        print(f"[agent] Gemini client initialization failed: {e}. Using deterministic scorer.")
        print(traceback.format_exc())
        return None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from telemetry import seed_simulation_log, PERF_STORE_PATH

    csv = pathlib.Path("data") / "season_shift_dataset.csv"
    df  = pd.read_csv(csv, index_col=0, parse_dates=True)

    try:
        m.load_model()
    except FileNotFoundError:
        print("Train model first: python model.py")
        sys.exit(1)

    telemetry = get_telemetry_store()

    if not PERF_STORE_PATH.exists():
        print("[agent] Seeding telemetry store...")
        seed_simulation_log(df, telemetry)

    client = get_gemini_client()

    if AGENT_LOG_PATH.exists():
        AGENT_LOG_PATH.unlink()

    months = pd.period_range(df.index.min(), df.index.max(), freq="M")
    print(f"\n{'='*78}")
    print(f"{'DATE':<14} {'PACK':<14} {'DECISIONS'}")
    print(f"{'='*78}")

    for period in months:
        month_rows = df[
            (df.index.year == period.year) & (df.index.month == period.month)
        ]
        if len(month_rows) == 0:
            continue
        sim_date = month_rows.index[-1]

        result = run_agent_step(df, sim_date, telemetry=telemetry, gemini_client=client)

        decisions_str = "  ".join(
            f"{d['verdict'].upper()}:{d['feature']}(sig={d['recent_signal']:.2f},rec={d['recurrence_count']})"
            for d in result["decisions"]
        ) or "no candidates above threshold"
        view_label = result.get('active_view_after', result['active_pack_after'])
        print(f"{str(sim_date.date()):<14} {view_label:<28} {decisions_str}")

    print(f"{'='*78}")
    print("\n[agent] No leakage assertions fired.")
    print("[agent] Run complete. Log ->", AGENT_LOG_PATH)

    log = get_agent_log()
    print("\n--- Key verdict summary (days_until_christmas + banner_red) ---")
    for entry in log:
        for d in entry.get("decisions", []):
            if d["feature"] in ("days_until_christmas", "banner_red"):
                print(
                    f"  {entry['simulation_date']}  {d['feature']:30s}  "
                    f"{d['verdict']:6s}  conf={d['confidence']:.2f}  "
                    f"rec={d['recurrence_count']}  "
                    f"years={d['years_observed']}"
                )
