# SeasonShift — Detailed Implementation Spec
Each phase has explicit deliverables and acceptance criteria.

The guiding principle for every choice below: **show the model failing and recovering in human terms; the telemetry is the agent's senses, the storefront is what the judge feels.**

---

## 0. Architecture overview

Five components:

1. **Data layer** — multi-year retail demand data (real base + injected decoy feature) + a "current date" cursor that simulates time advancing.
2. **Forecast model** — a baseline demand forecaster with a toggleable feature configuration (default pack vs. holiday pack).
3. **Arize integration** — logs predictions + per-feature performance over the simulated timeline; the agent reads per-feature history from it.
4. **Agent** (Gemini 3 via Google Cloud Agent Builder) — the observe → decide → act → verify loop with the recurring-vs-fluke brain.
5. **Demo UI** — two synchronized panels: a human-facing "storefront/forecast" view (shows breakage + recovery) and an agent-activity view (shows reasoning + the decline/act beats).

Data flow: `time cursor advances → model predicts → predictions+feature-perf logged to Arize → agent reads Arize → agent decides (act/decline) → agent flips feature pack → model predicts better → UI shows recovery.`

---

## 1. Data layer

**Base dataset:** Rossmann Store Sales (Kaggle: `rossmann-store-sales`). Use `train.csv` + `store.csv`. It has daily sales per store across ~2.5 years with `Promo`, `StateHoliday`, `SchoolHoliday`, `Date`. The multi-year span is essential — recurrence needs ≥2 holiday cycles.

If Rossmann's ~2.5 years feels short for "recurring across years," fall back to **M5 (Walmart, Kaggle `m5-forecasting-accuracy`)** which spans ~5 years with explicit calendar events. Rossmann is simpler; prefer it unless recurrence looks weak.

**Preprocessing steps (deliverable: `prepare_data.py`):**
1. Pick a single representative store (e.g. Store 1) to keep the demo focused on one clean time series. Optionally aggregate a handful of stores if one is too noisy.
2. Parse `Date`, sort ascending, fill missing days.
3. Engineer real features:
   - `day_of_week`, `month`, `day_of_year`
   - `days_until_christmas` (days to next Dec 25) — **this is the true recurring seasonal driver.**
   - `is_promo` (from `Promo`), `is_state_holiday`, `is_school_holiday`
   - lag features: `sales_lag_7`, `sales_lag_365` (if span allows)
4. **Inject the decoy feature** `banner_red` (deliverable: documented injection):
   - Default value 0 across all history.
   - In exactly ONE non-holiday window (e.g. a 3-week stretch in spring of year 1), set `banner_red = 1` AND add a correlated bump to sales in that window only (e.g. +15% sales while `banner_red=1`).
   - Critically: the bump happens **once and never recurs.** This makes it provably a fluke — the agent must reject it.
5. Output a single clean dataframe with a `date` index, `sales` target, real features, and `banner_red`.

**Acceptance criteria:** a plot of `sales` shows a clear, repeating December spike across years; `banner_red` shows a single isolated bump that never repeats. Both must be visually obvious. If they aren't, the demo fails downstream — fix here first.

---

## 2. Forecast model

**Deliverable:** `model.py` with a model that supports **two feature configurations**, switchable at predict time (no retraining required — this is the key design decision from the critique).

**Approach:**
- Use a simple, fast, interpretable model: **LightGBM or XGBoost regressor** (gradient-boosted trees). Reliable, fast, gives per-feature importance natively.
- Train ONCE on the full feature set so the model *can* use seasonal features, but control which features are *active* via a feature-mask / config at inference.
- Define two **feature packs**:
  - `pack_default`: `day_of_week`, `month`, `is_promo`, lags, `banner_red`. **Deliberately excludes or under-weights `days_until_christmas`.** This is what causes the visible holiday failure.
  - `pack_holiday`: adds `days_until_christmas` and holiday-proximity features.
- Implement pack-switching by zeroing/masking the inactive features at inference (cheapest path) OR maintaining two pre-fit models. Masking is simpler — do that unless accuracy looks wrong.

**Why no retraining:** the agent's action is flipping the active feature pack (a config change), which is instant and verifiable. Never describe this as "the model learned."

**Acceptance criteria:** with `pack_default`, forecast error (MAPE/RMSE) spikes badly in December. With `pack_holiday`, December error drops sharply. The gap must be large and obvious — engineer the feature packs until it is.

---

## 3. Arize integration

**Deliverable:** `arize_logging.py` + the agent's read path via Arize MCP.

**What to log:** Use Arize's SDK to log, across the simulated timeline:
- predictions vs. actuals (so Arize computes accuracy/error over time)
- per-feature values and, where supported, feature performance / drift
- model version / config tag (so the before/after is attributable)

**What the agent reads (via Arize MCP server):** per-feature performance history over time — specifically the signal that lets it ask "is feature X's predictive contribution rising, and has it risen before in prior cycles?"

**Important:** Arize must feel like the *senses*. The agent's recurring-vs-fluke decision must be grounded in data it pulls from Arize, not invented. Wire this genuinely.

**Fallback if Arize MCP feature-history is thin:** log per-feature rolling correlation-with-target into Arize as a custom metric, and have the agent read that. Either way the recurrence judgment is data-driven.

**Acceptance criteria:** the agent can retrieve, for any simulated date, the recent and historical per-feature performance for `days_until_christmas` and `banner_red`.

---

## 4. The agent (the brain)

**Platform:** Google Cloud Agent Builder, Gemini 3 reasoning.

**Deliverable:** agent definition + tools + the decision logic.

**Tools the agent has:**
1. `get_feature_performance(feature, current_date)` → reads Arize, returns recent contribution + history across prior cycles.
2. `evaluate_recurrence(feature, current_date)` → the brain (below).
3. `switch_feature_pack(pack_name)` → flips active config (and optionally opens a GitLab MR — see §6).
4. `measure_accuracy(window)` → returns forecast error for a window (the verify step).

**The loop (run once per advancing time-step in the demo):**
1. **Observe:** for each candidate feature showing a rising contribution, call `get_feature_performance`.
2. **Decide — `evaluate_recurrence` (THIS MUST BE REAL, NOT A THRESHOLD):**
   - Check whether the feature's predictive lift **repeats across prior cycles** (e.g. did `days_until_christmas` also spike in the same season last year and the year before?).
   - Recurring across ≥2 prior cycles → high confidence it's a real regime.
   - Single isolated spike with no historical precedent → low confidence, classify as fluke.
   - Output: `{verdict: regime|fluke, confidence: 0-1, evidence: "spiked in Dec '13, Dec '14, now Dec '15"}`.
   - Gemini does the reasoning over the retrieved history; the *data* about recurrence comes from Arize. Confidence must be justified by cited evidence, not asserted.
3. **Act or Decline:**
   - `fluke` → log the decline with reasoning. **Take no action.** (the restraint beat)
   - `regime` → call `switch_feature_pack('pack_holiday')`. (the action beat)
4. **Verify:** call `measure_accuracy` on the post-switch window; confirm error dropped; report before/after.

**Acceptance criteria:** on `banner_red`, agent outputs `fluke` + declines, citing no historical recurrence. On `days_until_christmas` in December, agent outputs `regime` + acts, citing prior-year recurrence. Both verdicts must be reproducible and evidence-backed.

---

## 5. Demo UI (the part that wins)

**Deliverable:** a simple web UI (single-page; React or plain HTML/JS). Two synchronized panels driven by the time cursor.

**Panel A — Human/world view (top, large):**
- A "demand forecast vs. actual" chart for the store, OR a simple storefront mock showing predicted vs. actual top products.
- As the cursor enters December under `pack_default`, the forecast **visibly diverges** from actual — underpredicting holiday demand. Make the error bars / mismatch unmissable to a non-expert. This is the *failure the judge feels*.
- After the agent acts, the forecast **snaps back** to tracking actuals. The recovery is the payoff.

**Panel B — Agent activity (bottom):**
- A live log of the agent's reasoning: the decoy-decline beat ("banner_red spiked once, no prior recurrence → ignoring") and the regime-act beat ("days_until_christmas recurring across 2 prior years → switching to holiday strategy").
- Show the confidence score and the cited evidence.

**A time-cursor control** ("advance through the year") so the demo can be driven smoothly in the video, hitting: stable → decoy/decline → holiday break → recognize/act → recover.

**Acceptance criteria:** a non-technical viewer watching only Panel A understands that the system broke and then fixed itself. Panel B explains *why* it was smart (declined noise, acted on real change).

---

## 6. Optional GitLab integration (decide once)

Only include if it stays crisp. If included: `switch_feature_pack` also opens a GitLab MR (via GitLab MCP) changing one line in a `seasonal-config.yaml` — `feature_pack: holiday_v2` — with the agent's reasoning in the MR description. This makes the adaptation a *visible, real artifact*. If it adds any muddle to the 3-minute story, **cut it and submit Arize-only.**

---

## 7. Build order & 30-day mapping

- **Days 1–7:** §1 data layer + confirm both signals are visually obvious + storyboard the video. *(Highest priority — the dataset is the project.)*
- **Days 8–12:** §2 model with two packs + confirm the December failure/recovery gap is large.
- **Days 13–17:** §3 Arize logging + read path.
- **Days 18–24:** §4 agent loop + the recurrence brain; verify both verdicts reproduce.
- **Days 25–28:** §5 UI — the two-panel synchronized view; make failure/recovery legible.
- **Days 29–30:** §6 decision, record 3-min video (stable→decline→break→act→recover), public repo + OSS license in About, hosted URL, select Arize track, submit.

---

## 8. Failure modes to actively prevent (give these to the implementer as guardrails)

1. **Fuzzy recovery** — if the December before/after gap is small, the magic dies. Engineer feature packs until the gap is dramatic. (Phase 2 acceptance gate.)
2. **Threshold-faking the brain** — the recurrence check must genuinely examine prior cycles, not just "contribution > X." Reviewers/judges probe this. (Phase 4 acceptance gate.)
3. **Charts-watching-charts** — without Panel A's human surface, it's just telemetry. Panel A is non-negotiable. (Phase 5 acceptance gate.)
4. **Retraining language** — never say "retrains." Say "switches strategy / activates feature pack." (Copy/UI guardrail.)
5. **Arize as decoration** — the recurrence evidence must come from Arize data, or partner-essentiality fails. (Phase 3+4 gate.)