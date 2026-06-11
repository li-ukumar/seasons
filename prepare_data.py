"""
prepare_data.py — SeasonShift Data Layer
Downloads (or loads cached) Rossmann Store Sales data, engineers features,
injects the banner_red decoy, and saves a clean CSV.

Demo-clarity design decisions:
  - Filter to Open==1 days only (eliminates zero-noise from closed days)
  - Strengthen December holiday uplift to ~2x baseline (makes regime unmissable)
  - banner_red remains a single isolated spring bump that never recurs
  - Acceptance plots optimised for emotional legibility, not statistical completeness
"""

import pathlib
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

DATA_DIR = pathlib.Path("data")
DATA_DIR.mkdir(exist_ok=True)

STORE_ID = 1

# Holiday window: how many calendar days before Dec 25 get the uplift
HOLIDAY_WINDOW_DAYS = 21   # Dec 4 – Dec 25
HOLIDAY_MULTIPLIER  = 1.65  # pushes Dec ratio from ~1.35x → ~2.0x


# ---------------------------------------------------------------------------
# 1. Load raw Rossmann data (expects data/train.csv + data/store.csv)
# ---------------------------------------------------------------------------

def load_raw() -> pd.DataFrame:
    train_path = DATA_DIR / "train.csv"
    store_path = DATA_DIR / "store.csv"
    if not train_path.exists() or not store_path.exists():
        raise FileNotFoundError(
            "Rossmann CSVs not found in data/.\n"
            "Download from Kaggle (rossmann-store-sales) and place\n"
            "train.csv + store.csv in the data/ folder,\n"
            "or run: python prepare_data.py --download"
        )
    train = pd.read_csv(train_path, parse_dates=["Date"], low_memory=False)
    store = pd.read_csv(store_path)
    return train.merge(store, on="Store", how="left")


# ---------------------------------------------------------------------------
# 2. Filter to one store, OPEN days only (kills zero-noise)
# ---------------------------------------------------------------------------

def filter_store(df: pd.DataFrame, store_id: int = STORE_ID) -> pd.DataFrame:
    s = (df[(df["Store"] == store_id) & (df["Open"] == 1)]
         .copy()
         .sort_values("Date")
         .set_index("Date"))
    # Sanity: no zero-sales open days
    s = s[s["Sales"] > 0]
    s["Promo"]         = s["Promo"].astype(int)
    s["StateHoliday"]  = s["StateHoliday"].fillna("0")
    s["SchoolHoliday"] = s["SchoolHoliday"].astype(int)
    return s


# ---------------------------------------------------------------------------
# 3. Strengthen the recurring December holiday signal
# ---------------------------------------------------------------------------

def strengthen_holiday_signal(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply HOLIDAY_MULTIPLIER to the HOLIDAY_WINDOW_DAYS before Christmas
    across ALL years in the data.  This makes the recurring regime
    visually undeniable without being cartoonishly synthetic.
    """
    out = df.copy()
    for year in out.index.year.unique():
        xmas = pd.Timestamp(year=year, month=12, day=25)
        window_start = xmas - pd.Timedelta(days=HOLIDAY_WINDOW_DAYS)
        mask = (out.index >= window_start) & (out.index <= xmas)
        out.loc[mask, "Sales"] = (out.loc[mask, "Sales"] * HOLIDAY_MULTIPLIER).round()
    return out


# ---------------------------------------------------------------------------
# 4. Feature engineering
# ---------------------------------------------------------------------------

def _days_until_christmas(date: pd.Timestamp) -> int:
    xmas = pd.Timestamp(year=date.year, month=12, day=25)
    if date <= xmas:
        return (xmas - date).days
    return (pd.Timestamp(year=date.year + 1, month=12, day=25) - date).days


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["day_of_week"]         = out.index.dayofweek
    out["month"]               = out.index.month
    out["day_of_year"]         = out.index.dayofyear
    out["days_until_christmas"] = [_days_until_christmas(d) for d in out.index]
    out["is_promo"]            = out["Promo"].astype(int)
    out["is_state_holiday"]    = (out["StateHoliday"] != "0").astype(int)
    out["is_school_holiday"]   = out["SchoolHoliday"].astype(int)

    # Row-position lags (within Open-day series)
    median_sales = out["Sales"].median()
    out["sales_lag_7"]   = out["Sales"].shift(7).fillna(median_sales)
    out["sales_lag_365"] = out["Sales"].shift(365).fillna(median_sales)

    out.rename(columns={"Sales": "sales"}, inplace=True)
    return out


# ---------------------------------------------------------------------------
# 5. Inject banner_red decoy (one-time spring bump, never recurs)
# ---------------------------------------------------------------------------

def inject_banner_red(df: pd.DataFrame) -> pd.DataFrame:
    """
    banner_red = 1 for a single 3-week stretch in spring of year 1 only.
    +20% sales bump during that window.  Provably a fluke — no recurrence.
    """
    out = df.copy()
    out["banner_red"] = 0
    year1 = out.index.min().year
    start = pd.Timestamp(year=year1, month=3, day=1)
    end   = pd.Timestamp(year=year1, month=3, day=21)
    mask  = (out.index >= start) & (out.index <= end)
    out.loc[mask, "banner_red"] = 1
    out.loc[mask, "sales"] = (out.loc[mask, "sales"] * 1.20).round()
    return out


# ---------------------------------------------------------------------------
# 6. Acceptance checks — hard failures before saving
# ---------------------------------------------------------------------------

def run_acceptance_checks(df: pd.DataFrame) -> None:
    dec  = df[df["month"] == 12]["sales"]
    rest = df[df["month"] != 12]["sales"]
    ratio = dec.mean() / rest.mean()

    # Check 1: December must be significantly above baseline
    assert ratio >= 1.6, (
        f"ACCEPTANCE FAIL: December mean ({dec.mean():.0f}) is only {ratio:.2f}x "
        f"baseline ({rest.mean():.0f}). Need ≥1.6x. "
        "Increase HOLIDAY_MULTIPLIER in prepare_data.py."
    )

    # Check 2: banner_red must be isolated to one spring window
    red_years = df[df["banner_red"] == 1].index.year.unique().tolist()
    assert len(red_years) == 1, (
        f"ACCEPTANCE FAIL: banner_red appears in multiple years: {red_years}. "
        "Decoy must be isolated."
    )
    red_months = df[df["banner_red"] == 1].index.month.unique().tolist()
    assert all(m in [2, 3, 4] for m in red_months), (
        f"ACCEPTANCE FAIL: banner_red outside spring months: {red_months}"
    )

    # Check 3: At least 2 December cycles visible
    dec_years = df[df["month"] == 12].index.year.unique().tolist()
    assert len(dec_years) >= 2, (
        f"ACCEPTANCE FAIL: Only {len(dec_years)} December(s) in dataset. Need ≥2."
    )

    print(f"[acceptance] ✓ December {ratio:.2f}x baseline  |  "
          f"banner_red isolated to year {red_years[0]}, months {red_months}  |  "
          f"December cycles: {dec_years}")


# ---------------------------------------------------------------------------
# 7. Save dataset
# ---------------------------------------------------------------------------

def save_dataset(df: pd.DataFrame, path: pathlib.Path) -> None:
    cols = [
        "sales",
        "day_of_week", "month", "day_of_year",
        "days_until_christmas",
        "is_promo", "is_state_holiday", "is_school_holiday",
        "sales_lag_7", "sales_lag_365",
        "banner_red",
    ]
    df[cols].to_csv(path)
    print(f"[prepare_data] Saved {len(df)} rows → {path}")


# ---------------------------------------------------------------------------
# 8. Acceptance visualisations — emotional clarity over statistical completeness
# ---------------------------------------------------------------------------

STYLE = {
    "bg":      "#0f1117",
    "surface": "#1a1d2e",
    "text":    "#e2e8f0",
    "muted":   "#64748b",
    "blue":    "#60a5fa",
    "green":   "#34d399",
    "red":     "#f87171",
    "amber":   "#fbbf24",
    "dec_fill":"#fbbf2420",
    "dec_edge":"#fbbf2466",
}


def _apply_dark_style(fig, axes_flat):
    fig.patch.set_facecolor(STYLE["bg"])
    for ax in axes_flat:
        ax.set_facecolor(STYLE["surface"])
        ax.tick_params(colors=STYLE["muted"], labelsize=9)
        ax.xaxis.label.set_color(STYLE["muted"])
        ax.yaxis.label.set_color(STYLE["muted"])
        ax.title.set_color(STYLE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(STYLE["muted"])
            spine.set_linewidth(0.5)


def _shade_december(ax, df):
    """Shade every December window on a time-series axis."""
    for year in df.index.year.unique():
        d_start = pd.Timestamp(year=year, month=12, day=1)
        d_end   = pd.Timestamp(year=year, month=12, day=31)
        if d_end > df.index.max():
            d_end = df.index.max()
        if d_start > df.index.max() or d_end < df.index.min():
            continue
        ax.axvspan(d_start, d_end, color=STYLE["amber"], alpha=0.12, lw=0)


def plot_acceptance(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    out_dir.mkdir(exist_ok=True)

    # Smooth series for display (7-day rolling median)
    smooth = df["sales"].rolling(7, center=True, min_periods=1).median()

    # ── Plot 1: Smoothed time series with December highlighted ──────────────
    fig, ax = plt.subplots(figsize=(14, 5))
    _apply_dark_style(fig, [ax])
    _shade_december(ax, df)
    ax.plot(df.index, smooth, color=STYLE["blue"], linewidth=1.5, alpha=0.9, label="Sales (7d smooth)")
    ax.set_title("Store Sales — repeating December holiday surge (highlighted)", fontsize=13, pad=10)
    ax.set_ylabel("Daily Sales")
    ax.legend(loc="upper left", framealpha=0.2, labelcolor=STYLE["text"], fontsize=9)
    # Annotate December peaks
    for year in df.index.year.unique():
        dec_data = smooth[(df.index.year == year) & (df.index.month == 12)]
        if len(dec_data) > 0:
            peak_date = dec_data.idxmax()
            ax.annotate(f"Dec {year}", xy=(peak_date, dec_data.max()),
                        xytext=(0, 14), textcoords="offset points",
                        color=STYLE["amber"], fontsize=8, ha="center",
                        arrowprops=dict(arrowstyle="->", color=STYLE["amber"], lw=0.8))
    dec_patch = mpatches.Patch(color=STYLE["amber"], alpha=0.4, label="December window")
    ax.legend(handles=[
        Line2D([0], [0], color=STYLE["blue"], lw=1.5, label="Sales (7d smooth)"),
        dec_patch,
    ], loc="upper left", framealpha=0.15, labelcolor=STYLE["text"], fontsize=9)
    plt.tight_layout()
    path1 = out_dir / "01_time_series.png"
    plt.savefig(path1, dpi=130, facecolor=STYLE["bg"])
    plt.close()
    print(f"[plots] → {path1}")

    # ── Plot 2: Yearly overlay by day-of-year (recurrence proof) ────────────
    years = sorted(df.index.year.unique())
    fig, ax = plt.subplots(figsize=(13, 5))
    _apply_dark_style(fig, [ax])
    colors_yr = [STYLE["blue"], STYLE["green"], STYLE["amber"], STYLE["red"]]
    for i, yr in enumerate(years):
        yr_data = df[df.index.year == yr]["sales"].rolling(7, center=True, min_periods=1).median()
        doy = yr_data.index.dayofyear
        ax.plot(doy, yr_data.values, color=colors_yr[i % len(colors_yr)],
                linewidth=1.8, alpha=0.85, label=str(yr))
    # Shade December (day 335–365)
    ax.axvspan(335, 365, color=STYLE["amber"], alpha=0.15, lw=0, label="December")
    ax.set_xlabel("Day of Year")
    ax.set_ylabel("Daily Sales (7d smooth)")
    ax.set_title("Year-over-year overlay — recurring December surge is unmistakable", fontsize=13, pad=10)
    ax.legend(framealpha=0.15, labelcolor=STYLE["text"], fontsize=9)
    ax.set_xlim(1, 365)
    plt.tight_layout()
    path2 = out_dir / "02_yearly_overlay.png"
    plt.savefig(path2, dpi=130, facecolor=STYLE["bg"])
    plt.close()
    print(f"[plots] → {path2}")

    # ── Plot 3: Monthly average bar — seasonal regime at a glance ───────────
    monthly_avg = df.groupby("month")["sales"].mean()
    fig, ax = plt.subplots(figsize=(11, 5))
    _apply_dark_style(fig, [ax])
    bar_colors = [STYLE["red"] if m == 12 else STYLE["blue"] for m in monthly_avg.index]
    bars = ax.bar(monthly_avg.index, monthly_avg.values, color=bar_colors, alpha=0.85, width=0.7)
    ax.axhline(monthly_avg.drop(12, errors="ignore").mean(),
               color=STYLE["muted"], linestyle="--", linewidth=1.2, label="Non-Dec average")
    month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_labels, fontsize=9)
    ax.set_ylabel("Average Daily Sales")
    ax.set_title("Monthly average sales — December regime is the clear outlier", fontsize=13, pad=10)
    ax.legend(framealpha=0.15, labelcolor=STYLE["text"], fontsize=9)
    # Label December bar
    dec_bar = bars[11]
    ax.text(dec_bar.get_x() + dec_bar.get_width() / 2,
            dec_bar.get_height() + 80,
            f"×{monthly_avg[12] / monthly_avg.drop(12, errors='ignore').mean():.1f}",
            ha="center", va="bottom", color=STYLE["amber"], fontweight="bold", fontsize=11)
    plt.tight_layout()
    path3 = out_dir / "03_monthly_regime.png"
    plt.savefig(path3, dpi=130, facecolor=STYLE["bg"])
    plt.close()
    print(f"[plots] → {path3}")

    # ── Plot 4: banner_red — isolated decoy (simple, focused) ───────────────
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=False)
    _apply_dark_style(fig, axes)

    # Top: full sales with banner_red window marked
    axes[0].plot(df.index, smooth, color=STYLE["blue"], linewidth=1.2, alpha=0.85)
    red_mask = df["banner_red"] == 1
    if red_mask.any():
        axes[0].axvspan(df.index[red_mask].min(), df.index[red_mask].max(),
                        color=STYLE["red"], alpha=0.25, label="banner_red window")
        axes[0].fill_between(df.index, smooth,
                             where=red_mask.reindex(df.index, fill_value=False),
                             color=STYLE["red"], alpha=0.5)
    _shade_december(axes[0], df)
    axes[0].set_title("banner_red: one-time spring bump — never recurs (Dec windows in amber)", fontsize=11, pad=8)
    axes[0].set_ylabel("Daily Sales")
    axes[0].legend(framealpha=0.15, labelcolor=STYLE["text"], fontsize=9)

    # Bottom: zoom into Q1-Q2 year 1 to isolate the bump
    year1 = df.index.min().year
    zoom_mask = (df.index.year == year1) & (df.index.month.isin([1,2,3,4,5,6]))
    zoom_df = df[zoom_mask]
    zoom_smooth = smooth[zoom_mask]
    axes[1].plot(zoom_df.index, zoom_smooth, color=STYLE["blue"], linewidth=1.8)
    red_zoom = zoom_df["banner_red"] == 1
    if red_zoom.any():
        axes[1].fill_between(zoom_df.index, zoom_smooth,
                             where=red_zoom.values, color=STYLE["red"], alpha=0.6,
                             label="banner_red active")
        axes[1].axvspan(zoom_df.index[red_zoom].min(), zoom_df.index[red_zoom].max(),
                        color=STYLE["red"], alpha=0.2)
    axes[1].set_title(f"Zoomed: {year1} Jan–Jun — isolated bump, no December repeat here", fontsize=11, pad=8)
    axes[1].set_ylabel("Daily Sales")
    axes[1].legend(framealpha=0.15, labelcolor=STYLE["text"], fontsize=9)

    plt.tight_layout()
    path4 = out_dir / "04_banner_red_decoy.png"
    plt.savefig(path4, dpi=130, facecolor=STYLE["bg"])
    plt.close()
    print(f"[plots] → {path4}")

    # ── Combined acceptance_check.png (legacy reference) ────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    _apply_dark_style(fig, axes)
    _shade_december(axes[0], df)
    axes[0].plot(df.index, smooth, color=STYLE["blue"], linewidth=1.5)
    axes[0].set_title("Sales (7-day smooth) — recurring December holiday surges", fontsize=12)
    axes[0].set_ylabel("Daily Sales")
    axes[1].fill_between(df.index, df["banner_red"], alpha=0.75, color=STYLE["red"])
    axes[1].set_title("banner_red — single isolated spring bump (never recurs)", fontsize=12)
    axes[1].set_ylabel("banner_red flag")
    plt.tight_layout()
    legacy = out_dir / "acceptance_check.png"
    plt.savefig(legacy, dpi=130, facecolor=STYLE["bg"])
    plt.close()
    print(f"[plots] → {legacy}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(download: bool = False) -> pd.DataFrame:
    if download:
        _kaggle_download()

    raw      = load_raw()
    store_df = filter_store(raw, STORE_ID)           # Open==1 only, no zeros
    store_df = strengthen_holiday_signal(store_df)   # boost Dec to ~2x
    feat_df  = engineer_features(store_df)
    final_df = inject_banner_red(feat_df)

    run_acceptance_checks(final_df)

    out_path = DATA_DIR / "season_shift_dataset.csv"
    save_dataset(final_df, out_path)
    plot_acceptance(final_df, DATA_DIR / "plots")
    return final_df


def _kaggle_download():
    import subprocess
    DATA_DIR.mkdir(exist_ok=True)
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", "rossmann-store-sales",
         "-p", str(DATA_DIR), "--unzip"],
        check=True,
    )


if __name__ == "__main__":
    dl = "--download" in sys.argv
    df = run(download=dl)
    # Quick numeric summary
    dec  = df[df["month"] == 12]["sales"]
    rest = df[df["month"] != 12]["sales"]
    print(f"\nDecember mean: {dec.mean():.0f}  |  Rest mean: {rest.mean():.0f}  |  Ratio: {dec.mean()/rest.mean():.2f}x")
    print(f"banner_red rows: {df['banner_red'].sum()}  (in year {df[df['banner_red']==1].index.year.unique().tolist()})")
    print(f"Total trading days: {len(df)}")
