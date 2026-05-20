"""
analytics.py
============
Tashkent Housing Market — Exploratory Data Analysis (EDA)
----------------------------------------------------------
Reads  : tashkent_housing_clean.csv  (produced by scraper.py)
Outputs: summary statistics logged to console
         charts/01_avg_price_by_district.png
         charts/02_size_vs_price_scatter.png
         charts/03_price_distribution.png
         charts/04_rooms_vs_price_box.png

Design principles
-----------------
- Computation is fully separated from visualisation.
- All figures are saved in non-interactive mode (Agg backend).
- Every step uses structured logging, not bare print() calls.
- No machine learning or predictive modelling — pure EDA.
"""

import logging
import os

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — must be set before pyplot
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths & global style
# ---------------------------------------------------------------------------
INPUT_FILE  = "tashkent_housing_clean.csv"
CHARTS_DIR  = "charts"

# Colour palette — warm Uzbek-inspired tones
PALETTE = [
    "#C0392B", "#E67E22", "#F1C40F", "#27AE60",
    "#2980B9", "#8E44AD", "#16A085", "#D35400",
    "#2C3E50", "#7F8C8D",
]

# Global Matplotlib / Seaborn style
sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams.update({
    "figure.dpi":        150,
    "savefig.dpi":       150,
    "figure.facecolor":  "white",
    "axes.facecolor":    "#FAFAFA",
    "axes.edgecolor":    "#CCCCCC",
    "axes.titleweight":  "bold",
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "font.family":       "DejaVu Sans",
})


# ===========================================================================
# SECTION 1: DATA LOADING & VALIDATION
# ===========================================================================

def load_data(filepath: str = INPUT_FILE) -> pd.DataFrame:
    """
    Load the cleaned housing CSV and validate its schema.

    Parameters
    ----------
    filepath : str
        Path to the CSV file produced by scraper.py.

    Returns
    -------
    pd.DataFrame
        Validated DataFrame ready for EDA.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    ValueError
        If required columns are absent.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"'{filepath}' not found.  Run  python scraper.py  first."
        )

    df = pd.read_csv(filepath, encoding="utf-8")
    log.info("Loaded '%s' — %d rows × %d columns.", filepath, len(df), len(df.columns))

    required_cols = {"district", "price_usd", "size_m2", "rooms", "price_per_m2"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Cast types defensively
    df["price_usd"]    = pd.to_numeric(df["price_usd"],    errors="coerce")
    df["size_m2"]      = pd.to_numeric(df["size_m2"],      errors="coerce")
    df["rooms"]        = pd.to_numeric(df["rooms"],        errors="coerce").astype("Int64")
    df["price_per_m2"] = pd.to_numeric(df["price_per_m2"], errors="coerce")

    # Drop rows with missing critical values (shouldn't exist post-cleaning)
    before = len(df)
    df = df.dropna(subset=["price_usd", "size_m2"])
    if len(df) < before:
        log.warning("Dropped %d rows with null critical values.", before - len(df))

    log.info("Districts present: %s", sorted(df["district"].unique()))
    return df


# ===========================================================================
# SECTION 2: OUTLIER HANDLING
# ===========================================================================

def remove_extreme_outliers(
    df: pd.DataFrame,
    col: str,
    lower_pct: float = 0.01,
    upper_pct: float = 0.99,
) -> pd.DataFrame:
    """
    Remove extreme statistical outliers from a numeric column using
    percentile fencing.  Records outside [lower_pct, upper_pct] are dropped.

    Parameters
    ----------
    df : pd.DataFrame
    col : str
        Column to fence.
    lower_pct : float
        Lower percentile cutoff (default 1 %).
    upper_pct : float
        Upper percentile cutoff (default 99 %).

    Returns
    -------
    pd.DataFrame
        DataFrame with outliers removed.
    """
    lo = df[col].quantile(lower_pct)
    hi = df[col].quantile(upper_pct)
    mask = df[col].between(lo, hi)
    removed = (~mask).sum()
    if removed:
        log.info(
            "Outlier removal on '%s': fence [%.0f, %.0f] — dropped %d records.",
            col, lo, hi, removed,
        )
    return df[mask].copy()


# ===========================================================================
# SECTION 3: SUMMARY STATISTICS
# ===========================================================================

def compute_district_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate key housing metrics grouped by Tashkent district.

    Computed metrics per district:
      - listing_count   : number of listings
      - avg_price_usd   : mean price in USD
      - median_price_usd: median price in USD
      - avg_size_m2     : mean apartment size
      - avg_price_per_m2: mean price per square metre
      - avg_rooms       : mean number of rooms

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        One row per district, sorted descending by avg_price_per_m2.
    """
    stats = (
        df.groupby("district", sort=False)
        .agg(
            listing_count    = ("price_usd",    "count"),
            avg_price_usd    = ("price_usd",    "mean"),
            median_price_usd = ("price_usd",    "median"),
            avg_size_m2      = ("size_m2",      "mean"),
            avg_price_per_m2 = ("price_per_m2", "mean"),
            avg_rooms        = ("rooms",        "mean"),
        )
        .reset_index()
    )

    # Round for readability
    for col in ["avg_price_usd", "median_price_usd", "avg_size_m2",
                "avg_price_per_m2"]:
        stats[col] = stats[col].round(2)
    stats["avg_rooms"] = stats["avg_rooms"].round(1)

    stats = stats.sort_values("avg_price_per_m2", ascending=False)
    return stats


def log_global_stats(df: pd.DataFrame) -> None:
    """
    Log high-level market overview statistics to the console.

    Parameters
    ----------
    df : pd.DataFrame
    """
    log.info("╔═══════════════════════════════════════════════╗")
    log.info("║        TASHKENT HOUSING MARKET — OVERVIEW     ║")
    log.info("╚═══════════════════════════════════════════════╝")
    log.info("  Total listings analysed : %d",        len(df))
    log.info("  Districts covered        : %d",        df["district"].nunique())
    log.info("  ─────────────────────────────────────────────")
    log.info("  Price (USD)")
    log.info("    Mean   : $%s",   f'{df["price_usd"].mean():,.0f}')
    log.info("    Median : $%s",   f'{df["price_usd"].median():,.0f}')
    log.info("    Min    : $%s",   f'{df["price_usd"].min():,.0f}')
    log.info("    Max    : $%s",   f'{df["price_usd"].max():,.0f}')
    log.info("  ─────────────────────────────────────────────")
    log.info("  Price per m² (USD/m²)")
    log.info("    Mean   : $%.0f/m²", df["price_per_m2"].mean())
    log.info("    Median : $%.0f/m²", df["price_per_m2"].median())
    log.info("  ─────────────────────────────────────────────")
    log.info("  Size (m²)")
    log.info("    Mean   : %.1f m²",  df["size_m2"].mean())
    log.info("    Median : %.1f m²",  df["size_m2"].median())
    log.info("  ─────────────────────────────────────────────")
    log.info("  Rooms distribution:\n%s",
             df["rooms"].value_counts().sort_index().to_string())


def log_district_stats(stats: pd.DataFrame) -> None:
    """
    Log per-district aggregated statistics in a clean tabular format.

    Parameters
    ----------
    stats : pd.DataFrame
        Output of compute_district_stats().
    """
    log.info("\n╔═══════════════════════════════════════════════════════════════════╗")
    log.info("║            PER-DISTRICT MARKET STATISTICS                         ║")
    log.info("╚═══════════════════════════════════════════════════════════════════╝")

    header = (
        f"{'District':<18} {'Listings':>8} {'Avg Price $':>12} "
        f"{'Median $':>10} {'Avg m²':>8} {'$/m²':>8} {'Rooms':>6}"
    )
    separator = "─" * len(header)
    log.info(header)
    log.info(separator)

    for _, row in stats.iterrows():
        log.info(
            "%-18s %8d %12s %10s %8.1f %8.0f %6.1f",
            row["district"],
            row["listing_count"],
            f'{row["avg_price_usd"]:,.0f}',
            f'{row["median_price_usd"]:,.0f}',
            row["avg_size_m2"],
            row["avg_price_per_m2"],
            row["avg_rooms"],
        )

    log.info(separator)
    # Highlight top and bottom district
    top = stats.iloc[0]
    bot = stats.iloc[-1]
    log.info("  Most expensive district  → %s ($%.0f/m²)",
             top["district"], top["avg_price_per_m2"])
    log.info("  Most affordable district → %s ($%.0f/m²)",
             bot["district"], bot["avg_price_per_m2"])
    premium_pct = (
        (top["avg_price_per_m2"] - bot["avg_price_per_m2"])
        / bot["avg_price_per_m2"] * 100
    )
    log.info("  Premium gap              → %.1f%% more expensive", premium_pct)


# ===========================================================================
# SECTION 4: VISUALISATION HELPERS
# ===========================================================================

def _ensure_charts_dir() -> None:
    """Create the charts output directory if it does not already exist."""
    os.makedirs(CHARTS_DIR, exist_ok=True)


def _save_figure(fig: plt.Figure, filename: str) -> None:
    """
    Save a Matplotlib figure to the charts directory and close it.

    Parameters
    ----------
    fig : plt.Figure
    filename : str
        Bare filename (e.g. '01_chart.png'); will be placed in CHARTS_DIR.
    """
    path = os.path.join(CHARTS_DIR, filename)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("  Chart saved → %s", path)


# ===========================================================================
# SECTION 5: CHARTS
# ===========================================================================

def chart_avg_price_by_district(stats: pd.DataFrame) -> None:
    """
    Horizontal bar chart — Average listing price (USD) per district.

    Districts are sorted by average price (highest at top) so the ranking
    is immediately readable.

    Parameters
    ----------
    stats : pd.DataFrame
        Output of compute_district_stats().
    """
    data = stats.sort_values("avg_price_usd", ascending=True)
    n = len(data)
    colors = PALETTE[:n] if n <= len(PALETTE) else sns.color_palette("husl", n)

    fig, ax = plt.subplots(figsize=(10, 5.5))

    bars = ax.barh(
        data["district"],
        data["avg_price_usd"],
        color=colors,
        edgecolor="white",
        linewidth=0.6,
        height=0.65,
    )

    # Value labels at end of each bar
    for bar, val in zip(bars, data["avg_price_usd"]):
        ax.text(
            bar.get_width() + data["avg_price_usd"].max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"${val:,.0f}",
            va="center", ha="left",
            fontsize=8.5, color="#2C3E50", fontweight="bold",
        )

    ax.set_xlabel("Average Listing Price (USD)", labelpad=8)
    ax.set_title(
        "Average Apartment Price by Tashkent District",
        pad=14,
    )
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"${x:,.0f}"
    ))
    ax.set_xlim(0, data["avg_price_usd"].max() * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    # Subtle annotation
    ax.text(
        0.98, 0.02,
        "Source: OLX.uz / Synthetic Market Data",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7, color="grey", style="italic",
    )

    fig.tight_layout()
    _save_figure(fig, "01_avg_price_by_district.png")


def chart_size_vs_price_scatter(df: pd.DataFrame) -> None:
    """
    Scatter plot — Apartment size (m²) vs. Listing price (USD).

    Points are colour-coded by district and sized by number of rooms so
    three dimensions of information are visible simultaneously.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned listing-level data.
    """
    districts = sorted(df["district"].unique())
    color_map  = {d: PALETTE[i % len(PALETTE)] for i, d in enumerate(districts)}
    df["color"] = df["district"].map(color_map)

    # Marker size proportional to rooms
    marker_sizes = df["rooms"].clip(1, 6) * 18

    fig, ax = plt.subplots(figsize=(11, 6.5))

    for district in districts:
        subset = df[df["district"] == district]
        ax.scatter(
            subset["size_m2"],
            subset["price_usd"],
            c=color_map[district],
            s=subset["rooms"].clip(1, 6) * 18,
            alpha=0.55,
            edgecolors="white",
            linewidths=0.4,
            label=district,
            zorder=2,
        )

    # Trend line (OLS via numpy polyfit)
    mask = df["size_m2"].notna() & df["price_usd"].notna()
    x_vals = df.loc[mask, "size_m2"].values
    y_vals = df.loc[mask, "price_usd"].values
    coeffs = np.polyfit(x_vals, y_vals, deg=1)
    poly   = np.poly1d(coeffs)
    x_line = np.linspace(x_vals.min(), x_vals.max(), 300)
    ax.plot(
        x_line, poly(x_line),
        color="#2C3E50", linewidth=1.8, linestyle="--",
        label=f"Trend  (slope ≈ ${coeffs[0]:,.0f}/m²)",
        zorder=3,
    )

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"${y:,.0f}"))
    ax.set_xlabel("Apartment Size (m²)", labelpad=8)
    ax.set_ylabel("Listing Price (USD)", labelpad=8)
    ax.set_title(
        "Apartment Size vs. Price — Tashkent Housing Market\n"
        "(marker size = number of rooms)",
        pad=14,
    )

    legend = ax.legend(
        loc="upper left",
        framealpha=0.85,
        fontsize=8,
        title="District",
        title_fontsize=8.5,
        ncol=2,
    )
    legend.get_frame().set_edgecolor("#CCCCCC")

    ax.grid(linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)

    ax.text(
        0.98, 0.02,
        "Source: OLX.uz / Synthetic Market Data",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7, color="grey", style="italic",
    )

    fig.tight_layout()
    _save_figure(fig, "02_size_vs_price_scatter.png")


def chart_price_distribution(df: pd.DataFrame) -> None:
    """
    KDE + histogram — Distribution of listing prices (USD).

    Shows skew/bimodality in the price distribution and marks the
    mean and median with vertical reference lines.

    Parameters
    ----------
    df : pd.DataFrame
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    sns.histplot(
        df["price_usd"],
        bins=40,
        kde=True,
        color="#2980B9",
        alpha=0.55,
        edgecolor="white",
        linewidth=0.4,
        ax=ax,
        line_kws={"linewidth": 2, "color": "#1A5276"},
    )

    mean_val   = df["price_usd"].mean()
    median_val = df["price_usd"].median()

    ax.axvline(mean_val,   color="#C0392B", linewidth=1.8,
               linestyle="--", label=f"Mean   ${mean_val:,.0f}")
    ax.axvline(median_val, color="#27AE60", linewidth=1.8,
               linestyle="-",  label=f"Median ${median_val:,.0f}")

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
    ax.set_xlabel("Listing Price (USD)", labelpad=8)
    ax.set_ylabel("Frequency", labelpad=8)
    ax.set_title("Distribution of Apartment Prices — Tashkent", pad=14)
    ax.legend(framealpha=0.85, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    _save_figure(fig, "03_price_distribution.png")


def chart_rooms_vs_price_box(df: pd.DataFrame) -> None:
    """
    Box plot — Listing price by number of rooms.

    Highlights the relationship between apartment size (rooms) and price
    quartiles, with the number of listings shown above each box.

    Parameters
    ----------
    df : pd.DataFrame
    """
    # Keep only room counts with ≥10 listings
    room_counts = df["rooms"].value_counts()
    valid_rooms = room_counts[room_counts >= 10].index.tolist()
    plot_df = df[df["rooms"].isin(valid_rooms)].copy()
    plot_df["rooms"] = plot_df["rooms"].astype(str) + "BR"

    ordered_rooms = [f"{r}BR" for r in sorted(
        [int(x.replace("BR", "")) for x in plot_df["rooms"].unique()]
    )]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bp = sns.boxplot(
        data=plot_df,
        x="rooms", y="price_usd",
        hue="rooms",
        order=ordered_rooms,
        hue_order=ordered_rooms,
        palette=PALETTE[:len(ordered_rooms)],
        linewidth=1.2,
        flierprops={"marker": "o", "markersize": 3,
                    "markerfacecolor": "grey", "alpha": 0.4},
        ax=ax,
        width=0.55,
        legend=False,
    )

    # Annotation: number of listings above each box
    for i, r in enumerate(ordered_rooms):
        n = plot_df[plot_df["rooms"] == r]["price_usd"].count()
        y_max = plot_df[plot_df["rooms"] == r]["price_usd"].quantile(0.95)
        ax.text(
            i, y_max * 1.02,
            f"n={n}",
            ha="center", va="bottom", fontsize=8.5, color="#555",
        )

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"${y/1000:.0f}k"))
    ax.set_xlabel("Number of Rooms", labelpad=8)
    ax.set_ylabel("Listing Price (USD)", labelpad=8)
    ax.set_title("Apartment Price by Number of Rooms — Tashkent", pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    ax.text(
        0.98, 0.02,
        "Source: OLX.uz / Synthetic Market Data",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7, color="grey", style="italic",
    )

    fig.tight_layout()
    _save_figure(fig, "04_rooms_vs_price_box.png")


# ===========================================================================
# SECTION 6: MAIN ORCHESTRATOR
# ===========================================================================

def run_analysis() -> None:
    """
    End-to-end EDA pipeline entry point.

    Steps
    -----
    1. Load and validate the cleaned CSV.
    2. Remove any remaining extreme outliers.
    3. Compute and log global summary statistics.
    4. Compute and log per-district statistics.
    5. Generate and save all visualisation charts.
    """
    log.info("╔══════════════════════════════════════════════════════╗")
    log.info("║  Tashkent Housing Market — Exploratory Data Analysis  ║")
    log.info("╚══════════════════════════════════════════════════════╝")

    # ---- 1. Load ----
    try:
        df = load_data(INPUT_FILE)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return

    # ---- 2. Outlier guard ----
    df = remove_extreme_outliers(df, "price_usd",    0.01, 0.99)
    df = remove_extreme_outliers(df, "size_m2",      0.01, 0.99)
    df = remove_extreme_outliers(df, "price_per_m2", 0.01, 0.99)

    if df.empty:
        log.error("Dataset is empty after outlier removal. Cannot proceed.")
        return

    # ---- 3. Global stats ----
    log_global_stats(df)

    # ---- 4. District stats ----
    stats = compute_district_stats(df)
    log_district_stats(stats)

    # ---- 5. Charts ----
    _ensure_charts_dir()
    log.info("Generating charts → directory: '%s/'", CHARTS_DIR)

    try:
        chart_avg_price_by_district(stats)
        log.info("  [1/4] Average price by district — DONE")
    except Exception as exc:
        log.error("Chart 1 failed: %s", exc)

    try:
        chart_size_vs_price_scatter(df)
        log.info("  [2/4] Size vs Price scatter — DONE")
    except Exception as exc:
        log.error("Chart 2 failed: %s", exc)

    try:
        chart_price_distribution(df)
        log.info("  [3/4] Price distribution — DONE")
    except Exception as exc:
        log.error("Chart 3 failed: %s", exc)

    try:
        chart_rooms_vs_price_box(df)
        log.info("  [4/4] Rooms vs Price box plot — DONE")
    except Exception as exc:
        log.error("Chart 4 failed: %s", exc)

    log.info("═" * 56)
    log.info("✓ EDA complete.  All charts saved to '%s/'.", CHARTS_DIR)
    log.info("═" * 56)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run_analysis()
