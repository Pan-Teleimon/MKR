import heapq
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

# ============================================================
# Студент: Селезньов Максим Юрійович
# Група: ЗК-33
# ============================================================

DB_USER = "student"
DB_PASSWORD = "student"
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "meteo"

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)


def section(title):
    print(f"\n{'=' * 70}")
    print(title)
    print('=' * 70)


def load_observations(retries=15, delay=3):

    url = (
        f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )

    engine = create_engine(url)

    for attempt in range(retries):

        try:
            df = pd.read_sql("SELECT * FROM observations", engine)

            print(f"MySQL connected. Rows: {len(df)}")

            return df

        except OperationalError:

            print(f"MySQL not ready ({attempt + 1}/{retries})")

            time.sleep(delay)

    raise RuntimeError("Database connection failed")


# ============================================================
# BLOCK 1
# ============================================================

def block_1_numpy(df_raw):

    section("BLOCK 1 — NUMPY")

    temperature = df_raw["temperature_c"].to_numpy(dtype=float)
    humidity = df_raw["humidity_pct"].to_numpy(dtype=float)
    wind = df_raw["wind_speed_ms"].to_numpy(dtype=float)

    apparent = temperature - (100 - humidity) / 5

    print(
        f"T_app: min={np.nanmin(apparent):.2f}, "
        f"max={np.nanmax(apparent):.2f}"
    )

    temperature_clean = np.where(
        (temperature > 60) | (temperature < -60),
        np.nan,
        temperature
    )

    wind_clean = np.where(
        wind > 100,
        np.nan,
        wind
    )

    mean_t = np.nanmean(temperature_clean)
    median_t = np.nanmedian(temperature_clean)
    std_t = np.nanstd(temperature_clean)

    print(f"Mean temperature: {mean_t:.2f}")
    print(f"Median temperature: {median_t:.2f}")
    print(f"STD temperature: {std_t:.2f}")

    frost_mask = temperature_clean < 0
    hot_mask = temperature_clean > 30

    print(f"Frost observations: {np.sum(frost_mask)}")
    print(f"Hot observations: {np.sum(hot_mask)}")

    max_idx = np.nanargmax(temperature_clean)
    min_idx = np.nanargmin(temperature_clean)

    print("\nMaximum temperature:")
    print(
        df_raw.loc[
            max_idx,
            ["obs_id", "datetime", "temperature_c"]
        ]
    )

    print("\nMinimum temperature:")
    print(
        df_raw.loc[
            min_idx,
            ["obs_id", "datetime", "temperature_c"]
        ]
    )


# ============================================================
# BLOCK 2
# ============================================================

def block_2_cleaning(df_raw):

    section("BLOCK 2 — CLEANING")

    df = df_raw.copy()

    rows_before = len(df)

    print(df.info())
    print(df.describe())

    df["datetime"] = pd.to_datetime(df["datetime"])

    df = df.set_index("datetime")

    before_dups = len(df)

    df = df.drop_duplicates()

    removed_dups = before_dups - len(df)

    print(f"Duplicates removed: {removed_dups}")

    humidity_nulls_before = df["humidity_pct"].isna().sum()

    df["month"] = df.index.month

    df["humidity_pct"] = (
        df.groupby(["city", "month"])["humidity_pct"]
        .transform(lambda x: x.fillna(x.median()))
    )

    humidity_nulls_after = df["humidity_pct"].isna().sum()

    filled_nulls = humidity_nulls_before - humidity_nulls_after

    print(f"Humidity NaN filled: {filled_nulls}")

    before_outliers = len(df)

    df = df[
        (df["temperature_c"] >= -60) &
        (df["temperature_c"] <= 60)
    ]

    df = df[
        (df["wind_speed_ms"].isna()) |
        (
            (df["wind_speed_ms"] >= 0) &
            (df["wind_speed_ms"] <= 60)
        )
    ]

    removed_outliers = before_outliers - len(df)

    print(f"Outliers removed: {removed_outliers}")

    print(f"Rows: {rows_before} -> {len(df)}")

    return df


# ============================================================
# BLOCK 3
# ============================================================

def block_3_analytics(df):

    section("BLOCK 3 — ANALYTICS")

    by_city_temp = (
        df.groupby("city")["temperature_c"]
        .mean()
        .sort_values(ascending=False)
    )

    print("\nAverage temperature by city:")
    print(by_city_temp)

    by_city_precip = (
        df.groupby("city")["precipitation_mm"]
        .sum()
        .sort_values(ascending=False)
    )

    print("\nTotal precipitation:")
    print(by_city_precip)

    monthly_mean = (
        df["temperature_c"]
        .resample("M")
        .mean()
    )

    print("\nMonthly mean temperature:")
    print(monthly_mean)

    pivot = pd.pivot_table(
        df,
        values="temperature_c",
        index="city",
        columns="month",
        aggfunc="mean"
    )

    print("\nPivot table:")
    print(pivot)

    rainy_days = (
        df.groupby(
            [
                "city",
                pd.Grouper(freq="D")
            ]
        )["precipitation_mm"]
        .sum()
        .reset_index()
    )

    rainy_days = (
        rainy_days[rainy_days["precipitation_mm"] > 5]
        .groupby("city")
        .size()
    )

    print("\nRainy days:")
    print(rainy_days)

    monthly_city = (
        df.groupby(
            [
                df.index.year,
                df.index.month
            ]
        )["temperature_c"]
        .mean()
    )

    climate_norm = (
        monthly_city
        .groupby(level=1)
        .mean()
    )

    deviations = []

    for (year, month), value in monthly_city.items():

        deviation = value - climate_norm[month]

        deviations.append(
            (
                year,
                month,
                deviation
            )
        )

    anomaly = max(
        deviations,
        key=lambda x: abs(x[2])
    )

    print(
        f"\nAnomaly month: "
        f"{anomaly[0]}-{anomaly[1]}"
    )

    print(f"Deviation: {anomaly[2]:+.2f}°C")

    return {
        "by_city_temp": by_city_temp,
        "by_city_precip": by_city_precip,
        "monthly_mean": monthly_mean,
        "pivot": pivot
    }


# ============================================================
# BLOCK 4
# ============================================================

def block_4_plots(df, analytics):

    section("BLOCK 4 — PLOTS")

    cities = df["city"].unique()[:3]

    fig, ax = plt.subplots(figsize=(12, 5))

    for city in cities:

        city_data = (
            df[df["city"] == city]
            ["temperature_c"]
            .resample("M")
            .mean()
        )

        ax.plot(
            city_data.index,
            city_data.values,
            label=city
        )

    ax.set_title("Monthly Temperature Dynamics")
    ax.set_xlabel("Month")
    ax.set_ylabel("Temperature °C")
    ax.legend()

    fig.savefig(
        PLOTS_DIR / "01_line_plot.png",
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))

    analytics["by_city_precip"].plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Total Precipitation by City")
    ax.set_xlabel("City")
    ax.set_ylabel("Precipitation mm")

    fig.savefig(
        PLOTS_DIR / "02_bar_plot.png",
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    temp = df["temperature_c"].dropna()

    ax.hist(temp, bins=30)

    ax.axvline(temp.mean(), linestyle="--", label="Mean")
    ax.axvline(temp.median(), linestyle="-.", label="Median")

    ax.set_title("Temperature Distribution")
    ax.set_xlabel("Temperature °C")
    ax.set_ylabel("Frequency")
    ax.legend()

    fig.savefig(
        PLOTS_DIR / "03_histogram.png",
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))

    heatmap = ax.imshow(
        analytics["pivot"],
        aspect="auto"
    )

    ax.set_xticks(
        range(len(analytics["pivot"].columns))
    )

    ax.set_xticklabels(
        analytics["pivot"].columns
    )

    ax.set_yticks(
        range(len(analytics["pivot"].index))
    )

    ax.set_yticklabels(
        analytics["pivot"].index
    )

    ax.set_title("City vs Month Temperature Heatmap")

    plt.colorbar(heatmap)

    fig.savefig(
        PLOTS_DIR / "04_heatmap.png",
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Plots saved")


# ============================================================

def main():

    df_raw = load_observations()

    print(f"Dataset shape: {df_raw.shape}")

    block_1_numpy(df_raw)

    df_clean = block_2_cleaning(df_raw)

    analytics = block_3_analytics(df_clean)

    block_4_plots(df_clean, analytics)


if __name__ == "__main__":
    main()


"""
ВИСНОВКИ

У ході роботи було виконано очищення та аналіз метеорологічних даних
за два роки спостережень. Було виявлено та видалено дублікати,
аномальні значення температури та швидкості вітру, а також
заповнено пропущені значення вологості.

Аналіз показав суттєву сезонність температури:
найвищі значення спостерігались у літні місяці,
а найнижчі — взимку. Також було знайдено аномальний місяць,
де відхилення температури від кліматичної норми було максимальним.

Серед міст можна визначити як тепліші,
так і холодніші регіони, що пояснюється
географічним положенням та кліматичними особливостями.

Отримані результати можуть бути використані
для планування енергоспоживання,
оцінки кліматичних ризиків
та аналізу погодних тенденцій.
"""