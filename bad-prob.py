"""
Exposure-adjusted over-representation of crashes by day type and time of day.

ratio = (share of crashes in a cell) / (share of vehicle-km in that cell)
ratio > 1 means more crashes than driving volume alone would predict.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================================
# 1. INPUTS (edit these)
# =====================================================================

DAY_TYPES = ["weekend", "weekday"]
TIME_BLOCKS = ["00:00-05:59", "06:00-11:59", "12:00-17:59", "18:00-23:59"]

# Vehicle-km (x 1,000,000). Source: StatCan 23-10-0174-01, 2009,
# Canada excl. territories, total vehicles. Rows = day type, cols = time block.
VKT = pd.DataFrame(
    [
        [2937.0, 28024.0, 41684.5, 16620.6],    # weekends and holidays
        [7582.8, 84793.2, 107586.9, 43202.9],   # weekdays
    ],
    index=DAY_TYPES,
    columns=TIME_BLOCKS,
)

# Manual scenario overrides, applied on top of VKT.
# Example: {("weekend", "18:00-23:59"): 18000.0}
VKT_OVERRIDES = {}

# StatCan quality letters (A = excellent, B = very good). Reference only.
QUALITY = pd.DataFrame(
    [["B", "A", "A", "A"],
     ["A", "A", "A", "A"]],
    index=DAY_TYPES,
    columns=TIME_BLOCKS,
)

# NCDB C_WDAY codes. ASSUMPTION: 1=Sunday ... 7=Saturday. Check your codebook.
WEEKEND_CODES = {6, 7}
WEEKDAY_CODES = {1, 2, 3, 4, 5}

MIN_COUNT = 30              # cells with fewer crashes are flagged low-support
RATIO_CLIP = (0.5, 5.0)     # keeps extreme cells from dominating
DATA_FILES = ["data/v0_train+wday.csv", "data/v0_eval+wday.csv"]


# =====================================================================
# 2. Exposure table (with overrides applied)
# =====================================================================

def get_vkt():
    vkt = VKT.copy()
    for (day, block), km in VKT_OVERRIDES.items():
        vkt.loc[day, block] = km
    return vkt


# =====================================================================
# 3. Load crashes and assign day type / time block
# =====================================================================

def load_crashes():
    frames = [pd.read_csv(f, low_memory=False) for f in DATA_FILES]
    return pd.concat(frames, ignore_index=True)


def assign_cells(df):
    d = df.copy()
    d["hr"] = pd.to_numeric(d["C_HOUR"], errors="coerce")
    d["wd"] = pd.to_numeric(d["C_WDAY"], errors="coerce")
    d = d[d["hr"].between(0, 23) & d["wd"].notna()].copy()

    d["day_type"] = np.select(
        [d["wd"].isin(WEEKEND_CODES), d["wd"].isin(WEEKDAY_CODES)],
        ["weekend", "weekday"],
        default="other",
    )
    d = d[d["day_type"] != "other"].copy()
    d["block"] = (d["hr"].astype(int) // 6).map(dict(enumerate(TIME_BLOCKS)))
    return d


def crash_counts(d):
    return (pd.crosstab(d["day_type"], d["block"])
            .reindex(index=DAY_TYPES, columns=TIME_BLOCKS, fill_value=0))


# =====================================================================
# 4. Ratios
# =====================================================================

def compute_ratios(counts, vkt):
    N = counts.values.sum()
    K = vkt.values.sum()
    R = {"counts": counts, "low_support": counts < MIN_COUNT}

    # A. Joint: day type x time block (crash share / km share)
    R["joint"] = (counts / N) / (vkt / K)

    # B. Hour effect with day type held fixed (isolates time of day)
    R["within_day"] = (counts.div(counts.sum(axis=1), axis=0)
                       / vkt.div(vkt.sum(axis=1), axis=0))

    # C. Day type alone (weekday vs weekend, all hours combined)
    R["day_type"] = (counts.sum(axis=1) / N) / (vkt.sum(axis=1) / K)

    # D. Time block alone (all days combined)
    R["time_block"] = (counts.sum(axis=0) / N) / (vkt.sum(axis=0) / K)
    return R


# =====================================================================
# 5. Lookup for a single situation
# =====================================================================

def time_factor(R, day_type, hour, floor=1.0):
    """
    Multiplier for a given day type and hour, from the joint ratio.
    The joint cell already includes both day type and hour, so don't
    multiply the marginal ratios on top of it (that double-counts).
    """
    block = TIME_BLOCKS[int(hour) // 6]
    if R["low_support"].loc[day_type, block]:
        return 1.0
    r = float(np.clip(R["joint"].loc[day_type, block], *RATIO_CLIP))
    return max(r, floor)


# =====================================================================
# 6. Run
# =====================================================================

def main():
    vkt = get_vkt()
    d = assign_cells(load_crashes())
    counts = crash_counts(d)
    R = compute_ratios(counts, vkt)

    pd.set_option("display.float_format", "{:.3f}".format)
    print(f"Crashes used: {counts.values.sum():,}")
    print("\nVehicle-km used (x 1,000,000):\n", vkt)
    print("\n1. Day type alone (crash share / km share):\n", R["day_type"])
    print("\n2. Time block alone (all days):\n", R["time_block"])
    print("\n3. Joint day type x time block:\n", R["joint"].where(~R["low_support"]))
    print("\n4. Time block within day type (day type held fixed):\n",
          R["within_day"].where(~R["low_support"]))
    print("\nCrash counts:\n", counts)
    print("\nStatCan quality letters:\n", QUALITY)

    print("\nExample time factor, weekend 20:00:",
          round(time_factor(R, "weekend", 20), 3))
    print("Example time factor, weekday 08:00:",
          round(time_factor(R, "weekday", 8), 3))

    Path("outputs").mkdir(exist_ok=True)
    R["day_type"].to_csv("outputs/overrep_day_type.csv", header=["ratio"])
    R["time_block"].to_csv("outputs/overrep_time_block.csv", header=["ratio"])
    R["joint"].to_csv("outputs/overrep_joint.csv")
    R["within_day"].to_csv("outputs/overrep_within_day.csv")
    counts.to_csv("outputs/crash_counts.csv")
    print("\nTables written to outputs/")


if __name__ == "__main__":
    main()