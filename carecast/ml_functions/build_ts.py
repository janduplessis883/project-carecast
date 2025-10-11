# pip install pandas pytz
import pandas as pd
import numpy as np
from pathlib import Path

from carecast.params import RAW_DATA, WEATHER_DATA, PROCESSED_DATA

# ------------------------------------------------------------------
# 1.  PARAMETERS YOU MIGHT WANT TO CHANGE
# ------------------------------------------------------------------
START = "2022-01-01 00:00"
END   = "2025-12-31 23:00"
MASTER_COLS = ["surgery_id", "datetime_local"]   # join keys
CALL_COLS   = ["calls_offered", "calls_answered"]   # call-centre metrics
APPT_COLS   = ["slots_offered", "appointments_booked"]  # appointment metrics

# ------------------------------------------------------------------
# 2.  BUILD MASTER HOURLY CALENDAR
# ------------------------------------------------------------------
utc_range = pd.date_range(
    start=START, end=END, freq="h"
)

master = (
    pd.DataFrame({"datetime_local": utc_range})
    .assign(
        date_local=lambda d: d["datetime_local"].dt.date,
        hour_local=lambda d: d["datetime_local"].dt.hour,
        day_of_week=lambda d: d["datetime_local"].dt.dayofweek,  # Monday=0, Sunday=6
        day_of_year=lambda d: d["datetime_local"].dt.dayofyear,
        week_of_year=lambda d: d["datetime_local"].dt.isocalendar().week,
        month=lambda d: d["datetime_local"].dt.month,
        year=lambda d: d["datetime_local"].dt.year,
    )
)

# ------------------------------------------------------------------
# 3.  ADD CYCLICAL FEATURES
# ------------------------------------------------------------------
# Hour of day cyclical features (24-hour cycle)
master['hour_sin'] = np.sin(2 * np.pi * master['hour_local'] / 24)
master['hour_cos'] = np.cos(2 * np.pi * master['hour_local'] / 24)

# Day of week cyclical features (7-day cycle)
master['day_of_week_sin'] = np.sin(2 * np.pi * master['day_of_week'] / 7)
master['day_of_week_cos'] = np.cos(2 * np.pi * master['day_of_week'] / 7)

# Month cyclical features (12-month cycle)
master['month_sin'] = np.sin(2 * np.pi * master['month'] / 12)
master['month_cos'] = np.cos(2 * np.pi * master['month'] / 12)

# Day of year cyclical features (365.25-day cycle accounting for leap years)
master['day_of_year_sin'] = np.sin(2 * np.pi * master['day_of_year'] / 365.25)
master['day_of_year_cos'] = np.cos(2 * np.pi * master['day_of_year'] / 365.25)

# Week of year cyclical features (52-week cycle)
master['week_of_year_sin'] = np.sin(2 * np.pi * master['week_of_year'] / 52)
master['week_of_year_cos'] = np.cos(2 * np.pi * master['week_of_year'] / 52)

# ------------------------------------------------------------------
# 4.  ADD BUSINESS LOGIC FEATURES
# ------------------------------------------------------------------
master['is_weekend'] = master['day_of_week'].isin([5, 6]).astype(int)

# Time of day categories
def get_part_of_day(hour):
    if 5 <= hour < 12:
        return 'morning'
    elif 12 <= hour < 17:
        return 'afternoon'
    elif 17 <= hour < 22:
        return 'evening'
    else:
        return 'night'

master['part_of_day'] = master['hour_local'].apply(get_part_of_day)

# Business hours flag (9am-5pm, weekdays)
master['is_business_hours'] = (
    (master['hour_local'] >= 9) &
    (master['hour_local'] <= 19) &
    (master['day_of_week'] <= 4)
).astype(int)

# ------------------------------------------------------------------
# 5.  OPTIONAL: DROP ORIGINAL INTEGER COLUMNS (your choice)
# ------------------------------------------------------------------
# Uncomment the line below if you want to drop original integer time columns
master = master.drop(['hour_local', 'day_of_week', 'month', 'day_of_year', 'week_of_year'], axis=1)

# ------------------------------------------------------------------
# 6.  DISPLAY SAMPLE OF THE FINAL TIME SPINE
# ------------------------------------------------------------------
print("✅ Time spine with cyclical features:")
print(f"Shape: {master.shape}")
print("\nFirst few rows:")
print(master.head(10))
print("\n🅾️ Columns:", master.columns.tolist())
print("\n❌ Dropped original integer time columns, keeping only cyclical features:")
print("💾 Saved 'TS Spine' as ts_spine.csv")
master.to_csv(Path(PROCESSED_DATA, "ts_spine.csv"), index=False)
# This master DataFrame is now ready to merge with your other datasets
# You can left-join your call data, appointment data, weather data, etc. on datetime_local
