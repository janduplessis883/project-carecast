import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, Holiday, next_monday, weekend_to_monday

# ------------------------------------------------------------------
# 1.  hourly index for the whole of 2023
# ------------------------------------------------------------------
dr = pd.date_range('2023-01-01 00:00', '2025-12-31 23:00', freq='d')
spine = pd.DataFrame({'datetime': dr})

# ------------------------------------------------------------------
# 2.  meteorological seasons (northern hemisphere)
# ------------------------------------------------------------------
def met_season(m):
    if m in (12, 1, 2):
        return 'winter'
    if m in (3, 4, 5):
        return 'spring'
    if m in (6, 7, 8):
        return 'summer'
    return 'autumn'          # 9,10,11

spine['season'] = spine['datetime'].dt.month.map(met_season)

# ------------------------------------------------------------------
# 3.  England & Wales bank holidays 2023
# ------------------------------------------------------------------
cal_rules = [
    Holiday('New Year’s Day', month=1, day=1, observance=next_monday),
    Holiday('Good Friday', year=2023, month=4, day=7),          # 7-Apr-23
    Holiday('Easter Monday', year=2023, month=4, day=10),       # 10-Apr-23
    Holiday('Early-May BH', year=2023, month=5, day=1),         # 1-May-23 (Mon)
    Holiday('Spring BH', year=2023, month=5, day=29),           # 29-May-23 (last Mon)
    Holiday('Summer BH', year=2023, month=8, day=28),           # 28-Aug-23 (last Mon)
    Holiday('Christmas Day', month=12, day=25, observance=next_monday),
    Holiday('Boxing Day', month=12, day=26, observance=weekend_to_monday),
]

class EnglandWalesCalendar(AbstractHolidayCalendar):
    rules = cal_rules

holidays = EnglandWalesCalendar().holidays(start='2023-01-01', end='2025-12-31')

# ------------------------------------------------------------------
# 4.  work-day / weekend / holiday flags
# ------------------------------------------------------------------
spine['is_weekend']  = spine['datetime'].dt.weekday.isin([5, 6])
spine['is_holiday']  = spine['datetime'].dt.normalize().isin(holidays)
spine['is_workday']  = ((~spine['is_weekend']) & (~spine['is_holiday'])).astype(int)
spine['flu_season'] = spine['datetime'].dt.month.isin([10, 11, 12, 1, 2]).astype(int)
# ------------------------------------------------------------------
# 5.  keep only wanted columns & export
# ------------------------------------------------------------------
spine = spine[['datetime', 'is_workday', 'flu_season']]
spine.to_csv('uk_2023_daily_spine.csv', index=False)

print(spine.head(100))

print(f"✅ 2023 UK hourly spine created - shape: {spine.shape}")
