import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import warnings
import datetime
import os
from tqdm import tqdm
import jan883_eda as eda

from carecast.params import RAW_DATA, PROCESSED_DATA

warnings.filterwarnings("ignore")


def load_surgery_app_data(n_app_files, prefix, list_size):

    # Collect dataframes for this surgery
    dfs = []
    for i in range(1, n_app_files + 1):
        file_path = f"{RAW_DATA}/{prefix}_app_{i}.csv"
        df = pd.read_csv(file_path)
        df["surgery_prefix"] = prefix
        df['list_size'] = list_size
        dfs.append(df)

    # Concatenate all files for this surgery
    surgery_apppointments = pd.concat(dfs, axis=0, ignore_index=True)
    surgery_apppointments = eda.update_column_names(surgery_apppointments)

    return surgery_apppointments


def process_appointments(df, prefix, list_size):
    df['start_time'] = df['appointment_date'] + ' ' + df['appointment_time'].str.split(' - ').str[0]
    df['start_time'] = pd.to_datetime(df['start_time'], format='%d-%b-%y %H:%M')
    df['appointment_status'] = df['appointment_status'].replace('In Progress', 'Finished')

    hr = df.resample('D', on='start_time').agg(
        attended_count_hr = ('appointment_status', lambda x: (x == 'Finished').sum()),
        dna_count_hr = ('appointment_status', lambda x: (x == 'Did Not Attend').sum()),
    ).fillna(0).reset_index()

    hr.columns = ['start_time', 'used_appointments', 'dna_appointments']
    hr['used_appointments_1000pts'] = (hr['used_appointments'] / list_size) * 1000
    hr['dna_appointments_1000pts'] = (hr['dna_appointments'] / list_size) * 1000
    hr.drop(columns=['used_appointments', 'dna_appointments'], inplace=True)
    # Add Lag

    hr.dropna(inplace=True)
    return hr


def load_surgery_call_data(n_call_files, prefix, list_size):
    dfs = []
    for i in range(1, n_call_files + 1):
        file_path = f"{RAW_DATA}/{prefix}_call_{i}.csv"
        df = pd.read_csv(file_path)
        dfs.append(df)

    # Concatenate all files for this surgery
    surgery_calls = pd.concat(dfs, axis=0, ignore_index=True)
    surgery_calls = eda.update_column_names(surgery_calls)

    return surgery_calls

def process_calls(df, prefix, list_size):
        df['start_time'] = pd. to_datetime(df['start_time'], yearfirst=True)
        df['end_time'] = pd. to_datetime(df['end_time'], yearfirst=True)
        df['year'] = df['start_time'].dt.year
        df['day_of_year'] = df['start_time'].dt.dayofyear
        df['hour'] = df['start_time'].dt.hour
        df.sort_values(by='start_time', inplace=True, ascending=True)

        df = df[df['direction'] == 'INBOUND']
        df = df[df['queue_name'] != 'Emergency Bypass']
        df["start_hour"] = df["start_time"].dt.floor("H")
        df['outcome'] = df['outcome'].replace("Missed", "Abandoned")
        hr_df = df.set_index('start_time')
        # now resample hourly, aggregating metrics
        hourly = hr_df.resample('D').agg(
            total_no_calls_count = ('call_id', 'count'),
            call_length_mean   = ('total_duration', 'mean'),
            ivr_duration_mean  = ('ivr_duration', 'mean'),
            queue_duration_mean  = ('queue_duration', 'mean'),
            talk_duration_mean   = ('talk_duration', 'mean'),
            hold_duration_mean   = ('hold_duration', 'mean'),


            answered_count_hr = ('outcome', lambda x: (x == 'Answered').sum()),
            abandoned_count_hr = ('outcome', lambda x: (x == 'Abandoned').sum()),
        ).fillna(0)
        hourly = hourly.reset_index()
        hourly['surgery_prefix'] = prefix
        hourly['list_size'] = list_size
        hourly['total calls_1000pts'] = (hourly['total_no_calls_count'] / list_size) * 1000
        hourly['answered_1000pts'] = (hourly['answered_count_hr'] / list_size) * 1000
        hourly['abandoned_1000pts'] = (hourly['abandoned_count_hr'] / list_size) * 1000
        hourly.drop(columns=['total_no_calls_count', 'answered_count_hr', 'abandoned_count_hr'], inplace=True)

        hourly.dropna(inplace=True)
        return hourly

def process_daily_app(surgery_prefix, list_size):
    df = pd.read_csv(f'{RAW_DATA}/{surgery_prefix}_daily_apps.csv')
    df['Date'] = pd.to_datetime(df['Date'],format='%d-%b-%y')
    df = df.drop(columns=['Booked','Not Booked','Utilisation Rate', 'Dna Rate', 'Cancellation Rate'])
    df = df.rename(columns={'Date': 'start_time'})
    df = eda.update_column_names(df)
    for col in df.columns.tolist():
        if col != 'start_time':
            df[col] = df[col] / list_size * 1000
    df.dropna(inplace=True)
    return df

if __name__ == "__main__":
    surgery_list = [
            {'surgery_prefix': 'smw', 'n_app_files': 3, 'n_call_files': 1, 'tel_system': 'daisy', 'list_size': 16500},
            {'surgery_prefix': 'ecs', 'n_app_files': 3, 'n_call_files': 2, 'tel_system': 'x-on', 'list_size': 4200},
        ]

    for surgery in surgery_list:
        prefix = surgery['surgery_prefix']
        n_app_files = surgery['n_app_files']
        n_call_files = surgery['n_call_files']
        list_size = int(surgery['list_size'])
        print('-'*50)
        print(f'\n🔎 Processing Surgery: {prefix} - List Size: {list_size} - App Files: {n_app_files} - Call Files: {n_call_files}\n')
        print('-'*50)
        # Load CSV


        surgery_apps = process_daily_app(prefix, list_size)
        print(f'📅 {prefix} - Appointments Processed')
        surgery_apps.to_csv(f'{PROCESSED_DATA}/{prefix}_all_appointments.csv', index=False)
        print(f'💾 {prefix} - all_appointments saved to drive\n')

        # Load CSV
        surgery_calls = load_surgery_call_data(n_call_files, prefix, list_size)
        print(f'✅ {prefix} - {surgery_calls.shape} - Call Logs ')
        # print(f"{surgery_calls.head(2)}")
        surgery_calls = process_calls(surgery_calls, prefix, list_size)
        print(f'📞 {prefix} - Calls Processed')
        surgery_calls.to_csv(f'{PROCESSED_DATA}/{prefix}_all_calls.csv', index=False)
        print(f'💾 {prefix} - all_calls saved to drive\n')
        # Process Each Surgery Seprately


        # merge appointments and calls
        merged = pd.merge(surgery_apps, surgery_calls, on='start_time', how='outer')
        merged = merged.dropna()
        merged = merged.sort_values(by='start_time')
        merged = merged.rename(columns={'start_time': 'datetime_local'})

        merged.to_csv(f'{PROCESSED_DATA}/df_{prefix}.csv', index=False)
        print(f'💾 {prefix} - merged_appointments_calls saved to drive\n')

        print(f'🎉 Next Step - Cyclical Time, Lag, rolling avarages, normalize appointements to per 1000 pts')


# import pandas as pd

# # assume 'data' has a DateTime index
# window = 7

# # rolling mean for all numeric features
# data_rolling = data.rolling(window=window).mean().add_suffix(f'_mean{window}')

# # first difference (change from previous)
# data_diff = data.diff().add_suffix('_diff')

# # optionally smooth the diff
# data_diff_smooth = data_diff.rolling(window=window).mean().add_suffix(f'_diffmean{window}')

# # combine all
# data = pd.concat([data, data_rolling, data_diff, data_diff_smooth], axis=1)
