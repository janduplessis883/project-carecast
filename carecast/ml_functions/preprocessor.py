import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import warnings
import datetime
import os
from tqdm import tqdm
import jan883_eda as eda

from carecast.params import RAW_DATA, WEATHER_DATA

warnings.filterwarnings("ignore")



def load_surgery_app_data(n_app_files, prefix, list_size):
    # Collect dataframes for this surgery
    dfs = []
    for i in range(1, n_app_files + 1):
        file_path = f"{RAW_DATA}/{prefix}_app_{i}.csv"
        df = pd.read_csv(file_path)
        dfs.append(df)

    # Concatenate all files for this surgery
    surgery_apppointments = pd.concat(dfs, axis=0, ignore_index=True)

    return surgery_apppointments


def load_all_call_data(n_app_files, prefix):
    all_calls= pd.DataFrame()

    for surgery in surgery_list:
        prefix = surgery['surgery_prefix']
        n_app_files = surgery['n_app_files']
        n_call_files = surgery['n_call_files']
        list_size = surgery['list_size']


        # Collect dataframes for this surgery
        dfs = []
        for i in range(1, n_call_files + 1):
            file_path = f"{raw_data_path}/{prefix}_call_{i}.csv"
            df = pd.read_csv(file_path)
            df["surgery_prefix"] = prefix   # optional: tag source

            dfs.append(df)

        # Concatenate all files for this surgery
        surgery_apps = pd.concat(dfs, axis=0, ignore_index=True)

        # Add to global dataframe
        all_calls = pd.concat([all_calls, surgery_apps], axis=0, ignore_index=True)

    return all_calls


def make_app_hrs_df(df):
    app = eda.update_column_names(df)
    app['app_datetime'] = app['appointment_date'] + ' ' + app['appointment_time'].str.split(' - ').str[0]
    app['app_datetime'] = pd.to_datetime(app['app_datetime'], format='%d-%b-%y %H:%M')
    app['appointment_status'] = app['appointment_status'].replace('In Progress', 'Finished')
   # hr = app.resample("H", on='app_datetime')['patient_count'].size()

    hr = app.resample('H', on='app_datetime').agg(

        attended_count_hr = ('appointment_status', lambda x: (x == 'Finished').sum()),
        dna_count_hr = ('appointment_status', lambda x: (x == 'Did Not Attend').sum()),
    ).fillna(0).reset_index()
    hr.columns = ['app_datetime', 'used_appointments', 'dna_appointments']


    return hr


def process_surgery_calls(df):
        df['start_time'] = pd. to_datetime(df['start_time'], yearfirst=True)
        df['end_time'] = pd. to_datetime(df['end_time'], yearfirst=True)
        df['year'] = df['start_time'].dt.year
        df['day_of_year'] = df['start_time'].dt.dayofyear
        df['hour'] = df['start_time'].dt.hour
        df.sort_values(by='start_time', inplace=True, ascending=True)

        df = df[df['direction'] == 'INBOUND']
        df = df[df['queue_name'] != 'Emergency Bypass']
        df["call_start_hour"] = df["start_time"].dt.floor("H")
        df['outcome'] = df['outcome'].replace("Missed", "Abandoned")
        hr_df = df.set_index('call_start_hour')
        # now resample hourly, aggregating metrics
        hourly = hr_df.resample('H').agg(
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
        return hourly


def normalize_for_list_size(df,):
    pass

def cyclical_time(df):
    df['app_datetime'] = pd.to_datetime(df['app_datetime'])
    df['hour'] = df['app_datetime'].dt.hour
    df['day_of_week'] = df['app_datetime'].dt.dayofweek

    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df = df.drop(columns=['hour', 'day_of_week'])
    return df

def merge_app_and_call_data(app_df, call_df):
    df = app_df.merge(right=call_df, how='outer', left_on='app_datetime', right_on='call_start_hour').dropna().drop(columns=['call_start_hour'])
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
        list_size = surgery['list_size']

        surgery_apps = load_surgery_app_data(n_app_files, prefix. list_size)
