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

sugery_list = [
    {'surgery_prefix': 'smw', 'n_app_files': 3, 'n_call_files': 1, 'list_size': 16500},
    {'surgery_prefix': 'ecs', 'n_app_files': 3, 'n_call_files': 2, 'list_size': 4200},
    ]


def load_all_call_data(surgery_list, raw_data_path):
    all_apps= pd.DataFrame()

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
        all_calls = pd.concat([all_apps, surgery_apps], axis=0, ignore_index=True)

    return all_calls