#####################################################
# Load data
#
#####################################################

import pandas as pd
from parameters import ExperimentConfig


def load_ms_data(cfg: ExperimentConfig):
    # read in main MS dataset
    data_file_path = cfg.data_dir + cfg.data_file
    all_data = pd.read_csv(data_file_path)
    all_data['visit.number'] = all_data['visit.number'].str.upper()  # for consistency with filenames
    # convert all column names to lower case for consistency between versions
    all_data.columns = all_data.columns.str.lower()

    # after getting table values, just crop to the necessary columns
    cols_from_dataset = [cfg.participant_id_var, 'edfscr1l', 'visit.number',
                         'age', 'gender', 'mstypeonset', 'mstypediag', 'visit.date']
    data = all_data[cols_from_dataset].copy()

    # forward fill within groups to ensure no leakage of demographics between participants
    ffill_cols = [col for col in cols_from_dataset if col in ['age', 'gender', 'mstypeonset', 'mstypediag']]
    for col in ffill_cols:
        data[col] = data.groupby(cfg.participant_id_var)[col].ffill()

    # get the time difference and convert from timedelta to seconds for ML models
    data['time_since_diag'] = (pd.to_datetime(data['visit.date']) - pd.to_datetime(data['mstypediag'])).dt.total_seconds()
    data['time_since_onset'] = (pd.to_datetime(data['visit.date']) - pd.to_datetime(data['mstypeonset'])).dt.total_seconds()

    # drop cols used for calculation
    data = data.drop(['mstypeonset', 'mstypediag', 'visit.date'], axis=1)

    # convert gender to 0 and 1
    data['gender'] = data['gender'].map({'Male': 0, 'Female': 1})

    print('Nan counts at each timepoint')
    g = data.groupby('visit.number')
    print(g.count().rsub(g.size(), axis=0))

    # drop rows with no EDSS score
    count_before = data[cfg.participant_id_var].nunique()
    print(f"Dropping {sum(data['edfscr1l'].isna())} rows with no EDSS score...")
    data = data.dropna(subset=['edfscr1l'])
    print(
        f'Dropping rows results in {count_before - data[cfg.participant_id_var].nunique()} participants excluded with no EDSS scores...')

    print('Nan counts at each timepoint')
    g = data.groupby('visit.number')
    print(g.count().rsub(g.size(), axis=0))

    # Crop down to just the necessary columns
    data = data.sort_values(by=[cfg.participant_id_var, 'visit.number'])

    return data, all_data