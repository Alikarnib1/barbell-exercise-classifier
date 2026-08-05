import pandas as pd
from glob import glob

# --------------------------------------------------------------
# Read single CSV file
# --------------------------------------------------------------

single_file_acc = pd.read_csv(
    "../../data/raw/MetaMotion/A-bench-heavy2-rpe8_MetaWear_2019-01-11T16.10.08.270_C42732BE255C_Accelerometer_12.500Hz_1.4.4.csv"
)
single_file_acc

single_file_gyr = pd.read_csv(
    "../../data/raw/MetaMotion/A-bench-heavy2-rpe8_MetaWear_2019-01-11T16.10.08.270_C42732BE255C_Gyroscope_25.000Hz_1.4.4.csv"
)
single_file_gyr

# --------------------------------------------------------------
# List all data in data/raw/MetaMotion
# --------------------------------------------------------------

files = glob("../../data/raw/MetaMotion/*.csv")  # *.csv only chooses the .csv files
len(files)
# --------------------------------------------------------------
# Extract features from filename
# --------------------------------------------------------------
data_path = "../../data/raw/MetaMotion\\"
f = files[0]

participant = f.split("-")[0].replace(data_path, "")
label = f.split("-")[1]
category = f.split("-")[2].rstrip("123").rstrip("_MetaWear_2019")

df = pd.read_csv(f)
df["participant"] = participant
df["label"] = label
df["category"] = category

# ---------------------- ----------------------------------------
# Read all files
# --------------------------------------------------------------

Acc_df = pd.DataFrame()
Gyr_df = pd.DataFrame()

Acc_set = 1
Gyr_set = 1


for f in files:
    participant = f.split("-")[0].replace(data_path, "")
    label = f.split("-")[1]
    category = f.split("-")[2].rstrip("123").rstrip("_MetaWear_2019")

    df = pd.read_csv(f)

    df["participant"] = participant
    df["label"] = label
    df["category"] = category

    if "Accelerometer" in f:
        df["set"] = Acc_set
        Acc_set += 1
        Acc_df = pd.concat([Acc_df, df])

    if "Gyroscope" in f:
        df["set"] = Gyr_set
        Gyr_set += 1
        Gyr_df = pd.concat([Gyr_df, df])


# --------------------------------------------------------------
# Working with datetimes
# --------------------------------------------------------------
Acc_df.info()
pd.to_datetime(df["epoch (ms)"], unit="ms")

Acc_df.index = pd.to_datetime(Acc_df["epoch (ms)"], unit="ms")
Gyr_df.index = pd.to_datetime(Gyr_df["epoch (ms)"], unit="ms")


del Acc_df["epoch (ms)"]
del Acc_df["time (01:00)"]
del Acc_df["elapsed (s)"]

del Gyr_df["epoch (ms)"]
del Gyr_df["time (01:00)"]
del Gyr_df["elapsed (s)"]

# --------------------------------------------------------------
# Turn into function
# --------------------------------------------------------------

files = glob("../../data/raw/MetaMotion/*.csv")


def read_data_from_files(files):
    Acc_df = pd.DataFrame()
    Gyr_df = pd.DataFrame()

    Acc_set = 1
    Gyr_set = 1

    for f in files:
        participant = f.split("-")[0].replace(data_path, "")
        label = f.split("-")[1]
        category = f.split("-")[2].rstrip("123").rstrip("_MetaWear_2019")

        df = pd.read_csv(f)

        df["participant"] = participant
        df["label"] = label
        df["category"] = category

        if "Accelerometer" in f:
            df["set"] = Acc_set
            Acc_set += 1
            Acc_df = pd.concat([Acc_df, df])

        if "Gyroscope" in f:
            df["set"] = Gyr_set
            Gyr_set += 1
            Gyr_df = pd.concat([Gyr_df, df])

    Acc_df.index = pd.to_datetime(Acc_df["epoch (ms)"], unit="ms")
    Gyr_df.index = pd.to_datetime(Gyr_df["epoch (ms)"], unit="ms")

    del Acc_df["epoch (ms)"]
    del Acc_df["time (01:00)"]
    del Acc_df["elapsed (s)"]

    del Gyr_df["epoch (ms)"]
    del Gyr_df["time (01:00)"]
    del Gyr_df["elapsed (s)"]

    return Acc_df, Gyr_df


acc_df, gyr_df = read_data_from_files(files)


# --------------------------------------------------------------
# Merging datasets
# --------------------------------------------------------------
data_merged = pd.concat([acc_df.iloc[:, :3], gyr_df], axis=1)

data_merged.columns = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyr_x",
    "gyr_y",
    "gyr_z",
    "participant",
    "label",
    "Category",
    "set",
]

# --------------------------------------------------------------
# Resample data (frequency conversion)
# --------------------------------------------------------------

data_merged.columns

sampling = {
    "acc_x": "mean",
    "acc_y": "mean",
    "acc_z": "mean",
    "gyr_x": "mean",
    "gyr_y": "mean",
    "gyr_z": "mean",
    "participant": "last",
    "label": "last",
    "Category": "last",
    "set": "last",
}

data_merged[:1000].resample(rule="200ms").apply(sampling)

days = [g for n, g in data_merged.groupby(pd.Grouper(freq="D"))] # split each day apart
data_resampled = pd.concat(
    [df.resample(rule="200ms").apply(sampling).dropna() for df in days]
)

data_resampled.info()
data_resampled["set"] = data_resampled["set"].astype("int")
# --------------------------------------------------------------
# Export dataset
# --------------------------------------------------------------

data_resampled.to_pickle("../../data/interim/01_data_processed.pkl")
