import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from DataTransformation import LowPassFilter, PrincipalComponentAnalysis
from TemporalAbstraction import NumericalAbstraction
from FrequencyAbstraction import FourierTransformation 
from sklearn.cluster import KMeans
# --------------------------------------------------------------
# Load data
# --------------------------------------------------------------
df = pd.read_pickle("../../data/interim/02_outliers_removed_chauvenets.pkl")
predictor_columns = df.columns[:6]

plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20,5) 
plt.rcParams["figure.dpi"] = 100
plt.rcParams["lines.linewidth"] = 2


# --------------------------------------------------------------
# Dealing with missing values (imputation)
# --------------------------------------------------------------
df.info()
for col in predictor_columns:
    df[col] = df[col].interpolate()




# --------------------------------------------------------------
# Calculating set duration
# --------------------------------------------------------------

duration = df[df["set"] == 1].index[-1]-df[df["set"] == 1].index[0]
duration.seconds

for s in df["set"].unique():
    duration = df[df["set"] == s].index[-1]-df[df["set"] == s].index[0]
    
    df.loc[df["set"] == s , "duration"] = duration.seconds

duration_df = df.groupby(["Category"])["duration"].mean()

duration_df[0] / 5
duration_df[1] / 10
# --------------------------------------------------------------
# Butterworth lowpass filter
# --------------------------------------------------------------
df_lowpass = df.copy()
LowPass = LowPassFilter()

fs = 1000 / 200 # 200 ms is the difference between these records variables
cutoff = 1.3

df_lowpass = LowPass.low_pass_filter(df_lowpass , "acc_y", fs , cutoff, order = 5 )

subset = df_lowpass[df_lowpass["set"] == 7]
print(subset["label"][0])

# Plot the raw `acc_y` signal and the Butterworth lowpass filtered signal
# to compare the original accelerometer measurements with the filtered output.
fig, ax = plt.subplots(nrows=2, sharex=True, figsize=(20, 10))
ax[0].plot(subset["acc_y"].reset_index(drop=True), label="raw data")
ax[0].set_title("Raw acc_y signal")
ax[0].legend()

ax[1].plot(subset["acc_y_lowpass"].reset_index(drop=True), label="butterworth filter")
ax[1].set_title("Lowpass filtered acc_y signal")
ax[1].legend()

plt.tight_layout()
plt.show()

for col in predictor_columns:
    df_lowpass = LowPass.low_pass_filter(df_lowpass , col, fs , cutoff, order = 5 )
    df_lowpass[col] = df_lowpass[col + "_lowpass"]
    del df_lowpass[col + "_lowpass"]
 
# --------------------------------------------------------------
# Principal component analysis PCA
# --------------------------------------------------
df_pca = df_lowpass.copy()
PCA = PrincipalComponentAnalysis()

pc_values =PCA.determine_pc_explained_variance(df_pca, predictor_columns)

plt.figure(figsize = (10 , 10))
plt.plot(range(1,len(predictor_columns)+1), pc_values)
plt.xlabel("Number of Principal Components")
plt.ylabel("Explained Variance Ratio")
plt.show()

df_pca = PCA.apply_pca(df_pca, predictor_columns,  3)

subset = df_pca[df_pca["set"] == 7]
subset[["pca_1", "pca_2", "pca_3"]].plot()



# --------------------------------------------------------------
# Sum of squares attributes
# --------------------------------------------------------------
df_squared = df_pca.copy()

acc_r = df_squared["acc_x"]**2 + df_squared["acc_y"]**2 + df_squared["acc_z"]**2
gyr_r = df_squared["gyr_x"]**2 + df_squared["gyr_y"]**2 + df_squared["gyr_z"]**2

df_squared["acc_r"] = np.sqrt(acc_r)
df_squared["gyr_r"] = np.sqrt(gyr_r)

subset = df_squared[df_squared["set"] == 7]
subset[["acc_r", "gyr_r"]].plot(subplots=True, figsize=(20, 10), title="Sum of squares attributes")

# --------------------------------------------------------------
# Temporal abstraction
# --------------------------------------------------------------
df_temporal = df_squared.copy()
NumAbs = NumericalAbstraction()

predictor_columns = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z", "acc_r", "gyr_r"]


ws = 5

for col in predictor_columns:
    df_temporal = NumAbs.abstract_numerical(df_temporal, [col], ws, "mean")
    df_temporal = NumAbs.abstract_numerical(df_temporal, [col], ws, "std")

df_temporal_list =[]
for s in df_temporal["set"].unique():
    subset = df_temporal[df_temporal["set"] == s].copy()
    for col in predictor_columns:
        subset = NumAbs.abstract_numerical(subset, [col], ws, "mean")
        subset = NumAbs.abstract_numerical(subset, [col], ws, "std")
    df_temporal_list.append(subset)

df_temporal = pd.concat(df_temporal_list)
df_temporal.info()

subset[[ "acc_y" , "acc_y_temp_mean_ws_5" , "acc_y_temp_std_ws_5"]].plot()

# --------------------------------------------------------------
# Frequency features
# --------------------------------------------------------------

df_freq = df_temporal.copy().reset_index() 
freqAbs = FourierTransformation()

fs =int(1000 / 200) # 200 ms is the difference between these records variables
ws = int(2800 / 200) #2800 the duration of a repetition of the exercise in ms

df_freq = freqAbs.abstract_frequency(df_freq , ["acc_y"] , ws, fs )
df_freq.columns

df_freq_list =[]
for s in df_freq["set"].unique():
    print(f"Applying Fourier transformation to set {s}")
    subset = df_freq[df_freq["set"] == s].reset_index(drop=True).copy()
    subset = freqAbs.abstract_frequency(subset , predictor_columns , ws, fs )
    df_freq_list.append(subset)
    
df_freq = pd.concat(df_freq_list).set_index("epoch (ms)", drop=True)

# --------------------------------------------------------------
# Dealing with overlapping windows
# --------------------------------------------------------------
df_freq = df_freq.dropna()

df_freq =df_freq.iloc[::2]

# --------------------------------------------------------------
# Clustering
# --------------------------------------------------------------

df_cluster = df_freq.copy()
# test wich k is the best , elbow method
cluster_columns = ["acc_x" , "acc_y" , "acc_z"]
k_values = range(2 , 10)
inertias=[]
for k in k_values :
    subset = df_cluster[cluster_columns]
    kmeans = KMeans(n_clusters=k, n_init=20 , random_state=0)
    cluster_labels = kmeans.fit_predict(subset)
    inertias.append(kmeans.inertia_)
plt.figure(figsize=(10, 10))
plt.plot(k_values, inertias)
plt.xlabel("Number of clusters (k)")
plt.ylabel("Sum of squared distances (Inertia)")
plt.title("Elbow Method for Optimal k")
plt.show()

kmeans = KMeans(n_clusters=5, n_init=20 , random_state=0)
subset = df_cluster[cluster_columns]
df_cluster["cluster"] = kmeans.fit_predict(subset)

fig = plt.figure(figsize=(15, 15))
ax = fig.add_subplot(111, projection='3d')
for c in df_cluster["cluster"].unique():
    cluster_data = df_cluster[df_cluster["cluster"] == c]
    ax.scatter(cluster_data["acc_x"], cluster_data["acc_y"], cluster_data["acc_z"], label=f"Cluster {c}")
ax.set_xlabel("acc_x")
ax.set_ylabel("acc_y")
ax.set_zlabel("acc_z")
ax.set_title("3D Scatter Plot of Clusters")
plt.legend()    
plt.show()

fig = plt.figure(figsize=(15, 15))
ax = fig.add_subplot(111, projection='3d')
for l in df_cluster["label"].unique():
    cluster_data = df_cluster[df_cluster["label"] == l]
    ax.scatter(cluster_data["acc_x"], cluster_data["acc_y"], cluster_data["acc_z"], label=f"Label {l}")
ax.set_xlabel("acc_x")
ax.set_ylabel("acc_y")
ax.set_zlabel("acc_z")
ax.set_title("3D Scatter Plot of Clusters")
plt.legend()    
plt.show()

# --------------------------------------------------------------
# Export dataset
# --------------------------------------------------------------
df_cluster.to_pickle("../../data/interim/03_features_extracted.pkl")