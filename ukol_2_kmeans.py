# Autoři: Denis Bastián, Natalie Sokalská

"""
Prohlášení:
Návrh skriptu a algoritmu byl vytvořen autory.
AI (ChatGPT - 6) byla použita jako pomocný nástroj ke konzultaci,
hledání chyb a pomoci při vizualizaci.
"""

# KMEANS CLUSTERING

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


# Settings

# Path to the input file
SCRIPT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(SCRIPT_DIRECTORY, "vsechny_tridy_spojene.csv")

# Output directory
OUTPUT_DIRECTORY = os.path.join(SCRIPT_DIRECTORY, "vysledky_kmeans")

os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)


"""K-means clustering parameters"""

# Number of final clusters
N_CLUSTERS = 5

# Number of independent initializations
N_INIT = 20

# Maximum number of iterations for each initialization
MAX_ITER = 300

# Convergence tolerance
TOL = 0.0001

# Reproducibility of results
RANDOM_STATE = 42

# Centroid initialization method
INITIALIZATION = "random"

# Spectral bands used as input for K-means
INPUT_BANDS = [
    "Red",
    "Green",
    "Blue",
    "NIR"
]


data = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

# Are all required columns present in the input file?
required_columns = INPUT_BANDS + ["Trida"]

missing_columns = [
    column for column in required_columns
    if column not in data.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Convert spectral values to numeric format
for band in INPUT_BANDS:
    data[band] = pd.to_numeric(data[band], errors="coerce")

# Remove records with missing values
data = data.dropna(subset=required_columns).copy()


# Each pixel represents one point in a four-dimensional space

X = data[INPUT_BANDS].values.astype(float)


# Main K-means clustering
print("\nRunning K-means...")

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    init=INITIALIZATION,
    n_init=N_INIT,
    max_iter=MAX_ITER,
    tol=TOL,
    random_state=RANDOM_STATE
)

# Assign each pixel to the nearest centroid
data["Shluk"] = kmeans.fit_predict(X)


# Centroids creation

centroids = pd.DataFrame(
    kmeans.cluster_centers_,
    columns=INPUT_BANDS
)


# Results

# Save the reference class and assigned cluster for each point
result_columns = []

# Add coordinates if available
for column in ["X", "Y"]:
    if column in data.columns:
        result_columns.append(column)

result_columns += ["Trida", "Shluk"]

summary = data[result_columns].copy()

# Use cluster numbering starting from zero
summary["Shluk"] = summary["Shluk"].apply(
    lambda cluster: f"Cluster {cluster}"
)

summary.to_csv(
    os.path.join(
        OUTPUT_DIRECTORY,
        "souhrn_vysledku.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)


# Confusion matrix

# Compare reference classes with K-means clusters.
# Cluster numbers are not matched to reference class labels.
reference_classes = sorted(data["Trida"].unique())

cluster_labels = [
    f"Cluster {i}"
    for i in range(N_CLUSTERS)
]

confusion_table = pd.crosstab(
    data["Trida"],
    data["Shluk"]
).reindex(
    index=reference_classes,
    columns=range(N_CLUSTERS),
    fill_value=0
)

# Wider figure so that 10 cluster labels fit
fig, ax = plt.subplots(figsize=(13, 6))

image = ax.imshow(
    confusion_table.values,
    cmap="Blues"
)

ax.set_xticks(range(N_CLUSTERS))
ax.set_yticks(range(len(reference_classes)))

ax.set_xticklabels(cluster_labels, rotation=45, ha="right")
ax.set_yticklabels(reference_classes)

ax.set_xlabel("K-means clusters")
ax.set_ylabel("Reference classes")
ax.set_title("Confusion matrix – K-means")

for i in range(len(reference_classes)):
    for j in range(N_CLUSTERS):
        ax.text(
            j,
            i,
            confusion_table.values[i, j],
            ha="center",
            va="center",
            color="black"
        )

fig.colorbar(
    image,
    ax=ax,
    label="Number of points"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIRECTORY,
        "confusion_matrix.png"
    ),
    dpi=200
)

plt.close()


# Scatterplots
fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(14, 6)
)


# Left chart of reference classes
for reference_class in reference_classes:
    selected_data = data[data["Trida"] == reference_class]

    ax1.scatter(
        selected_data["Red"],
        selected_data["NIR"],
        s=5,
        label=str(reference_class),
        alpha=0.65
    )

ax1.set_title("Reference classes")
ax1.set_xlabel("Red")
ax1.set_ylabel("NIR")
ax1.legend()


# Right chart of K-means clusters

# Colors generated from a colormap, works for any number of clusters
# (tab10 has exactly 10 colors; for more clusters the colors repeat,
# in that case use plt.cm.tab20)
cmap = plt.cm.tab10
cluster_colors = [cmap(i % cmap.N) for i in range(N_CLUSTERS)]

for cluster in range(N_CLUSTERS):
    selected_data = data[data["Shluk"] == cluster]

    ax2.scatter(
        selected_data["Red"],
        selected_data["NIR"],
        s=5,
        label=f"Cluster {cluster}",
        color=cluster_colors[cluster],
        alpha=0.65
    )

# Centroids
ax2.scatter(
    centroids["Red"],
    centroids["NIR"],
    color="black",
    marker="X",
    s=120,
    label="Centroids",
    edgecolors="white",
    linewidths=1
)

ax2.set_title("Clusters – K-means")
ax2.set_xlabel("Red")
ax2.set_ylabel("NIR")
ax2.legend(fontsize=8, markerscale=2)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIRECTORY,
        "scatter_kmeans.png"
    ),
    dpi=200
)

plt.close()


# Ending
print("K-MEANS COMPLETED SUCCESSFULLY")
print("\nResults are saved in:")
print(OUTPUT_DIRECTORY)
print("\nDone.")