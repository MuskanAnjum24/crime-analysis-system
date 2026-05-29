import numpy as np
import timeit
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_samples, silhouette_score,
                             confusion_matrix, classification_report,
                             accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn import metrics

df = pd.read_csv("MCI_2014_to_2019.csv")
df['Total'] = 1

df = df.dropna()

print('Original Data Size after dropping Duplicates')
df = df.drop_duplicates(subset='event_unique_id', keep='first')
print(df.shape)

drop_colmns = ['X', 'Y', 'Index_', 'reporteddate', 'reportedyear',
               'reportedmonth', 'reportedday', 'reporteddayofyear',
               'reporteddayofweek', 'reportedhour', 'Hood_ID',
               'ucr_code', 'ucr_ext', 'Division', 'occurrencedayofyear']
df_dropped = df.drop(columns=drop_colmns)
print(df_dropped.dtypes)

assault = df[df['MCI'] == 'Assault']
assault_types = assault.groupby('offence', as_index=False).size()
print(assault_types)

ct = assault_types.sort_values(by='size', ascending=False)
ax = ct.plot.bar(x='offence', y='size')
ax.set_xlabel('Types of Assault')
ax.set_ylabel('Number of occurrences')
ax.set_title('Assault crimes in Toronto', color='green', fontsize=20)
plt.tight_layout()
plt.show()

df_grouped = df_dropped.groupby(df_dropped['occurrenceyear'])
df_2015 = df_grouped.get_group(2015)
df_2016 = df_grouped.get_group(2016)
df_2017 = df_grouped.get_group(2017)

df_2015_grouped = df_2015.groupby(df_2015['MCI']).count()
df_2016_grouped = df_2016.groupby(df_2016['MCI']).count()
df_2017_grouped = df_2017.groupby(df_2017['MCI']).count()

plot = df_2015_grouped.iloc[:, 0]
plot = pd.DataFrame(plot)
plot.columns = ['Number of Cases']
ax = plot.plot(kind='barh', figsize=(15, 5),
               title='Number of Major Crimes Reported in Toronto in 2015')
plt.tight_layout()
plt.show()

mci_monthwise = df.groupby(['occurrencemonth', 'MCI'],
                           as_index=False).agg({'Total': 'sum'})
plt.figure(figsize=(15, 7))

crime_count = mci_monthwise.pivot(index="MCI",
                                  columns="occurrencemonth",
                                  values="Total")
plt.yticks(rotation=1)
ax = sns.heatmap(crime_count, cmap="YlGnBu", linewidths=.5)
plt.title("Major Crime Indicators by Month", color='red', fontsize=14)
plt.tight_layout()
plt.show()

major_crime_indicator = df.groupby('MCI', as_index=False).size()
plt.subplots(figsize=(15, 6))
ct = major_crime_indicator.sort_values(by='size', ascending=False)
ax = ct.plot.bar(x='MCI', y='size')
ax.set_xlabel('Offence')
ax.set_ylabel('Total Number of Criminal Cases from 2014 to 2019')
ax.set_title('Crime Indicator', color='red', fontsize=25)
plt.tight_layout()
plt.show()


hour_crime_group = df.groupby(['occurrencehour', 'MCI'],
                               as_index=False).agg({'Total': 'sum'})
fig, ax = plt.subplots(figsize=(15, 10))
hour_crime_group.groupby('MCI').plot(x="occurrencehour", y="Total",
                                     ax=ax, linewidth=5)
ax.set_xlabel('Hour')
ax.set_ylabel('Number of occurrences')
ax.set_title('Crime Types by Hour of Day in Toronto', color='red', fontsize=25)
plt.tight_layout()
plt.show()

col_list = ['occurrenceyear', 'occurrencemonth', 'occurrenceday',
            'occurrencedayofyear', 'occurrencedayofweek', 'occurrencehour',
            'MCI', 'Division', 'Hood_ID', 'premisetype']
df2 = df[col_list].copy()
df2 = df2[df2['occurrenceyear'] > 2013]

crime_var = pd.factorize(df2['MCI'])
df2['MCI'] = crime_var[0]
definition_list_MCI = crime_var[1]

for col, new_col in [
    ('premisetype',        'premisetype'),
    ('occurrenceyear',     'occurrenceyear'),
    ('occurrencemonth',    'occurrencemonth'),
    ('occurrenceday',      'occurrenceday'),      # FIX: was 'occurenceday' (typo)
    ('occurrencedayofweek','occurrencedayofweek'),
    ('Division',           'Division'),
    ('Hood_ID',            'Hood_ID'),
    ('occurrencehour',     'occurrencehour'),
    ('occurrencedayofyear','occurrencedayofyear'),
]:
    var = pd.factorize(df2[col])
    df2[new_col] = var[0]

print(df2.head())

x = df2.drop(['MCI'], axis=1).values
y = df2['MCI'].values

X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, random_state=21)

binary_encoder = OneHotEncoder(sparse_output=False)
encoded_X = binary_encoder.fit_transform(x)
X_train_OH, X_test_OH, y_train_OH, y_test_OH = train_test_split(
    encoded_X, y, test_size=0.25, random_state=21)

classifier = RandomForestClassifier(n_estimators=100, criterion='entropy',
                                    random_state=42)
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)
print("Accuracy of Random Forest:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred,
                             target_names=definition_list_MCI))

classifier.fit(X_train_OH, y_train_OH)
y_pred_OH = classifier.predict(X_test_OH)
print("Accuracy of Random Forest with OneHotEncoder:",
      accuracy_score(y_test_OH, y_pred_OH))
print("Confusion Matrix:")
print(confusion_matrix(y_test_OH, y_pred_OH))
print("Classification Report:")
print(classification_report(y_test_OH, y_pred_OH,
                             target_names=definition_list_MCI))

# ── 10. NEIGHBOURHOOD GROUPING & SCALING ──────────────────────────────
df_g0 = df_2015.groupby(['Neighbourhood', 'MCI']).size().to_frame('count').reset_index()
df_g0 = df_g0.pivot(index='Neighbourhood', columns='MCI', values='count').dropna()

df_g = df_2016.groupby(['Neighbourhood', 'MCI']).size().to_frame('count').reset_index()
df_g = df_g.pivot(index='Neighbourhood', columns='MCI', values='count').dropna()

df_g2 = df_2017.groupby(['Neighbourhood', 'MCI']).size().to_frame('count').reset_index()
df_g2 = df_g2.pivot(index='Neighbourhood', columns='MCI', values='count').dropna()

scaler = StandardScaler()

std_scale = scaler.fit(df_g0)
df_transformed0 = std_scale.transform(df_g0)
pca = PCA(n_components=3).fit(df_transformed0)
X0 = pca.transform(df_transformed0)

std_scale = scaler.fit(df_g)
df_transformed = std_scale.transform(df_g)
pca = PCA(n_components=3).fit(df_transformed)
X = pca.transform(df_transformed)

std_scale = scaler.fit(df_g2)
df_transformed2 = std_scale.transform(df_g2)
pca = PCA(n_components=3).fit(df_transformed2)
X1 = pca.transform(df_transformed2)

# ── 11. ELBOW METHOD ──────────────────────────────────────────────────
K = range(1, 15)
for dataset, title in [(df_transformed0, '2015'),
                        (df_transformed,  '2016'),
                        (df_transformed2, '2017')]:
    ssd = []
    for k in K:
        km = KMeans(n_clusters=k, n_init='auto')
        km.fit(dataset)
        ssd.append(km.inertia_)
    plt.plot(K, ssd, 'bx-')
    plt.xlabel('k')
    plt.ylabel('Sum of squared distances')
    plt.title(f'Elbow Method For Optimal k ({title})')
    plt.show()

# ── 12. SILHOUETTE ANALYSIS ───────────────────────────────────────────
for n_clusters in range(2, 6):
    kmeans = KMeans(n_clusters=n_clusters, random_state=3425, n_init='auto')
    cluster_labels = kmeans.fit_predict(X0)
    silhouette_avg = silhouette_score(X0, cluster_labels)
    print(f"n_clusters={n_clusters}  avg silhouette={silhouette_avg:.4f}")

    sample_silhouette_values = silhouette_samples(X0, cluster_labels)
    fig, (ax1, ax2) = plt.subplots(1, 2)
    fig.set_size_inches(10, 5)

    ax1.set_xlim([-0.1, 1])
    ax1.set_ylim([0, len(X0) + (n_clusters + 1) * 10])

    y_lower = 10
    for i in range(n_clusters):
        ith_vals = sample_silhouette_values[cluster_labels == i]
        ith_vals.sort()
        size_i = ith_vals.shape[0]
        y_upper = y_lower + size_i
        color = cm.nipy_spectral(float(i) / n_clusters)
        ax1.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_vals,
                          facecolor=color, edgecolor=color, alpha=0.7)
        ax1.text(-0.05, y_lower + 0.5 * size_i, str(i))
        y_lower = y_upper + 10

    ax1.set_title("Silhouette plot for clusters")
    ax1.set_xlabel("Silhouette coefficient")
    ax1.set_ylabel("Cluster label")
    ax1.axvline(x=silhouette_avg, color="red", linestyle="--")
    ax1.set_yticks([])
    ax1.set_xticks([-0.2, -0.1, 0, 0.2, 0.4, 0.6, 0.8, 1])

    colors = cm.nipy_spectral(cluster_labels.astype(float) / n_clusters)
    ax2.scatter(X0[:, 0], X0[:, 1], marker='.', s=300, lw=0,
                alpha=0.7, c=colors, edgecolor='k')
    centers = kmeans.cluster_centers_
    ax2.scatter(centers[:, 0], centers[:, 1], marker='o',
                c="white", alpha=1, s=200, edgecolor='k')
    for i, c in enumerate(centers):
        ax2.scatter(c[0], c[1], marker=f'${i}$', alpha=1, s=50, edgecolor='k')

    ax2.set_title("Clustered data visualisation")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    plt.suptitle(f"Silhouette analysis — KMeans n_clusters={n_clusters}",
                 fontsize=14, fontweight='bold')

    ax2.legend([], [], frameon=False)
    plt.show()

# ── 13. K-MEANS CLUSTERING PLOTS ──────────────────────────────────────
colors = ['green', 'blue']

def plot_kmeans_pair(df_raw, X_pca, klabel_df, year):
    plt.figure(figsize=(15, 5))

    ax = plt.subplot(121)
    kmeans_raw = KMeans(n_clusters=2, random_state=3425, n_init='auto').fit(df_raw)
    label = pd.DataFrame(kmeans_raw.labels_)
    res = pd.DataFrame(df_raw)
    res['label'] = label
    scatter = plt.scatter(res[0], res[2],
                          c=list(label.iloc[:, 0]),
                          cmap=matplotlib.colors.ListedColormap(colors), s=50)
    plt.title(f'K-Means Without PCA ({year})')
    plt.xlabel('Assault')
    plt.ylabel('Auto-Theft')
    plt.colorbar(scatter)

    ax = plt.subplot(122)
    start = timeit.default_timer()
    kmeans_pca = KMeans(n_clusters=2, random_state=3425, n_init='auto').fit(X_pca)
    stop = timeit.default_timer()
    klabel = pd.DataFrame(kmeans_pca.labels_)
    res2 = pd.DataFrame(X_pca)
    res2['label'] = klabel
    scatter2 = plt.scatter(res2[0], res2[2],
                           c=list(klabel.iloc[:, 0]),
                           cmap=matplotlib.colors.ListedColormap(colors), s=50)
    plt.title(f'K-Means With PCA ({year})')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.colorbar(scatter2)
    print(f"Running time ({year}):", stop - start)
    plt.tight_layout()
    plt.show()
    return klabel

klabel0 = plot_kmeans_pair(df_transformed0, X0, None, 2015)
klabel1 = plot_kmeans_pair(df_transformed,  X,  None, 2016)
klabel2 = plot_kmeans_pair(df_transformed2, X1, None, 2017)

# ── 14. SILHOUETTE SCORES PER YEAR ────────────────────────────────────
for X_i, year in zip([X0, X, X1], [2015, 2016, 2017]):
    clustering = KMeans(n_clusters=2, random_state=3425, n_init='auto').fit(X_i)
    labels = clustering.labels_
    score = metrics.silhouette_score(X_i, labels, metric='euclidean')
    print(f"Silhouette score (K-means) for year {year}: {score:.4f}")

# ── 15. NEIGHBOURHOOD LABELS ──────────────────────────────────────────
neighborhoods0 = np.array(df_g0.index)
neighborhoods  = np.array(df_g.index)
neighborhoods2 = np.array(df_g2.index)

print('Crime Neighbourhoods by K-Means in 2015')
print(neighborhoods0[np.where(klabel0[0] == 1)])

print('Crime Neighbourhoods by K-Means in 2016')
print(neighborhoods[np.where(klabel1[0] == 1)])

print('Crime Neighbourhoods by K-Means in 2017')
print(neighborhoods2[np.where(klabel2[0] == 1)])

# ── 16. GEO SCATTER ───────────────────────────────────────────────────
plt.figure(figsize=(10, 8))
plt.scatter("Long", "Lat", data=df, c='y', alpha=0.1,
            edgecolor='black', s=2)
plt.grid()
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Toronto Crime')
plt.tight_layout()
plt.show()