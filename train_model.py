"""
train_model.py — Improved training script for Crime Analytics
Run once with MCI_2014_to_2019.csv in the same folder:
    python train_model.py

Improvements over original:
  - More features: time-of-day bins, season, weekend flag
  - Tuned hyperparameters (n_estimators=300, max_depth=20)
  - Saves hoods + label encoders for correct runtime encoding
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

print("Loading dataset...")
df = pd.read_csv('MCI_2014_to_2019.csv')
df = df.drop_duplicates(subset='event_unique_id', keep='first')
print(f"Records after dedup: {len(df)}")

MONTHS_MAP = {
    'January':1,'February':2,'March':3,'April':4,'May':5,'June':6,
    'July':7,'August':8,'September':9,'October':10,'November':11,'December':12
}
df['month_num'] = df['occurrencemonth'].map(MONTHS_MAP).fillna(0).astype(int)

HOODS = list(df['Neighbourhood'].dropna().unique())
df['hood_idx'] = df['Neighbourhood'].apply(lambda x: HOODS.index(x) if x in HOODS else 0)

def hour_bin(h):
    if   0  <= h < 6:  return 0
    elif 6  <= h < 12: return 1
    elif 12 <= h < 18: return 2
    else:              return 3

def season(m):
    if m in [12, 1, 2]: return 0
    if m in [3, 4, 5]:  return 1
    if m in [6, 7, 8]:  return 2
    return 3

df['hour_bin']  = df['occurrencehour'].apply(hour_bin)
df['season']    = df['month_num'].apply(season)
df['is_weekend'] = df['occurrencedayofweek'].apply(
    lambda x: 1 if str(x).lower() in ['saturday','sunday','5','6'] else 0
)

le_dow  = LabelEncoder()
le_div  = LabelEncoder()
le_prem = LabelEncoder()

df2 = df.dropna(subset=['occurrencedayofweek','Division','Hood_ID',
                         'premisetype','occurrencehour','month_num','hood_idx']).copy()
df2['dow_enc']  = le_dow.fit_transform(df2['occurrencedayofweek'].astype(str))
df2['div_enc']  = le_div.fit_transform(df2['Division'].astype(str))
df2['prem_enc'] = le_prem.fit_transform(df2['premisetype'].astype(str))
df2['mci_code'], mci_labels = pd.factorize(df2['MCI'])

print(f"MCI classes: {list(mci_labels)}")

FEATURES = [
    'occurrenceyear','month_num','season',
    'occurrenceday','dow_enc','is_weekend',
    'occurrencehour','hour_bin',
    'div_enc','Hood_ID','prem_enc','hood_idx'
]

df2 = df2.dropna(subset=FEATURES + ['mci_code'])
X = df2[FEATURES].values
y = df2['mci_code'].values
print(f"Training samples: {len(X)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training Random Forest (n_estimators=300, max_depth=20) ...")
clf = RandomForestClassifier(
    n_estimators=300, max_depth=20,
    min_samples_split=5, min_samples_leaf=2,
    criterion='entropy', class_weight='balanced',
    random_state=42, n_jobs=-1
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc*100:.2f}%")
print(classification_report(y_test, y_pred, target_names=list(mci_labels)))

with open('crime_model.pkl', 'wb') as f:
    pickle.dump({
        'model':      clf,
        'mci_labels': list(mci_labels),
        'hoods':      HOODS,
        'features':   FEATURES,
        'le_dow':     le_dow,
        'le_div':     le_div,
        'le_prem':    le_prem,
    }, f)

print("Model saved to crime_model.pkl")
print("Feature importances:")
for feat, imp in sorted(zip(FEATURES, clf.feature_importances_), key=lambda x: -x[1]):
    print(f"  {feat:25s} {imp:.4f}")
print("\nNow run: python app.py")
