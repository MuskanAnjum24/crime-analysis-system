"""
Run this once with your dataset to train and save the model.
Place MCI_2014_to_2019.csv in the same folder, then run:
    python train_model.py
"""
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("Loading dataset...")
df = pd.read_csv('MCI_2014_to_2019.csv')
df = df.drop_duplicates(subset='event_unique_id', keep='first')

HOODS = list(df['Neighbourhood'].dropna().unique())
MONTHS_MAP = {'January':1,'February':2,'March':3,'April':4,'May':5,'June':6,
              'July':7,'August':8,'September':9,'October':10,'November':11,'December':12}

df['hood_idx']  = df['Neighbourhood'].apply(lambda x: HOODS.index(x) if x in HOODS else 0)
df['month_num'] = df['occurrencemonth'].map(MONTHS_MAP).fillna(0).astype(int)
df['mci_code'], mci_labels = pd.factorize(df['MCI'])

col_list = ['occurrenceyear','month_num','occurrenceday','occurrencedayofweek',
            'occurrencehour','Division','Hood_ID','premisetype','hood_idx']

df2 = df.dropna(subset=col_list + ['mci_code'])
for col in ['occurrencedayofweek','Division','Hood_ID','premisetype']:
    df2[col], _ = pd.factorize(df2[col])

X = df2[col_list].values
y = df2['mci_code'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=21)

print("Training Random Forest with class_weight='balanced'...")
clf = RandomForestClassifier(n_estimators=100, criterion='entropy',
                              random_state=42, class_weight='balanced', n_jobs=-1)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {acc*100:.2f}%")

with open('crime_model.pkl', 'wb') as f:
    pickle.dump({'model': clf, 'mci_labels': list(mci_labels), 'hoods': HOODS}, f)

print("✅ Model saved to crime_model.pkl")
print("   Now run: python app.py")
