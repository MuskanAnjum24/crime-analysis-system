"""
app.py — Flask backend for Crime Analytics
Connects frontend HTML pages to:
  - SQLite database (login / register)
  - ML model (crime prediction)
"""

from flask import Flask, request, jsonify, send_from_directory, session
from flask_cors import CORS
import pickle
import os
import numpy as np

from database import init_db, login_user, register_user, get_all_users

app = Flask(__name__, static_folder='frontend')
app.secret_key = 'crime_analytics_secret_key_2024'
CORS(app, supports_credentials=True)

init_db()

MODEL_PATH = 'crime_model.pkl'
model      = None
mci_labels = None
hoods_list = None

try:
    with open(MODEL_PATH, 'rb') as f:
        saved = pickle.load(f)
        model      = saved['model']
        mci_labels = saved.get('mci_labels', None)
        hoods_list = saved.get('hoods', None)
    print("✅ ML model loaded")
    if mci_labels:
        print(f"   Classes: {mci_labels}")
except Exception as e:
    print(f"⚠️  Model not found ({e}). Using rule-based fallback.")

CRIME_LABELS = ['Assault', 'Auto Theft', 'Break and Enter', 'Robbery', 'Theft Over']

PREMISE_STRINGS = {
    '0': 'Apartment', '1': 'Commercial', '2': 'House',
    '3': 'Outside',   '4': 'Other',      '5': 'Transit', '6': 'Educational',
}

DIVISIONS   = ['D11','D12','D13','D14','D22','D23','D31','D32','D33','D41','D42','D43','D51','D52','D53']
MONTHLY_AVG = {'1':85,'2':78,'3':92,'4':98,'5':105,'6':118,'7':122,'8':119,'9':108,'10':101,'11':94,'12':88}

HOOD_RISK = {
    'Waterfront Communities': 85, 'Bay Street Corridor': 82,
    'Church-Yonge Corridor': 78, 'Moss Park': 88, 'Niagara': 72,
    'Kensington-Chinatown': 65, 'Trinity-Bellwoods': 60,
    'South Riverdale': 63, 'Annex': 58, 'Roncesvalles': 52,
    'Downtown Core': 80, 'North York Centre': 55,
    'Scarborough Village': 62, 'Etobicoke Centre': 57,
    'West Humber-Clairville': 68,
}

PREMISE_TOP_CRIMES = {
    '0': ['Assault', 'Break and Enter', 'Robbery'],
    '1': ['Theft Over', 'Robbery', 'Break and Enter'],
    '2': ['Break and Enter', 'Assault', 'Auto Theft'],
    '3': ['Assault', 'Robbery', 'Auto Theft'],
    '4': ['Assault', 'Theft Over', 'Robbery'],
    '5': ['Assault', 'Theft Over', 'Break and Enter'],
    '6': ['Assault', 'Break and Enter', 'Theft Over'],
}

# ═══════════════════════════════════════
# FRONTEND ROUTES
# ═══════════════════════════════════════

@app.route('/')
def root():
    return send_from_directory('frontend', 'splash.html')

@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory('frontend', filename)

# ═══════════════════════════════════════
# AUTH ROUTES
# ═══════════════════════════════════════

@app.route('/api/login', methods=['POST'])
def login():
    data     = request.json
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()
    if not username or not password:
        return jsonify({'success': False, 'message': 'Username and password required'}), 400
    success, result = login_user(username, password)
    if success:
        session['user_id']   = result['id']
        session['username']  = result['username']
        session['full_name'] = result['full_name']
        return jsonify({'success': True, 'message': 'Login successful',
                        'user': {'id': result['id'], 'username': result['username'],
                                 'full_name': result['full_name'], 'email': result['email']}})
    return jsonify({'success': False, 'message': result}), 401


@app.route('/api/register', methods=['POST'])
def register():
    data      = request.json
    full_name = data.get('full_name', '').strip()
    username  = data.get('username', '').strip()
    email     = data.get('email', '').strip()
    password  = data.get('password', '').strip()
    if not all([full_name, username, email, password]):
        return jsonify({'success': False, 'message': 'All fields are required'}), 400
    if len(password) < 6:
        return jsonify({'success': False, 'message': 'Password must be at least 6 characters'}), 400
    success, message = register_user(full_name, username, email, password)
    if success:
        return jsonify({'success': True, 'message': message})
    return jsonify({'success': False, 'message': message}), 409


@app.route('/api/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'success': True, 'message': 'Logged out'})


@app.route('/api/me', methods=['GET'])
def me():
    if 'username' in session:
        return jsonify({'logged_in': True, 'username': session['username'], 'full_name': session['full_name']})
    return jsonify({'logged_in': False})

# ═══════════════════════════════════════
# PREDICTION ROUTE (fixed to properly use trained model)
# ═══════════════════════════════════════

@app.route('/api/predict', methods=['POST'])
def predict():
    data  = request.json
    hood  = data.get('neighbourhood', '')
    day   = int(data.get('dayofweek', 0))
    hour  = int(data.get('hour', 12))
    prem  = str(data.get('premise', '0'))
    month = str(data.get('month', '6'))

    predicted_crime = None
    probabilities   = {}
    model_used      = 'RuleBasedFallback'

    if model is not None:
        try:
            # Encode features matching train_model.py column order:
            # ['occurrenceyear','month_num','occurrenceday','occurrencedayofweek',
            #  'occurrencehour','Division','Hood_ID','premisetype','hood_idx']

            # hood_idx: use saved hoods list from training
            if hoods_list and hood in hoods_list:
                hood_idx = hoods_list.index(hood)
            elif hoods_list:
                matches  = [i for i, h in enumerate(hoods_list) if hood.lower() in h.lower()]
                hood_idx = matches[0] if matches else 0
            else:
                hood_idx = list(HOOD_RISK.keys()).index(hood) if hood in HOOD_RISK else 0

            month_num = int(month)
            occ_day   = 15  # neutral mid-month

            # premisetype factorize alphabetical order from dataset
            prem_alpha = ['Apartment','Commercial','Educational','House','Other','Outside','Transit']
            prem_str   = PREMISE_STRINGS.get(prem, 'Apartment')
            prem_enc   = prem_alpha.index(prem_str) if prem_str in prem_alpha else 0

            # Division & Hood_ID as proxy
            div_enc  = hood_idx % 15
            hood_id  = (hood_idx % 140) + 1

            X    = np.array([[2017, month_num, occ_day, day, hour, div_enc, hood_id, prem_enc, hood_idx]])
            pred = model.predict(X)[0]

            labels          = mci_labels if mci_labels else CRIME_LABELS
            predicted_crime = labels[pred] if pred < len(labels) else labels[0]

            if hasattr(model, 'predict_proba'):
                proba         = model.predict_proba(X)[0]
                probabilities = {labels[i]: round(float(p) * 100, 1)
                                 for i, p in enumerate(proba) if i < len(labels)}
            model_used = 'RandomForest'

        except Exception as e:
            print('Model predict error:', e)

    # Risk score
    risk = HOOD_RISK.get(hood, 55)
    if hour in [22,23,0,1,2,3]: risk = min(97, risk + 18)
    elif hour >= 18:             risk = min(97, risk + 8)
    if day in [5, 6]:            risk = min(97, risk + 6)
    if prem == '3':              risk = min(97, risk + 10)
    if int(month) in [6,7,8]:   risk = min(97, risk + 5)

    labels = mci_labels if mci_labels else CRIME_LABELS

    if predicted_crime and probabilities:
        sorted_crimes = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        top_crimes    = [c for c, _ in sorted_crimes[:3]]
    elif predicted_crime:
        top_crimes = ([predicted_crime] +
                      [c for c in PREMISE_TOP_CRIMES.get(prem, labels[:3]) if c != predicted_crime])[:3]
    else:
        top_crimes = PREMISE_TOP_CRIMES.get(prem, labels[:3])[:3]

    if not probabilities:
        probabilities = {
            top_crimes[0]: round(risk * 0.55, 1),
            top_crimes[1]: round(risk * 0.32, 1),
            top_crimes[2]: round(risk * 0.18, 1),
        }

    div_idx    = abs(len(hood) + day) % len(DIVISIONS)
    confidence = min(94, round(55 + risk * 0.35))
    level      = 'HIGH' if risk >= 70 else 'MODERATE' if risk >= 45 else 'LOW'

    return jsonify({
        'risk_score':      risk,
        'risk_level':      level,
        'predicted_crime': predicted_crime or top_crimes[0],
        'top_crimes':      [{'name': c, 'probability': probabilities.get(c, 0.0)} for c in top_crimes],
        'division':        DIVISIONS[div_idx],
        'monthly_avg':     MONTHLY_AVG.get(month, 95),
        'confidence':      confidence,
        'model_used':      model_used,
    })


@app.route('/api/analysis', methods=['GET'])
def analysis():
    return jsonify({
        'total_records': 140005,
        'years': '2014-2019',
        'mci_distribution': {
            'Assault': 54.0, 'Break and Enter': 21.0,
            'Auto Theft': 11.1, 'Robbery': 10.4, 'Theft Over': 3.3
        },
        'model_metrics': {
            'random_forest_accuracy': 58.38,
            'prophet_rmse': 15.76,
            'arima_rmse': 16.91,
            'kmeans_silhouette_k2': 0.730,
        },
    })


if __name__ == '__main__':
    print("\n🚀 Crime Analytics Server starting...")
    print("   Open: http://localhost:5000\n")
    app.run(debug=True, port=5000)
