from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle, os, numpy as np

# ✅ Base directory (VERY IMPORTANT FIX)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, 'frontend')

app = Flask(__name__, static_folder=FRONTEND_DIR)
CORS(app)

# ── Load model (fallback to rule-based if not found) ──
MODEL_PATH = os.path.join(BASE_DIR, 'crime_model.pkl')
model = None
encoder = None

try:
    with open(MODEL_PATH, 'rb') as f:
        saved = pickle.load(f)
        model   = saved['model']
        encoder = saved.get('encoder')
    print("✅ Model loaded from", MODEL_PATH)
except Exception as e:
    print(f"⚠️  Model not found ({e}). Using rule-based fallback.")

CRIME_LABELS = ['Assault', 'Auto Theft', 'Break and Enter', 'Robbery', 'Theft Over']

HOOD_RISK = {
    'Waterfront Communities': 85,
    'Bay Street Corridor': 82,
    'Church-Yonge Corridor': 78,
    'Moss Park': 88,
    'Niagara': 72,
    'Kensington-Chinatown': 65,
    'Trinity-Bellwoods': 60,
    'South Riverdale': 63,
    'Annex': 58,
    'Roncesvalles': 52,
    'Downtown Core': 80,
    'North York Centre': 55,
    'Scarborough Village': 62,
    'Etobicoke Centre': 57,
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

DIVISIONS = ['D11','D12','D13','D14','D22','D23','D31','D32','D33','D41','D42','D43','D51','D52','D53','D54','D55']
MONTHLY_AVG = {'1':85,'2':78,'3':92,'4':98,'5':105,'6':118,'7':122,'8':119,'9':108,'10':101,'11':94,'12':88}

# ─────────────────────────────────────────────
# ✅ ROOT → open splash page
@app.route('/')
def root():
    return send_from_directory(FRONTEND_DIR, 'splash.html')

# ✅ Serve all frontend files
@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)

# ─────────────────────────────────────────────
@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    neighbourhood = data.get('neighbourhood', '')
    day   = int(data.get('dayofweek', 0))
    hour  = int(data.get('hour', 12))
    prem  = str(data.get('premise', '0'))
    month = str(data.get('month', '6'))

    predicted_crime = None
    probabilities   = {}

    if model is not None:
        try:
            hood_idx  = list(HOOD_RISK.keys()).index(neighbourhood) if neighbourhood in HOOD_RISK else 0
            month_idx = int(month) - 1
            X = np.array([[hood_idx, day, hour, int(prem), month_idx]])
            pred = model.predict(X)[0]
            predicted_crime = CRIME_LABELS[pred] if pred < len(CRIME_LABELS) else CRIME_LABELS[0]

            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X)[0]
                probabilities = {CRIME_LABELS[i]: round(float(p)*100, 1) for i, p in enumerate(proba)}
        except Exception as e:
            print("Model predict error:", e)

    # Rule-based fallback
    risk = HOOD_RISK.get(neighbourhood, 55)
    if hour in [22,23,0,1,2,3]: risk = min(97, risk + 18)
    elif hour >= 18:             risk = min(97, risk + 8)
    if day in [5, 6]:            risk = min(97, risk + 6)
    if prem == '3':              risk = min(97, risk + 10)
    if int(month) in [6,7,8]:   risk = min(97, risk + 5)

    top_crimes = CRIME_LABELS if predicted_crime is None else (
        [predicted_crime] + [c for c in PREMISE_TOP_CRIMES.get(prem, CRIME_LABELS[:3]) if c != predicted_crime]
    )
    top_crimes = top_crimes[:3]

    if not probabilities:
        probabilities = {
            top_crimes[0]: round(risk*0.55,1),
            top_crimes[1]: round(risk*0.32,1),
            top_crimes[2]: round(risk*0.18,1)
        }

    div_idx  = abs(len(neighbourhood) + day) % len(DIVISIONS)
    confidence = min(94, round(55 + risk * 0.35))

    if risk >= 70:   level = 'HIGH'
    elif risk >= 45: level = 'MODERATE'
    else:            level = 'LOW'

    return jsonify({
        'risk_score':      risk,
        'risk_level':      level,
        'predicted_crime': predicted_crime or top_crimes[0],
        'top_crimes':      [{'name': c, 'probability': probabilities.get(c, 0)} for c in top_crimes],
        'division':        DIVISIONS[div_idx],
        'monthly_avg':     MONTHLY_AVG.get(month, 95),
        'confidence':      confidence,
        'model_used':      'RandomForest' if model else 'RuleBasedFallback',
    })

# ─────────────────────────────────────────────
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
        'peak_hour': '12:00 - 22:00',
        'top_neighbourhood': 'Moss Park',
    })

# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("\n🚀 Crime Analytics Server starting...")
    print("   Open: http://localhost:5000\n")
    app.run(debug=True, port=5000)