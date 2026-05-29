================================================
  CRIME ANALYTICS — SETUP GUIDE
================================================

FOLDER STRUCTURE (after setup):
  project/
  ├── app.py                  ← Flask backend (main server)
  ├── train_model.py          ← Run once to train the ML model
  ├── crime_model.pkl         ← Generated after training
  ├── requirements.txt
  ├── MCI_2014_to_2019.csv    ← Your dataset (place here)
  └── frontend/
      ├── splash.html
      ├── index.html
      ├── analysis.html
      ├── prediction.html     ← Now calls /api/predict
      ├── login.html
      ├── register.html
      ├── services.html
      └── contact.html

STEP 1 — Install dependencies:
  pip install flask flask-cors numpy pandas scikit-learn

STEP 2 — Train the model (needs dataset):
  python train_model.py

STEP 3 — Run the server:
  python app.py

STEP 4 — Open in browser:
  http://localhost:5000

================================================
  HOW IT WORKS
================================================
- Flask serves all HTML pages from the /frontend folder
- prediction.html sends form data to /api/predict (POST)
- Flask returns JSON: risk score, crime type, probabilities
- If crime_model.pkl exists → uses Random Forest model
- If not → uses rule-based fallback (still works fine)

API ENDPOINTS:
  POST /api/predict   — predict crime type + risk score
  GET  /api/analysis  — summary stats for the dashboard

LOGIN CREDENTIALS (demo):
  Username: admin
  Password: admin123
================================================
