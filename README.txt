================================================
  CRIME ANALYTICS — SETUP GUIDE (WITH DATABASE)
================================================

FOLDER STRUCTURE:
  project/
  ├── app.py                  ← Flask server (main entry point)
  ├── database.py             ← SQLite DB helpers (login/register)
  ├── crime_analytics.db      ← Auto-created on first run
  ├── train_model.py          ← Run once to train ML model
  ├── crime_model.pkl         ← Generated after training
  ├── requirements.txt
  └── frontend/
      ├── login.html          ← Calls /api/login
      ├── register.html       ← Calls /api/register
      ├── prediction.html     ← Calls /api/predict
      └── ... (other pages)

QUICK START:
  pip install flask flask-cors numpy pandas scikit-learn
  python app.py
  Open: http://localhost:5000
  Default login: admin / admin123

HOW IT WORKS:
  login.html  → fetch POST /api/login   → database.py → SQLite DB
  register.html → fetch POST /api/register → database.py → SQLite DB

API ENDPOINTS:
  POST /api/login      { username, password }
  POST /api/register   { full_name, username, email, password }
  POST /api/logout
  GET  /api/me
  POST /api/predict    { neighbourhood, dayofweek, hour, premise, month }
  GET  /api/analysis
================================================
