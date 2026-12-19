# AI OPD Assistant

A FastAPI-powered virtual OPD assistant for patient intake, AI-style medical interview, symptom analysis, medicine recommendation, prescription PDF generation, patient history, and admin analytics.

## Features

- Patient registration with duplicate phone detection
- Doctor-style AI interview form with browser speech-to-text and text-to-speech
- Disease prediction through a trained scikit-learn model, with a rule-based fallback before training
- Medicine, dosage, precautions, and diet recommendations from `medicine.csv`
- Printable PDF prescription slips
- SQLite database, structured so it can be moved to PostgreSQL later
- Admin login, password hashing, sessions, and dashboard metrics
- Camera capture UI prepared for OpenCV and MediaPipe screening modules

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The core install is enough to run the web app, train the disease model, generate prescriptions, and use the browser voice/camera UI.

Optional advanced AI packages can be installed later:

```powershell
pip install -r app\requirements-ai-optional.txt
```

Whisper, TensorFlow, OpenCV, and MediaPipe may require a compatible` Python version and Microsoft C++ Build Tools on Windows.

## Train Model

```powershell
python app\ai_models\train_model.py
```

This reads:

- `app/datasets/symptoms.csv`
- `app/datasets/disease.csv`
- `app/datasets/medicine.csv`

and writes:

- `app/ai_models/disease_model.joblib`
- `app/ai_models/symptom_vectorizer.joblib`

If the trained files are not present, the app still runs using the medical rule-based fallback.

## Run

```powershell
python run.py
```

Open `http://127.0.0.1:8000`.

Health check:

```powershell
curl http://127.0.0.1:8000/health
```

Default admin login:

- Username: `admin`
- Password: `admin123`

The admin user is stored in the `adminuser` database table with a hashed password. On startup, the app creates the default admin if it does not already exist.

## Backend And Database Connection

The app already uses a backend database through SQLModel:

- Database config: `app/config.py`
- Engine/session setup: `app/database/connection.py`
- Tables/models: `app/models/entities.py`
- Startup database/table creation: `app/main.py`
- Admin seed user and medicines seed data: `app/utils/seed.py`
- Dashboard page query: `app/routes/pages.py`
- API routes: `app/routes/api.py`

Default local database:

```text
app/database/ai_opd.db
```

To configure credentials and database URL, copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Then edit `.env`:

```env
SECRET_KEY=your-long-random-secret
DATABASE_URL=sqlite:///E:/My-Saas-Projects/ai-opd-system/app/database/ai_opd.db
DEFAULT_ADMIN_USERNAME=admin
DEFAULT_ADMIN_PASSWORD=admin123
```

If you change `DEFAULT_ADMIN_USERNAME` and `DEFAULT_ADMIN_PASSWORD`, restart the app. The startup seed will create that admin account in the database if it does not already exist.

Dashboard connection:

- `GET /admin` reads patient count, prescription count, admin count, disease analytics, recent patients, recent prescriptions, and admin account usernames from the database.
- `GET /api/admin/metrics` returns the same dashboard-style data as JSON for frontend/API use.
- `POST /login` checks admin username and password against the database.
- `POST /api/admin/login` checks admin credentials through JSON API.

Use these pages to test the flow:

1. Start backend: `python run.py`
2. Register patient: `http://127.0.0.1:8000/register`
3. Submit OPD symptoms: `http://127.0.0.1:8000/opd?patient_id=1`
4. Login dashboard: `http://127.0.0.1:8000/login`
5. View dashboard: `http://127.0.0.1:8000/admin`

Change the default credentials and `SECRET_KEY` before production use.

## Main Routes

- `GET /` home
- `GET /register` patient registration
- `GET /opd?patient_id=1` AI OPD interview
- `GET /admin` admin dashboard
- `POST /api/patients` register patient
- `POST /api/diagnosis` submit symptoms and generate prescription
- `GET /api/patients/{patient_id}/history` patient history
- `POST /api/admin/login` API login check

## Production Notes

- Replace SQLite with PostgreSQL by setting `DATABASE_URL`.
- Set a strong `SECRET_KEY` in `.env`.
- Put prescriptions behind authenticated access if PDFs contain real patient data.
- Have licensed clinicians review medical protocols before real use.
- The AI output is decision support, not a substitute for professional diagnosis.




uvicorn app.main:app --reload

cd /d e:\UIni\ai-opd-system
alembic current
alembic upgrade head
python run.py
