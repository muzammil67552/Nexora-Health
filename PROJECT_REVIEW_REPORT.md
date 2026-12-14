# AI OPD Assistant — Project Review Report

**Reviewed Path:** `e:\UIni\ai-opd-system\ai-opd-system`  
**Review Date:** December 14, 2026  

---

## 1. Executive Summary & Current Project Status

**AI OPD Assistant** is a FastAPI-based virtual Outpatient Department (OPD) web application with a SQLite/SQLModel backend, Jinja2 server-rendered templates, vanilla JavaScript frontend, scikit-learn disease prediction, and ReportLab PDF generation.

### What Has Been Built So Far
- **Patient Intake & Duplicate Detection:** Full registration form (`/register`, `POST /api/patients`) with duplicate phone number detection, live table updates, and diagnosis status tracking (`Yes Diagnosed` / `Still Not Diagnosed`).
- **AI Medical Interview (`/opd`):** Symptom intake form with browser-based Speech-to-Text (`SpeechRecognition`) and Text-to-Speech (`SpeechSynthesis`) for guided doctor-style questioning, plus a live browser camera preview (`getUserMedia`).
- **Disease Prediction Engine:** A trained scikit-learn `VotingClassifier` (`RandomForestClassifier` + `LogisticRegression` + `MultinomialNB`) using `TfidfVectorizer`, with an automatic rule-based keyword fallback if `.joblib` artifacts are missing.
- **Medicine & Care Plan Mapping:** Database-backed `Medicine` table seeded from `app/datasets/medicine.csv`, mapping predicted diseases to medicines, dosages, precautions, and diet advice.
- **PDF Generation:** Automated generation of printable Prescription Slips (`prescription_{id}_{patient_id}.pdf`) and Patient OPD Reports (`patient_report_{patient_id}.pdf`) using ReportLab.
- **Admin Authentication & Dashboard:** Session-based admin login (`/login`, `POST /login`, `/logout`) with bcrypt password hashing and a clinic analytics dashboard (`/admin`, `GET /api/admin/metrics`).

---

## 2. End-to-End Workflow & Functionality Review

### A. Application Startup & Seeding
1. `run.py` launches Uvicorn (`app.main:app` on `127.0.0.1:8000` with `reload=True`).
2. `app/main.py` initializes `FastAPI`, attaches Starlette `SessionMiddleware`, mounts `/static`, and registers `pages.router` and `api.router`.
3. On startup (`@app.on_event("startup")`):
   - `create_db_and_tables()` creates SQLite tables (`patient`, `symptomrecord`, `medicine`, `prescription`, `adminuser`) via `SQLModel.metadata.create_all(engine)`.
   - `seed_initial_data(session)` creates the default admin account (`admin` / `admin123` from config) if absent and populates the `medicine` table from `app/datasets/medicine.csv` if empty.

### B. Workflow 1: Patient Registration (`/register`)
1. `GET /register` (`app/routes/pages.py`) queries the 25 most recent `Patient` records and checks which patient IDs have entries in `Prescription`, rendering `register.html`.
2. Submitting `#patientForm` triggers `app.js` to send `POST /api/patients` with JSON (`name`, `age`, `gender`, `phone`, `weight`, `height`, `blood_group`, `existing_diseases`).
3. `register_patient()` (`app/routes/api.py`):
   - Checks if `Patient.phone` already exists. If yes, returns `{"patient": existing, "duplicate": True, "diagnosed": ...}` without creating a duplicate.
   - Otherwise sanitizes string fields with `sanitize_text()`, inserts a new `Patient`, and returns `duplicate: False`.
4. `app.js` reveals `#registeredPatientCard` with the assigned Patient ID, a direct link to `/opd?patient_id={id}`, and prepends/updates the row in `#patientRecordsTable`.
5. Each row has a **Download** link (`GET /api/patients/{patient_id}/download`) that generates `patient_report_{patient_id}.pdf` on demand and redirects to `/static/prescriptions/patient_report_{patient_id}.pdf`.

### C. Workflow 2: AI Medical Interview & Diagnosis (`/opd`)
1. `GET /opd?patient_id=...` renders `opd.html` with the Patient ID pre-filled if provided.
2. **Voice Interview (`app.js`):**
   - **Ask Questions (`#guidedInterviewBtn`):** Sequentially speaks 7 prompts (`symptoms_text`, `duration`, `pain`, `allergies`, `previous_history`, `fever`, `cough`) using `window.speechSynthesis` and listens for answers via `window.SpeechRecognition` / `webkitSpeechRecognition`, auto-filling form inputs and checkboxes.
   - **Read Questions (`#readBtn`):** Reads all interview questions aloud.
3. **Camera Screening (`app.js`):**
   - **Start Camera (`#cameraBtn`):** Requests webcam access via `navigator.mediaDevices.getUserMedia({ video: true, audio: false })` and streams it into `<video id="cameraPreview">`.
4. **Diagnosis Submission:**
   - Submitting `#symptomForm` sends `POST /api/diagnosis` with `patient_id`, `symptoms_text`, `duration`, `fever`, `cough`, `pain`, `allergies`, `previous_history`.
   - `submit_symptoms()` validates and normalizes the payload (`_normalize_symptom_payload`), verifies the patient exists, and calls `create_diagnosis(session, clean_payload)` in `app/controllers/opd_controller.py`:
     1. Saves `SymptomRecord` to the database.
     2. Calls `predictor.predict(payload.symptoms_text)`.
     3. Calls `get_medicine_plan(session, prediction["disease"])` and `merge_precautions(medicines)`.
     4. Saves `Prescription` to the database.
   - Calls `generate_prescription_pdf(patient, symptom, prescription)` and updates `prescription.pdf_path`.
   - Frontend redirects to `/result/{prescription.id}`.

### D. Workflow 3: Diagnosis Result & PDF Output (`/result/{prescription_id}`)
1. `GET /result/{prescription_id}` fetches `Prescription` and `Patient` and renders `result.html`.
2. Displays predicted disease, patient name, confidence (`%`), severity (`Low` / `Medium` / `High`), precautions, and an **Open Prescription PDF** button pointing to `prescription.pdf_path`.

### E. Workflow 4: Admin Login & Analytics Dashboard (`/login`, `/admin`)
1. `GET /admin` checks `request.session.get("admin")`; if missing, redirects to `/login`.
2. `POST /login` verifies `AdminUser.username` and `verify_password(password, admin.password_hash)` (bcrypt), sets `request.session["admin"]`, and redirects to `/admin`.
3. `GET /admin` queries total patients, total prescriptions, total admins, disease counts grouped by `predicted_disease`, 12 recent prescriptions, 8 recent patients, and all admin accounts, rendering `admin.html`.
4. `GET /logout` clears the session and redirects to `/`.
5. JSON equivalents exist at `POST /api/admin/login` and `GET /api/admin/metrics`.

---

## 3. Tech Stack & AI/ML Model Architecture

### Core Technology Stack
| Layer | Technology | Version / Details |
| :--- | :--- | :--- |
| **Web Framework** | FastAPI | `0.115.6` with Uvicorn (`0.34.0`) |
| **Database & ORM** | SQLModel (`0.0.22`) + SQLite | `app/database/ai_opd.db` (configurable via `DATABASE_URL` for PostgreSQL) |
| **Templates & UI** | Jinja2 (`3.1.5`), HTML5, CSS3, Vanilla JS | Responsive grid layout, browser Web Speech API, MediaDevices API |
| **Security & Auth** | Starlette `SessionMiddleware`, `itsdangerous`, `passlib[bcrypt]`, `bcrypt` | Cookie sessions + bcrypt password hashing + `html.escape` sanitization |
| **PDF Generation** | ReportLab (`4.2.5`) | `SimpleDocTemplate` (A4) with styled tables |
| **ML & Data** | scikit-learn (`1.6.0`), pandas (`2.2.3`), numpy (`2.2.1`), joblib (`1.4.2`) | TF-IDF + Ensemble Classifier |

### AI / ML Model Details (`app/ai_models/train_model.py` & `app/services/ai_service.py`)
1. **Training Dataset (`app/datasets/symptoms.csv`):**
   - Contains **10 diseases**: `Common Cold`, `Influenza`, `Migraine`, `Gastritis`, `Allergic Rhinitis`, `Bronchitis`, `Urinary Tract Infection`, `Hypertension`, `Diabetes Alert`, `Skin Allergy`.
   - `expand_training_rows()` expands each disease row into multiple text samples: the full pipe-joined symptom list, each individual symptom, and `"<disease> symptoms <symptoms>"`.
2. **Feature Extraction:**
   - `TfidfVectorizer(ngram_range=(1, 2), lowercase=True)` saved to `app/ai_models/symptom_vectorizer.joblib`.
3. **Ensemble Classifier:**
   - Soft-voting `VotingClassifier` combining:
     - `RandomForestClassifier(n_estimators=120, random_state=42)`
     - `LogisticRegression(max_iter=1000)`
     - `MultinomialNB()`
   - Saved to `app/ai_models/disease_model.joblib`.
4. **Inference & Fallback (`DiseasePredictor` in `ai_service.py`):**
   - Loads `disease_model.joblib` and `symptom_vectorizer.joblib` on startup (also checks optional `label_encoder.joblib`, which is not currently generated).
   - **ML Mode:** Transforms `symptoms_text.lower()` with the TF-IDF vectorizer, predicts the disease, and computes `confidence = round(max(predict_proba) * 100, 2)`.
   - **Rule-Based Fallback:** If `.joblib` files are absent, scores keyword matches against `symptoms.csv`; defaults to `"General Viral Illness"` if no keywords match, with `confidence = min(92.0, 48.0 + best_score * 14.0)`.
   - **Severity Scoring:** Checks `SEVERITY_KEYWORDS` (`High`: breathing, chest pain, confusion, severe, unconscious, bleeding; `Medium`: fever, pain, vomiting, weakness, rash, infection). If none match, returns `Medium` when `confidence >= 85`, otherwise `Low`.
5. **Optional / Planned AI Modules:**
   - `app/requirements-ai-optional.txt` lists `openai-whisper`, `opencv-python`, `mediapipe`, `tensorflow`, and `transformers`.
   - `app/services/voice_service.py` and `app/services/vision_service.py` currently return readiness/status JSON payloads; browser-side Web Speech API and `getUserMedia` handle active voice and camera UI features.

---

## 4. File-by-File Review

### Root & Configuration
| File | Purpose & What Was Done |
| :--- | :--- |
| `run.py` | Entry point running `uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)`. |
| `requirements.txt` | Delegates to `-r app/requirements.txt`. |
| `.env.example` | Sample environment variables (`SECRET_KEY`, `DATABASE_URL`, `DEFAULT_ADMIN_USERNAME`, `DEFAULT_ADMIN_PASSWORD`). |
| `README.md` | Project documentation covering setup, model training, running, DB/env config, routes, and production notes. |
| `app/requirements.txt` | Core Python dependencies (FastAPI, Uvicorn, SQLModel, scikit-learn, ReportLab, passlib/bcrypt, SpeechRecognition, pyttsx3, etc.). |
| `app/requirements-ai-optional.txt` | Optional heavy AI dependencies (Whisper, OpenCV, MediaPipe, TensorFlow, Transformers). |
| `app/config.py` | Pydantic `Settings` class loading `.env` and defining paths for DB, ML models, and prescriptions; `get_settings()` ensures required directories exist. |
| `app/__init__.py` | Package docstring. |
| `app/main.py` | Creates FastAPI app, configures `SessionMiddleware`, mounts `/static`, includes `pages` and `api` routers, runs DB creation + seeding on startup, and exposes `GET /health`. |

### Models & Database
| File | Purpose & What Was Done |
| :--- | :--- |
| `app/database/connection.py` | Creates SQLAlchemy/SQLModel `engine` (with `check_same_thread=False` for SQLite), `create_db_and_tables()`, and `get_session()` dependency. |
| `app/database/ai_opd.db` | Existing SQLite database containing persisted patient, symptom, medicine, prescription, and admin records. |
| `app/models/entities.py` | SQLModel table definitions: `Patient`, `SymptomRecord`, `Medicine`, `Prescription`, `AdminUser`. |
| `app/models/schemas.py` | Pydantic request validation schemas: `PatientCreate`, `SymptomCreate`, `LoginRequest`. |
| `app/models/__init__.py` | Exports all 5 entity classes. |
| `app/database/__init__.py` | Package docstring. |

### AI Models, Datasets & Services
| File | Purpose & What Was Done |
| :--- | :--- |
| `app/ai_models/train_model.py` | Training script expanding `symptoms.csv`, fitting `TfidfVectorizer` + `VotingClassifier`, printing classification report, and saving `.joblib` files. |
| `app/ai_models/disease_model.joblib` | Trained serialized `VotingClassifier` artifact. |
| `app/ai_models/symptom_vectorizer.joblib` | Trained serialized `TfidfVectorizer` artifact. |
| `app/ai_models/__init__.py` | Package docstring. |
| `app/datasets/symptoms.csv` | 10 diseases with pipe-delimited symptoms and baseline severity. |
| `app/datasets/medicine.csv` | 13 medicine mappings across the 10 diseases (`disease`, `medicine`, `dosage`, `precautions`, `diet`). |
| `app/datasets/disease.csv` | 10 diseases with `description` and `red_flags` metadata. |
| `app/services/ai_service.py` | `DiseasePredictor` class handling `.joblib` loading, ML prediction, keyword fallback, and severity classification. |
| `app/services/medical_service.py` | Queries `Medicine` table by disease (with `DEFAULT_MEDICINE` fallback), merges precautions, and serializes/deserializes `medicines_json`. |
| `app/services/pdf_service.py` | ReportLab PDF generators: `generate_prescription_pdf()` and `generate_patient_report_pdf()`. |
| `app/services/vision_service.py` | Returns status metadata for camera capture and planned OpenCV/MediaPipe modules. |
| `app/services/voice_service.py` | Returns status metadata for browser STT and planned Whisper integration, plus `text_to_speech_script()`. |
| `app/services/__init__.py` | Package docstring. |

### Controllers, Routes & Utilities
| File | Purpose & What Was Done |
| :--- | :--- |
| `app/controllers/opd_controller.py` | `create_diagnosis()` orchestrating `SymptomRecord` persistence, `predictor.predict()`, `get_medicine_plan()`, and `Prescription` persistence. |
| `app/controllers/__init__.py` | Package docstring. |
| `app/routes/api.py` | REST endpoints: `POST /api/patients`, `POST /api/diagnosis`, `GET /api/prescriptions/{id}`, `GET /api/patients/{id}/history`, `GET /api/patients/{id}/download`, `GET /api/patients/search/{query}`, `POST /api/admin/login`, `GET /api/admin/metrics`, `GET /api/voice/status`, `GET /api/camera/status`. |
| `app/routes/pages.py` | HTML page routes: `/`, `/register`, `/opd`, `/result/{prescription_id}`, `/login`, `POST /login`, `/logout`, `/admin`. |
| `app/routes/__init__.py` | Package docstring. |
| `app/utils/security.py` | `hash_password()`, `verify_password()` (bcrypt), and `sanitize_text()` (whitespace normalization + `html.escape`). |
| `app/utils/seed.py` | `seed_initial_data()` creating default `AdminUser` and loading `medicine.csv` into `Medicine`. |
| `app/utils/__init__.py` | Package docstring. |

### Templates & Static Assets
| File | Purpose & What Was Done |
| :--- | :--- |
| `app/templates/base.html` | Shared layout with top navigation bar (`Register`, `AI OPD`, `Dashboard`) and `app.js` script include. |
| `app/templates/home.html` | Landing page with 4-step workflow overview and feature cards (Voice, Camera, Medical History). |
| `app/templates/register.html` | Two-column patient registration form, post-registration Patient ID card, and recent registration records table with download links. |
| `app/templates/opd.html` | Symptom intake form, guided voice interview controls, and camera screening side panel. |
| `app/templates/result.html` | Diagnosis summary cards (Patient, Confidence, Severity), precautions, and PDF download link. |
| `app/templates/login.html` | Admin login form with default placeholder/value hints. |
| `app/templates/admin.html` | Protected clinic dashboard showing KPI counts, disease analytics `<meter>` bars, prescription history, recent patients, and admin accounts. |
| `app/static/js/app.js` | Client-side form handling (`#patientForm`, `#symptomForm`), live table DOM updates, Web Speech API guided interview, and camera preview logic. |
| `app/static/css/styles.css` | Complete responsive medical UI theme, cards, tables, status pills, animations, and mobile media queries. |
| `app/static/prescriptions/*` | Contains generated sample PDFs (`prescription_1_1.pdf`–`prescription_6_5.pdf`, `patient_report_2.pdf`). |
| `app/static/images/*` | `medical-bg.svg` (used in CSS backgrounds) and `ChatGPT Image May 19, 2026, 04_25_43 PM.png`. |

---

## 5. Key Observations & Technical Gaps Identified

1. **Structured Symptom Fields Unused by ML Model:** `opd.html` collects `fever`, `cough`, `pain`, `duration`, `allergies`, and `previous_history`, and stores them in `SymptomRecord`, but `create_diagnosis()` only passes `payload.symptoms_text` to `predictor.predict()`. Allergies and existing diseases are also not cross-checked against recommended medicines.
2. **Small Dataset & Train/Test Leakage in `train_model.py`:** `symptoms.csv` has only 10 base rows. `expand_training_rows()` generates ~60–70 rows and includes the disease name in one synthetic row (`f"{row['disease']} symptoms ..."`), and `train_test_split` is performed after expansion rather than on independent clinical cases.
3. **Unused Dataset (`disease.csv`):** `app/datasets/disease.csv` defines `description` and `red_flags` for each disease, but no service or route currently reads or displays it.
4. **Result Page Missing Medicine Table:** `result.html` displays disease, confidence, severity, and precautions, but does not render the prescribed medicines or diet plan on the web page (they are only visible inside the generated PDF).
5. **Unauthenticated API & Static PDF Access:** `GET /admin` requires a session cookie, whereas `GET /api/admin/metrics`, `GET /api/patients/search/{query}`, `GET /api/patients/{id}/history`, and `/static/prescriptions/*.pdf` have no authentication checks.
6. **Hardcoded Path in `.env.example`:** `.env.example` specifies `DATABASE_URL=sqlite:///E:/My-Saas-Projects/ai-opd-system/app/database/ai_opd.db`, which differs from the current workspace path (`e:\UIni\ai-opd-system\ai-opd-system`). `app/config.py` handles this cleanly by default using `BASE_DIR` when `.env` is absent.
7. **Potential Double HTML-Escaping:** `sanitize_text()` applies `html.escape()` before saving to the database, and Jinja2 / ReportLab also escape or parse HTML/XML entities, which can render `&amp;` literally if special characters like `&` are entered.
8. **Stubbed Server AI Services:** `vision_service.py` and `voice_service.py` are status-only stubs; `SpeechRecognition` and `pyttsx3` are listed in `app/requirements.txt` but not imported in any Python module.
