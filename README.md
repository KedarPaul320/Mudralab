# MudraLab — Indian Sign Language (ISL) Academy

MudraLab is an interactive Indian Sign Language learning web application built with **Python, Django, and TensorFlow (MobileNetV2 transfer learning)**. It includes **48 guided lessons** covering everyday conversational words, the complete **A–Z** manual alphabet, and numbers **1–9**, with real multi-angle photo sequence tutorials, a 35-sign photo explorer, live camera hand-sign recognition, visual quizzes, learning milestones, and community leaderboards.

---

## Project Structure

- `academy/` — Django web application (views, services, templates, static styles & browser scripts, unit tests)
- `isl_web/` — Django project settings, URL routing, and WSGI/ASGI entrypoints
- `src/` — Core curriculum registry (48 ISL signs), multi-dataset Kaggle ingestion, preprocessing, and MobileNetV2 training/inference (`src/modeling/`)
- `ml/` — Optional 126-feature hand-landmark MLP trainer
- `models/` — Saved trained Keras model (`isl_gesture_cnn.keras`) and evaluation metrics (`training_metrics.json`)
- `data/` — Curated multi-angle real photo sequences (`data/external/kaggle_isl/`) and generated tutorial thumbnails (`data/processed/`)
- `scripts/` — Environment and server helper scripts

---

## 1. Clone and Run Locally (Manual Steps)

Requires **Python 3.11 or 3.12**.

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <your-repo-folder>

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1

# 3. Install dependencies from pyproject.toml
pip install --upgrade pip
pip install -e .

# 4. Copy the example environment and Firebase config templates (both local files are gitignored)
cp .env.example .env
cp firebase-applet-config.example.json firebase-applet-config.json

# 5. Initialize the local SQLite database
python manage.py migrate

# 6. Start the development server
python manage.py runserver 0.0.0.0:3000
```

Open **http://localhost:3000** in your browser.

> **Accounts & Firebase Sync:** Learner Google sign-in and Cloud Firestore profiles load from your local `firebase-applet-config.json` (or `FIREBASE_*` variables in `.env`), both excluded from Git. Make sure Google Sign-In, your app domain under Authorized Domains, and the security rules in `firestore.rules` are enabled in your Firebase Console.

---

## 2. Sync Kaggle Datasets & Retrain the MobileNetV2 Model

A pretrained 48-sign MobileNetV2 model and curated multi-angle photos are already included in `models/` and `data/external/kaggle_isl/` so the app works immediately after cloning. To refresh the curated photos or retrain from the full Kaggle datasets:

### Step A — Curate Real Multi-Angle Photos (`prathumarikeri` + `prekshapalva`)

```bash
# Sync prathumarikeri/indian-sign-language-isl (1-9, A-Z)
python -m src.kaggle_isl --samples-per-class 16

# Also download & merge prekshapalva/indian-sign-language for extra signer diversity
python -m src.kaggle_isl --samples-per-class 16 --download-secondary
```

### Step B — Optional: Extract Everyday Word Keyframes from INCLUDE (`daskoushik/include`)

Because the INCLUDE ISL video dataset is several gigabytes, it is kept as an opt-in command:

```bash
python -m src.kaggle_isl --include-words --samples-per-class 16
```

### Step C — Train & Evaluate the MobileNetV2 Transfer-Learning Model

```bash
# Two-stage MobileNetV2 transfer learning (frozen ImageNet warmup + top-block fine-tuning)
python -m src.modeling.train --force-dataset --warmup-epochs 5 --finetune-epochs 6

# Include secondary Kaggle dataset download automatically during training
python -m src.modeling.train --force-dataset --download-secondary
```

Training saves the updated model to `models/isl_gesture_cnn.keras`, evaluation metrics to `models/training_metrics.json`, and accuracy/confusion-matrix charts to `reports/figures/`.

### Reference Kaggle Notebooks (Optional Inspection)

The augmentation and transfer-learning recipe incorporates ideas from these public ISL notebooks. If you have the Kaggle CLI configured, you can pull them into a local scratch directory for reference:

```bash
kaggle kernels pull brsdincer/indian-sign-language-isl-prediction-creation
kaggle kernels pull muhammadfaizan65/indian-sign-language-classification
```

---

## 3. Run Tests & Management Commands

```bash
# Run the full Django & ML test suite
python manage.py test academy

# Optional: Train the 126-feature landmark MLP from collected CSV landmarks
python ml/train.py data/landmarks.csv

# Optional: Send daily practice reminders for inactive learners
python manage.py send_reminders
```