Movie Rating Predictor
======================

AI-powered web app that predicts a movie rating from a written review using a Flask backend and an Angular frontend.

Overview
--------

- Backend: Flask API that preprocesses text, extracts features, and predicts a rating using a trained model.
- Frontend: Angular app to input a movie title and review, call the API, and display results and basic statistics.

Tech Stack
----------

- Python 3.11, Flask, pandas, scikit-learn, NLTK (VADER)
- Angular 20, TypeScript, RxJS

Prerequisites
-------------

- Windows PowerShell (or any shell)
- Python 3.11 (already vendored as `backend/venv` in this repo)
- Node.js 18.19+ or 20.11+ and npm 10+

Quick Start
-----------

Open two terminals.

Terminal 1 – Backend (Flask)
----------------------------

```powershell
cd C:\Users\maram\Desktop\movie-rating-predicter\backend
# Activate the project's venv (path may vary). Example:
.\venv\Scripts\Activate.ps1
python app.py
```

- Runs at http://localhost:5000

Terminal 2 – Frontend (Angular)
--------------------------------

```powershell
cd C:\Users\maram\Desktop\movie-rating-predicter\frontend\movie-rating-app
npm install
npm start
```

- Runs at http://localhost:4200

Configuration
-------------

- Frontend API URL is defined in `frontend/movie-rating-app/src/app/app.ts` as `apiUrl = 'http://localhost:5000'`.
- To change for production, create an environment file or replace the value during your CI/build.

API Endpoints
-------------

Base URL: `http://localhost:5000`

- GET `/health`
  - Returns API status.
  - Response:
    ```json
    { "status": "healthy", "message": "Movie Rating Prediction API is running" }
    ```

- POST `/predict`
  - Body:
    ```json
    { "movie": "Inception", "review": "Mind-bending and brilliant." }
    ```
  - Response example:
    ```json
    {
      "movie": "Inception",
      "review": "Mind-bending and brilliant.",
      "predicted_rating": 8.4,
      "sentiment": {
        "label": "positive",
        "compound_score": 0.75,
        "positive": 0.62,
        "negative": 0.05,
        "neutral": 0.33
      },
      "confidence": 0.75,
      "model_used": "ridge_regression"
    }
    ```

- POST `/predict/batch`
  - Body:
    ```json
    { "reviews": [ { "movie": "Movie A", "review": "text" }, { "review": "text 2" } ] }
    ```
  - Response: `{ "results": [...], "total_processed": n, "model_used": "..." }`

- GET `/stats`
  - Returns dataset statistics: counts, averages, and correlations.

Development Notes
-----------------

- Angular zoneless change detection is enabled in `frontend/movie-rating-app/src/app/app.config.ts` via `provideZonelessChangeDetection()`.
  - Because of this, components must manually trigger change detection after async operations.
  - `AppComponent` injects `ChangeDetectorRef` and calls `markForCheck()` and `detectChanges()` after HTTP responses.

Missing model artifacts

- The `models/saved/` and `models/trained/` folders are empty in this repository by default. The backend will fall back to a sentiment-based heuristic if trained model files are not present so you can run and test the API without large model artifacts.

Troubleshooting
---------------

- Frontend shows result only after clicking back into the input:
  - Fixed by manual change detection (already implemented). Ensure you’ve restarted the Angular dev server after pulling changes.

- CORS errors from browser:
  - CORS is enabled in Flask via `flask_cors.CORS(app)`. Make sure the backend is running on `http://localhost:5000`.

- Backend fails to start: “Failed to load models”
  - Ensure trained model files/vectorizers exist where the services expect them. See `backend/app/services/*` and `models/` directories.

- Ports already in use
  - Backend: stop the process using port 5000 or change the port in `backend/app.py`.
  - Frontend: Angular CLI will prompt to use another port (or use `npm start -- --port 4300`).

Project Structure
-----------------

```
backend/
  app.py                 # Flask API entrypoint
  app/services/          # Preprocess, feature extraction, model trainer
frontend/
  movie-rating-app/      # Angular app
data/                    # Raw and processed datasets
models/                  # Saved/trained models
```

Useful Scripts
--------------

- Lint (Python): `backend/venv/Scripts/flake8.exe` (if configured)
- Test (Angular):
  ```powershell
  cd frontend/movie-rating-app
  npm test
  ```

Production Build (Frontend)
---------------------------

```powershell
cd frontend/movie-rating-app
npm run build
```

This produces a production build under `dist/`. Serve with any static site server or integrate behind a reverse proxy with the Flask API.

License
-------

MIT (or specify your license here).


