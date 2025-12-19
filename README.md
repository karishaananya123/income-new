# Income Prediction System (EAS 503 Final Project)

## Project Overview
This project is a full-stack Machine Learning application that predicts whether an individual earns more than $50K/year based on census data. It satisfies the requirement of a classification problem using the Adult Census dataset.

## Architecture
The project follows a microservice architecture orchestrated by Docker Compose:
1.  **Data Pipeline:** Normalizes raw CSV data into a SQLite database.
2.  **Model Training:** Runs 16 experiments (4 models x PCA/No-PCA x Tuned/Untuned) tracked via DagsHub/MLflow.
3.  **Backend (API):** A FastAPI service that serves the best performing model.
4.  **Frontend (App):** A Streamlit user interface that communicates with the API.

## How to Run
Prerequisites: Docker Desktop installed.

1.  Clone the repository.
2.  Run the orchestration command:
    ```bash
    docker-compose up --build
    ```
3.  Access the App at `http://localhost:8501`.

## Experiment Tracking
All 16 experiments and their F1-scores are logged on DagsHub:
[https://dagshub.com/karishaananya1605/income_prediction]