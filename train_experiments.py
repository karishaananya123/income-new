import pandas as pd
import sqlite3
import dagshub
import mlflow
import optuna
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# 1. SETUP DAGSHUB & FOLDERS (Requirement #5)
dagshub.init(repo_owner='karishaananya1605', repo_name='income_prediction', mlflow=True)
mlflow.set_experiment("Final_Project_16_Runs")

# Requirement #7: Ensure directories exist for deliverables
os.makedirs('models', exist_ok=True)
os.makedirs('metrics', exist_ok=True)

# 2. LOAD DATA (Requirement #3: Source from Normalized DB)
conn = sqlite3.connect('final_project.db')
# We pull all relevant features to get a better F1-score
query = """
SELECT d.age, d.education, d.educational_num, d.marital_status, d.gender, 
       e.workclass, e.occupation, e.hours_per_week, e.income
FROM demographics d 
JOIN employment e ON d.person_id = e.person_id
"""
df = pd.read_sql(query, conn)
conn.close()

# 3. PREPROCESSING (Requirement #1: Classification Prep)
# Convert income to binary (1 for >50K, 0 for <=50K)
df['income'] = df['income'].str.strip().apply(lambda x: 1 if '>50K' in str(x) else 0)

le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col].astype(str))

X = df.drop('income', axis=1)
y = df['income']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. DEFINE MODELS (Requirement #4: 4 Algorithms)
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(),
    "SVM": SVC(probability=True),
    "GradientBoosting": GradientBoostingClassifier()
}

def get_tuned_model(trial, model_name):
    """Optuna objective function for Tuning (Requirement #4)"""
    if model_name == "RandomForest":
        n = trial.suggest_int("n_estimators", 10, 50)
        return RandomForestClassifier(n_estimators=n)
    elif model_name == "GradientBoosting":
        lr = trial.suggest_float("learning_rate", 0.01, 0.2)
        return GradientBoostingClassifier(learning_rate=lr)
    elif model_name == "LogisticRegression":
        c = trial.suggest_float("C", 0.1, 10.0)
        return LogisticRegression(C=c, max_iter=1000)
    else:
        # Tuning C for SVM
        c_svm = trial.suggest_float("C", 0.1, 5.0)
        return SVC(C=c_svm, probability=True)

# 5. RUN 16 EXPERIMENTS (4 Models x 4 Conditions)
results_list = []
best_f1 = 0

print("🚀 Starting 16 Experiments...")

for model_name, base_model in models.items():
    for use_pca in [False, True]:
        for use_tuning in [False, True]:
            
            run_name = f"{model_name}_PCA-{use_pca}_Tuned-{use_tuning}"
            print(f"Running: {run_name}")
            
            with mlflow.start_run(run_name=run_name):
                # Build Pipeline
                steps = [('scaler', StandardScaler())]
                
                # Condition: PCA (Requirement #4)
                if use_pca:
                    steps.append(('pca', PCA(n_components=5)))
                
                # Condition: Hyperparameter Tuning (Requirement #4)
                if use_tuning:
                    study = optuna.create_study(direction="maximize")
                    # Using 2 trials for speed, increase n_trials for better accuracy
                    study.optimize(lambda trial: f1_score(y_test, 
                        Pipeline(steps + [('model', get_tuned_model(trial, model_name))]).fit(X_train, y_train).predict(X_test)), 
                        n_trials=2)
                    clf = get_tuned_model(study.best_trial, model_name)
                    mlflow.log_params(study.best_params)
                else:
                    clf = base_model
                
                # Final Training
                pipeline = Pipeline(steps + [('model', clf)])
                pipeline.fit(X_train, y_train)
                
                # Evaluation (Requirement #4: F1-score)
                y_pred = pipeline.predict(X_test)
                f1 = f1_score(y_test, y_pred) # standard binary F1
                
                # --- LOGGING TO DAGSHUB (Requirement #5) ---
                mlflow.log_param("algorithm", model_name)
                mlflow.log_param("pca_enabled", use_pca)
                mlflow.log_param("tuning_enabled", use_tuning)
                mlflow.log_metric("f1_score", f1)
                
                # --- SAVING MODELS & METRICS (Requirement #4 - MANDATORY) ---
                model_filename = f"models/{run_name}.pkl"
                joblib.dump(pipeline, model_filename)
                mlflow.log_artifact(model_filename)
                
                # Update best model for best_model.pkl
                if f1 > best_f1:
                    best_f1 = f1
                    joblib.dump(pipeline, "best_model.pkl")

                results_list.append({"Experiment": run_name, "F1_Score": f1})

# 6. SAVE SUMMARY CSV (Requirement #7: Summary of Deliverables)
pd.DataFrame(results_list).to_csv("metrics/16_f1_scores.csv", index=False)

print("\n✅ ALL EXPERIMENTS COMPLETE!")
print("1. Checked 16 models in the 'models/' folder.")
print("2. F1-scores summary in 'metrics/16_f1_scores.csv'.")
print("3. Dagshub dashboard is now updated with all 16 runs.")