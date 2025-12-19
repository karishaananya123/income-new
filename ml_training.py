import sqlite3
import pandas as pd
import dagshub
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# --- 1. SETUP DAGSHUB & MLFLOW ---
# This connects your code to your online DagsHub account automatically.
print("Connecting to DagsHub...")
dagshub.init(repo_owner='karishaananya1605', repo_name='income_prediction', mlflow=True)

# --- 2. LOAD DATA FROM DATABASE ---
print("Loading data from database...")
conn = sqlite3.connect('final_project.db')

# We use SQL JOIN (Requirement #4) to combine the two tables
query = """
SELECT p.age, p.education, p.gender, e.workclass, e.hours_per_week, e.income
FROM people p
JOIN employment e ON p.person_id = e.person_id
"""
df = pd.read_sql(query, conn)
conn.close()

# --- 3. PREPROCESSING ---
# Convert text columns (Male/Female, etc.) into numbers (0/1)
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

# Split into Features (X) and Target (y)
X = df.drop('income', axis=1)
y = df['income']

# Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 4. TRAIN MODEL & LOG TO DAGSHUB ---
print("Starting training and logging to DagsHub...")
mlflow.set_experiment("Income Prediction")

with mlflow.start_run():
    # Define parameters
    n_estimators = 50
    
    # Log Parameters (Requirement #6)
    mlflow.log_param("n_estimators", n_estimators)
    
    # Train the Model (Requirement #5)
    model = RandomForestClassifier(n_estimators=n_estimators)
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    # Log Metrics
    mlflow.log_metric("accuracy", accuracy)
    
    # Save the model to DagsHub
    mlflow.sklearn.log_model(model, "random_forest_model")
    
    print(f"\nSUCCESS! Model trained.")
    print(f"Accuracy: {accuracy:.2f}")
    print("Experiment logged to DagsHub successfully!")