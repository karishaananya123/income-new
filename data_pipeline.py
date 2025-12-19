import csv
import sqlite3
import pandas as pd
from sklearn.preprocessing import LabelEncoder

def initialize_database():
    """Reads Kaggle adult.csv and populates a normalized SQLite database."""
    conn = sqlite3.connect('final_project.db')
    cursor = conn.cursor()

    cursor.execute('DROP TABLE IF EXISTS employment')
    cursor.execute('DROP TABLE IF EXISTS demographics')

    # Step 3: Normalized Database Schema
    cursor.execute('''
        CREATE TABLE demographics (
            person_id INTEGER PRIMARY KEY,
            age INTEGER,
            education TEXT,
            educational_num INTEGER,
            marital_status TEXT,
            relationship TEXT,
            race TEXT,
            gender TEXT,
            native_country TEXT
        )
    ''')

    cursor.execute('''
        CREATE TABLE employment (
            emp_id INTEGER PRIMARY KEY,
            person_id INTEGER,
            workclass TEXT,
            occupation TEXT,
            capital_gain INTEGER,
            capital_loss INTEGER,
            hours_per_week INTEGER,
            income TEXT,
            FOREIGN KEY(person_id) REFERENCES demographics(person_id)
        )
    ''')

    print("Cleaning data and populating normalized database...")
    with open('adult.csv', 'r', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        
        person_id = 1
        for row in reader:
            # Data Cleaning: Skip rows with '?'
            if '?' in row.values(): 
                continue

            try:
                # FIXED: Using 'educational-num' and 'gender' to match your Excel
                cursor.execute('INSERT INTO demographics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', 
                               (person_id, int(row['age']), row['education'], int(row['educational-num']),
                                row['marital-status'], row['relationship'], row['race'], row['gender'], row['native-country']))
                
                cursor.execute('INSERT INTO employment (person_id, workclass, occupation, capital_gain, capital_loss, hours_per_week, income) VALUES (?, ?, ?, ?, ?, ?, ?)', 
                               (person_id, row['workclass'], row['occupation'], int(row['capital-gain']), 
                                int(row['capital-loss']), int(row['hours-per-week']), row['income']))
                person_id += 1
            except KeyError as e:
                print(f"Error: Could not find column {e}. Check if your CSV headers match exactly.")
                return

    conn.commit()
    conn.close()
    print(f"✅ Success! Database final_project.db created with {person_id} records.")

def get_data_for_training():
    conn = sqlite3.connect('final_project.db')
    query = "SELECT d.*, e.workclass, e.occupation, e.hours_per_week, e.income FROM demographics d JOIN employment e ON d.person_id = e.person_id"
    df = pd.read_sql(query, conn)
    conn.close()

    # Preprocessing
    df['income'] = df['income'].str.strip().apply(lambda x: 1 if '>50K' in str(x) else 0)
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = le.fit_transform(df[col])
    
    X = df.drop(['income', 'person_id'], axis=1)
    y = df['income']
    return X, y

if __name__ == "__main__":
    initialize_database()