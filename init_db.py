import sqlite3
import pandas as pd

# 1. Load your existing CSV data
df = pd.read_csv('adult.csv')

# Clean column names (removes extra spaces)
df.columns = df.columns.str.strip()

# 2. Connect to SQLite (This automatically creates 'project.db' if it doesn't exist)
conn = sqlite3.connect('project.db')

# 3. NORMALIZATION: Create a separate table for 'workclass'
# This satisfies the requirement for a "normalized database schema"
workclass_df = pd.DataFrame(df['workclass'].unique(), columns=['workclass_name'])
workclass_df.to_sql('workclass_lookup', conn, if_exists='replace', index_label='workclass_id')

# 4. Create the Main Table
# We replace the text 'workclass' with the ID from the lookup table
df_normalized = df.merge(workclass_df.reset_index(), left_on='workclass', right_on='workclass_name')
df_normalized = df_normalized.drop(columns=['workclass', 'workclass_name']).rename(columns={'index': 'workclass_id'})

# 5. Save the main data to the database
df_normalized.to_sql('census_data', conn, if_exists='replace', index=False)

conn.close()
print("Successfully created project.db and normalized tables!")