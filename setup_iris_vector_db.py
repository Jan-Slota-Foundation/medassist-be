import iris
import pandas as pd
from sentence_transformers import SentenceTransformer
import os
import glob

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
# Connection details for InterSystems IRIS (from your notebook context)
IRIS_HOST = "localhost"
IRIS_PORT = 32782
IRIS_NAMESPACE = "DEMO"
IRIS_USER = "_SYSTEM"
IRIS_PASSWORD = "ISCDEMO"

# Model for Czech language support
# 'intfloat/multilingual-e5-large' is excellent for multilingual retrieval
MODEL_NAME = 'intfloat/multilingual-e5-large' 
VECTOR_DIMENSIONS = 1024 # e5-large is 1024, e5-small is 384. Adjust based on model.

# Path to your CSV files
CSV_FOLDER = r"c:\Users\kapit\dev\hackaton-2025\testParsingTs"


def smart_text_splitter(text, chunk_size=1000, chunk_overlap=200):
    if not text:
        return []
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = min(start + chunk_size, text_len)
        
        # If we are not at the end, try to find a space to break at
        if end < text_len:
            # Look for the last space/punctuation within the chunk to break cleanly
            # Prioritize sentence endings (. ) then newlines then spaces
            break_chars = [". ", "\n", " "]
            found_break = False
            for char in break_chars:
                last_break = text.rfind(char, start, end)
                # If found and it's not too early in the chunk (keep at least 70%)
                if last_break != -1 and last_break > start + chunk_size * 0.7:
                    end = last_break + len(char) # Include the break char
                    found_break = True
                    break
            
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        # Move start forward
        # If we are at the end, break
        if end >= text_len:
            break
            
        # Calculate new start with overlap
        # We want the next chunk to start 'chunk_overlap' characters before the current 'end'
        # But we also want to align with word boundaries if possible
        raw_next_start = max(start + 1, end - chunk_overlap)
        
        # Try to find a space near raw_next_start to align the start of the next chunk
        # We look backwards from raw_next_start
        # Actually, simpler is just to strictly overlap and let the next iteration handle the end-break
        start = raw_next_start

    return chunks

# ---------------------------------------------------------
# 1. CONNECT TO IRIS
# ---------------------------------------------------------
print(f"Connecting to IRIS at {IRIS_HOST}:{IRIS_PORT}...")
conn = iris.connect(IRIS_HOST, IRIS_PORT, IRIS_NAMESPACE, IRIS_USER, IRIS_PASSWORD)
cursor = conn.cursor()
print("Connected.")

# ---------------------------------------------------------
# 2. LOAD AND PREPARE DATA
# ---------------------------------------------------------
print("Loading CSV files...")
all_files = glob.glob(os.path.join(CSV_FOLDER, "*.csv"))
df_list = []

for filename in all_files:
    try:
        # Read CSV - handling potential encoding issues if needed
        df = pd.read_csv(filename)
        
        # Normalize column names to a common schema
        # We want to combine "Název procesu" and "Popis procesu" into one text for embedding
        
        # Helper to find column case-insensitively
        def get_col(df, candidates):
            for c in candidates:
                if c in df.columns: return df[c]
            return pd.Series([""] * len(df))

        # Extract relevant fields
        department = get_col(df, ["oddeleni", "Oddělení", "Útvar/oddělení"])
        process_name = get_col(df, ["proces", "Název procesu", "Proces", "Procesy"])
        
        # Combine description fields
        desc1 = get_col(df, ["popis_procesu", "Popis procesu", "Popis procesu v organizačním řádu OPZ", "Popis"])
        desc2 = get_col(df, ["vazba_na_org_rad", "Popis na základě rozhovoru", "Poznámka k organizačnímu řádu"])
        
        # Clean up descriptions (remove NaNs and empty strings)
        desc1 = desc1.fillna("").astype(str)
        desc2 = desc2.fillna("").astype(str)
        
        # Combine descriptions, adding a separator only if both exist
        description = desc1 + " " + desc2
        description = description.str.strip()
        
        # Create a clean dataframe
        clean_df = pd.DataFrame({
            "Department": department,
            "ProcessName": process_name,
            "Description": description,
            "SourceFile": os.path.basename(filename)
        })
        
        # Create the text to embed: "Process Name: Description"
        # We add Department to the embedding text to improve context
        clean_df["FullText"] = (
            "Oddělení: " + clean_df["Department"].fillna("") + 
            ". Proces: " + clean_df["ProcessName"].fillna("") + 
            ". Popis: " + clean_df["Description"].fillna("")
        )
        
        # Filter out empty rows
        clean_df = clean_df[clean_df["FullText"].str.len() > 15]
        
        df_list.append(clean_df)
        print(f"Loaded {len(clean_df)} rows from {os.path.basename(filename)}")
        
    except Exception as e:
        print(f"Skipping {filename}: {e}")

if not df_list:
    print("No data loaded.")
    exit()

final_df = pd.concat(df_list, ignore_index=True)
print(f"Total records to process: {len(final_df)}")

# ---------------------------------------------------------
# 3. GENERATE EMBEDDINGS
# ---------------------------------------------------------
print(f"Loading model {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME)

print("Chunking text...")

chunked_rows = []

for _, row in final_df.iterrows():
    # Split the Description column
    description_text = str(row["Description"])
    if not description_text.strip():
        continue
        
    chunks = smart_text_splitter(description_text, chunk_size=1000, chunk_overlap=200)
    
    for i, chunk in enumerate(chunks):
        # Reconstruct FullText for embedding to ensure context is preserved in every chunk
        full_text_chunk = (
            "Oddělení: " + str(row["Department"]) + 
            ". Proces: " + str(row["ProcessName"]) + 
            ". Popis: " + chunk
        )
        
        chunked_rows.append({
            "Department": row["Department"],
            "ProcessName": row["ProcessName"],
            "Description": chunk, # We store the chunk as the description
            "SourceFile": row["SourceFile"],
            "FullText": full_text_chunk
        })

import numpy as np

# After you have final_df with columns:
# Department, ProcessName, Description (chunk), SourceFile, Vector (list of floats)
# Create a new DataFrame from chunks
final_df = pd.DataFrame(chunked_rows)
print(f"Created {len(final_df)} chunks from {len(df_list)} files.")

print("Generating embeddings (this may take a while)...")
# e5 models require "query: " or "passage: " prefix usually, but for simple similarity we can skip or use "passage: "
# For e5, it's recommended to use "passage: " for documents.
texts_to_embed = ["passage: " + text for text in final_df["FullText"].tolist()]

embeddings = model.encode(texts_to_embed, normalize_embeddings=True, show_progress_bar=True)
final_df["Vector"] = embeddings.tolist()

# Convert vectors to numpy arrays
final_df["Vector_np"] = final_df["Vector"].apply(lambda v: np.array(v, dtype="float32"))

# Define a key that identifies one process
group_cols = ["Department", "ProcessName", "SourceFile"]

agg_df = (
    final_df
    .groupby(group_cols)
    .agg({
        "Description": lambda chunks: " ".join(chunks),      # full description
        "Vector_np":   lambda vs: np.mean(np.stack(vs), axis=0),
    })
    .reset_index()
)

# Back to list for storage in IRIS
agg_df["Vector"] = agg_df["Vector_np"].apply(lambda v: v.tolist())

# ---------------------------------------------------------
# 4. CREATE TABLE IN IRIS
# ---------------------------------------------------------
TABLE_NAME = "Hospital.ProcessVectors"

print(f"Creating table {TABLE_NAME}...")
create_table_sql = f"""
CREATE TABLE {TABLE_NAME} (
    ID IDENTITY,
    Department VARCHAR(255),
    ProcessName VARCHAR(500),
    Description LONGVARCHAR,
    SourceFile VARCHAR(100),
    ProcessVector VECTOR(DOUBLE, {VECTOR_DIMENSIONS})
)
"""

try:
    cursor.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
    cursor.execute(create_table_sql)
    print("Table created.")
except Exception as e:
    print(f"Error creating table: {e}")
    exit()

# ---------------------------------------------------------
# 5. INSERT DATA
# ---------------------------------------------------------
print("Inserting data...")

insert_query = f"""
INSERT INTO {TABLE_NAME} (Department, ProcessName, Description, SourceFile, ProcessVector)
VALUES (?, ?, ?, ?, TO_VECTOR(?, DOUBLE))
"""

# Prepare data for executemany
# Note: Vector must be converted to string for IRIS driver
rows_to_insert = []
for _, row in agg_df.iterrows():
    rows_to_insert.append([
        str(row["Department"]),
        str(row["ProcessName"]),
        str(row["Description"]),
        str(row["SourceFile"]),
        str(row["Vector"]) # Convert list to string representation of vector
    ])

try:
    cursor.executemany(insert_query, rows_to_insert)
    conn.commit()
    print("Data insertion complete.")
except Exception as e:
    print(f"Error inserting data: {e}")

# ---------------------------------------------------------
# 6. TEST SEARCH
# ---------------------------------------------------------
print("\nTesting Search: 'Who handles IT security?' (Kdo řeší bezpečnost IT?)")
test_query = "query: Kdo řeší bezpečnost IT?" # e5 query prefix
query_vector = model.encode(test_query, normalize_embeddings=True).tolist()
query_vector_str = str(query_vector)

search_sql = f"""
SELECT TOP 3 Department, ProcessName, Description, SourceFile 
FROM {TABLE_NAME}
ORDER BY VECTOR_DOT_PRODUCT(ProcessVector, TO_VECTOR(?, DOUBLE)) DESC
"""

cursor.execute(search_sql, [query_vector_str])
results = cursor.fetchall()

for row in results:
    print(f"\nDept: {row[0]}\nProcess: {row[1]}\nDesc: {row[2][:100]}...")

conn.close()
