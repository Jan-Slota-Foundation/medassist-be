import json
from typing import List, Dict
import iris
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer
import os
import glob
import numpy as np
import vertexai
from vertexai.generative_models import GenerativeModel

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
IRIS_HOST = "localhost"
IRIS_PORT = 32782
IRIS_NAMESPACE = "DEMO"
IRIS_USER = "_SYSTEM"
IRIS_PASSWORD = "ISCDEMO"

# SentenceTransformer model
MODEL_NAME = "intfloat/multilingual-e5-large"
VECTOR_DIMENSIONS = 1024  # e5-large is 1024, e5-small is 384.

# Path to your CSV files
CSV_FOLDER = r"c:\Users\kapit\dev\hackaton-2025\testParsingTs"

# Vertex AI Configuration
GCP_PROJECT_ID = "cohesive-bolt-479620-n8"  # Required
GCP_LOCATION = os.getenv("GCP_LOCATION", "us-central1")

# Control whether to call LLM at all
GENERATE_SYNONYMS = True

# Batching to keep token usage under control
SYNONYM_BATCH_SIZE = 40  # number of terms per LLM call

# Collected candidate terms (from all CSVs)
candidate_terms = set()  # type: set[str]
# Final in-memory synonym map: {term: [syn1, syn2, ...]}
term_to_syns: Dict[str, List[str]] = {}


# ---------------------------------------------------------
# SYNONYM HELPERS
# ---------------------------------------------------------
def ensure_synonym_table(cursor) -> None:
    """
    Create Hospital.Synonyms table if it doesn't exist.
    We do NOT drop it each run – synonyms persist across runs.
    """
    create_sql = """
    CREATE TABLE Hospital.Synonyms (
        ID IDENTITY,
        Term VARCHAR(200),
        Synonym VARCHAR(200),
        Source VARCHAR(50),
        CreatedAt TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """
    try:
        cursor.execute(create_sql)
        print("Created table Hospital.Synonyms.")
    except Exception as e:
        # likely "table already exists"
        print(f"Synonym table creation skipped/failed (probably exists): {e}")


def call_synonym_agent(terms: List[str]) -> Dict[str, List[str]]:
    """
    Call Vertex AI (Gemini) to generate synonyms for a batch of terms.
    """
    if not terms:
        return {}

    if not GCP_PROJECT_ID:
        print("Warning: GCP_PROJECT_ID not set. Skipping synonym generation.")
        return {}

    try:
        vertexai.init(project=GCP_PROJECT_ID, location=GCP_LOCATION)
        model = GenerativeModel("gemini-2.5-flash")

        prompt = f"""
        Jsi expert na nemocniční procesy a IT. Vygeneruj synonyma pro následující termíny v češtině.
        Vstupní termíny: {json.dumps(terms, ensure_ascii=False)}
        
        Vrať POUZE validní JSON objekt, kde klíčem je vstupní termín a hodnotou je seznam synonym (list stringů).
        Příklad formátu:
        {{
          "termín1": ["synonymum1", "synonymum2"],
          "termín2": ["synonymumA"]
        }}
        """

        response = model.generate_content(prompt)
        response_text = response.text
        
        # Robust JSON parsing
        try:
            # 1. Extract from markdown
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
                
            response_text = response_text.strip()
            
            # 2. Handle escaped JSON string (e.g. "{\"a\":1}")
            if response_text.startswith('"') and response_text.endswith('"'):
                try:
                    response_text = json.loads(response_text)
                except:
                    pass

            # 3. Find JSON boundaries
            start = response_text.find('{')
            end = response_text.rfind('}')
            if start != -1 and end != -1:
                response_text = response_text[start:end+1]

            data = json.loads(response_text)
        except Exception as e:
            print(f"JSON parsing failed. Raw text: {response.text[:200]}... Error: {e}")
            return {}

        # Validate/Normalize
        result: Dict[str, List[str]] = {}
        for term, syns in data.items():
            if isinstance(syns, list):
                result[term] = [str(s).strip() for s in syns if str(s).strip()]
            elif isinstance(syns, str):
                result[term] = [syns.strip()]
        return result

    except Exception as e:
        print(f"Error calling Vertex AI: {e}")
        return {}


def load_synonyms_from_db(cursor) -> Dict[str, List[str]]:
    """
    Load all synonyms from Hospital.Synonyms into a Python dict.
    {term: [syn1, syn2, ...]}
    """
    cursor.execute(
        "SELECT Term, Synonym "
        "FROM Hospital.Synonyms "
        "WHERE Synonym IS NOT NULL"
    )
    term_to_syns_local: Dict[str, List[str]] = {}
    for term, syn in cursor.fetchall():
        if term is None or syn is None:
            continue
        term = term.strip()
        syn = syn.strip()
        if not term or not syn:
            continue
        term_to_syns_local.setdefault(term, []).append(syn)
    return term_to_syns_local


def expand_text_with_term_synonyms(
    text: str,
    main_dept: str,
    dept: str,
    process_name: str,
    term_to_syns: Dict[str, List[str]],
) -> str:
    """
    Append synonyms for main_dept / dept / process_name to text.

    We don't scan the whole description (too long); we just use
    synonyms linked to these 3 shorter fields.
    """
    extra_terms: List[str] = []

    for term in [main_dept, dept, process_name]:
        t = (term or "").strip()
        if not t:
            continue
        syns = term_to_syns.get(t)
        if syns:
            extra_terms.extend(syns)

    # remove duplicates, keep order
    extra_terms = list(dict.fromkeys(extra_terms))

    if not extra_terms:
        return text

    return text + " (synonyma: " + ", ".join(extra_terms) + ")"


# ---------------------------------------------------------
# TEXT CHUNKING
# ---------------------------------------------------------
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
            break_chars = [". ", "\n", " "]
            for char in break_chars:
                last_break = text.rfind(char, start, end)
                # Keep at least 70% of the chunk
                if last_break != -1 and last_break > start + chunk_size * 0.7:
                    end = last_break + len(char)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        # Overlap
        raw_next_start = max(start + 1, end - chunk_overlap)
        start = raw_next_start

    return chunks


# ---------------------------------------------------------
# 1. CONNECT TO IRIS
# ---------------------------------------------------------
print(f"Connecting to IRIS at {IRIS_HOST}:{IRIS_PORT}...")
conn = iris.connect(IRIS_HOST, IRIS_PORT, IRIS_NAMESPACE, IRIS_USER, IRIS_PASSWORD)
cursor = conn.cursor()
print("Connected.")

ensure_synonym_table(cursor)

# ---------------------------------------------------------
# 2. LOAD AND PREPARE DATA
# ---------------------------------------------------------
print(f"Loading CSV files from: {CSV_FOLDER}")
all_files = glob.glob(os.path.join(CSV_FOLDER, "*.csv"))
print(f"Found {len(all_files)} CSV files.")
df_list = []

for filename in all_files:
    print(f"\n=== Processing file: {filename} ===")
    try:
        df = pd.read_csv(filename)
        print(f"  Raw rows: {len(df)}")

        # Helper to find column case-insensitively (by names)
        def get_col(df_local, candidates):
            for c in candidates:
                if c in df_local.columns:
                    return df_local[c]
            return pd.Series([""] * len(df_local))

        # Extract relevant fields
        department = get_col(
            df,
            [
                "oddeleni",
                "Oddělení",
                "Oddělení spisové služby",
                "Sekretariát OPZ",
                "Personální oddělení",
            ],
        )
        raw_department = get_col(df, ["oddeleni", "Oddělení", "Útvar/oddělení"])

        # Determine main department for this file: first non-empty value
        main_department = ""
        for val in raw_department:
            s = str(val).strip()
            if s:
                main_department = s
                break

        main_department_series = pd.Series([main_department] * len(df))

        department = raw_department

        process_name = get_col(
            df, ["proces", "Název procesu", "Proces", "Procesy"]
        )

        # Combine description fields
        desc1 = get_col(
            df,
            [
                "popis_procesu",
                "Popis procesu",
                "Popis procesu v organizačním řádu OPZ",
                "Popis",
            ],
        )
        desc2 = get_col(
            df,
            [
                "vazba_na_org_rad",
                "Popis na základě rozhovoru",
                "Poznámka k organizačnímu řádu",
            ],
        )

        desc1 = desc1.fillna("").astype(str)
        desc2 = desc2.fillna("").astype(str)
        description = (desc1 + " " + desc2).str.strip()

        clean_df = pd.DataFrame(
            {
                "MainDepartment": main_department_series,
                "Department": department,
                "ProcessName": process_name,
                "Description": description,
                "SourceFile": os.path.basename(filename),
            }
        )

        clean_df["FullText"] = (
            "Hlavní útvar: " + clean_df["MainDepartment"].fillna("")
            + ". Oddělení: " + clean_df["Department"].fillna("")
            + ". Proces: " + clean_df["ProcessName"].fillna("")
            + ". Popis: " + clean_df["Description"].fillna("")
        )

        # Filter out empty rows
        clean_df = clean_df[clean_df["FullText"].str.len() > 15]

        # Collect candidate terms (unique, relatively short)
        for val in clean_df["MainDepartment"].dropna().unique():
            t = str(val).strip()
            if 1 < len(t) <= 150:
                candidate_terms.add(t)

        for val in clean_df["Department"].dropna().unique():
            t = str(val).strip()
            if 1 < len(t) <= 150:
                candidate_terms.add(t)

        for val in clean_df["ProcessName"].dropna().unique():
            t = str(val).strip()
            if 1 < len(t) <= 180:
                candidate_terms.add(t)

        df_list.append(clean_df)
        print(
            f"  Clean rows after filtering: {len(clean_df)}; "
            f"df_list length: {len(df_list)}"
        )

    except Exception as e:
        print(f"  ERROR, skipping {filename}: {e}")

# After processing all files
if not df_list:
    print("No data loaded (df_list is empty). Check CSV parsing / errors above.")
    conn.close()
    raise SystemExit(1)

final_df = pd.concat(df_list, ignore_index=True)
print(f"\nTotal records to process: {len(final_df)}")
print(f"Total distinct candidate terms: {len(candidate_terms)}")

# ---------------------------------------------------------
# 2b. GENERATE / LOAD SYNONYMS (ONE-TIME PER RUN)
# ---------------------------------------------------------
if GENERATE_SYNONYMS and candidate_terms:
    print(f"\nCollecting synonyms for {len(candidate_terms)} terms via LLM...")

    existing_syns = load_synonyms_from_db(cursor)
    existing_terms = set(existing_syns.keys())

    new_terms = sorted(t for t in candidate_terms if t not in existing_terms)
    print(f"  Terms already in DB: {len(existing_terms)}")
    print(f"  New terms to ask LLM for: {len(new_terms)}")

    all_synonyms: Dict[str, List[str]] = dict(existing_syns)  # start with DB

    for i in range(0, len(new_terms), SYNONYM_BATCH_SIZE):
        batch = new_terms[i : i + SYNONYM_BATCH_SIZE]
        print(
            f"  -> LLM synonyms batch {i // SYNONYM_BATCH_SIZE + 1} "
            f"({len(batch)} terms)"
        )

        try:
            batch_syns = call_synonym_agent(batch)
        except Exception as e:
            print(f"    ERROR calling synonym agent: {e}")
            continue

        insert_rows = []
        for term, syns in batch_syns.items():
            if not syns:
                continue
            all_synonyms.setdefault(term, [])
            for s in syns:
                all_synonyms[term].append(s)
                insert_rows.append([term, s, "LLM"])

        if insert_rows:
            cursor.executemany(
                "INSERT INTO Hospital.Synonyms (Term, Synonym, Source) "
                "VALUES (?, ?, ?)",
                insert_rows,
            )
            conn.commit()
            print(f"    Stored {len(insert_rows)} synonyms in IRIS.")

    term_to_syns = all_synonyms
    print(f"Total terms with synonyms in memory: {len(term_to_syns)}")

else:
    term_to_syns = load_synonyms_from_db(cursor)
    print(
        f"Skipping LLM synonym generation; loaded "
        f"{len(term_to_syns)} terms from DB."
    )

# ---------------------------------------------------------
# 3. GENERATE EMBEDDINGS
# ---------------------------------------------------------
print(f"\nLoading model {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME)

print("Chunking text...")

chunked_rows = []

for _, row in final_df.iterrows():
    description_text = str(row["Description"])
    if not description_text.strip():
        continue

    chunks = smart_text_splitter(
        description_text, chunk_size=1000, chunk_overlap=200
    )

    for i, chunk in enumerate(chunks):
        full_text_chunk = (
            "Hlavní útvar: " + str(row["MainDepartment"])
            + ". Oddělení: " + str(row["Department"])
            + ". Proces: " + str(row["ProcessName"])
            + ". Popis: " + chunk
        )

        # Expand with synonyms for the 3 short fields
        full_text_chunk = expand_text_with_term_synonyms(
            full_text_chunk,
            main_dept=str(row["MainDepartment"]),
            dept=str(row["Department"]),
            process_name=str(row["ProcessName"]),
            term_to_syns=term_to_syns,
        )

        chunked_rows.append(
            {
                "MainDepartment": row["MainDepartment"],
                "Department": row["Department"],
                "ProcessName": row["ProcessName"],
                "Description": chunk,  # store raw chunk
                "SourceFile": row["SourceFile"],
                "FullText": full_text_chunk,
            }
        )

# Create a new DataFrame from chunks
final_df = pd.DataFrame(chunked_rows)
print(f"Created {len(final_df)} chunks from {len(df_list)} files.")

print("Generating embeddings (this may take a while)...")

texts_to_embed = [
    "passage: " + text for text in final_df["FullText"].tolist()
]

embeddings = model.encode(
    texts_to_embed, normalize_embeddings=True, show_progress_bar=True
)
final_df["Vector"] = embeddings.tolist()

# Convert vectors to numpy arrays
final_df["Vector_np"] = final_df["Vector"].apply(
    lambda v: np.array(v, dtype="float32")
)

# Define a key that identifies one process
group_cols = ["MainDepartment", "Department", "ProcessName", "SourceFile"]

agg_df = (
    final_df.groupby(group_cols)
    .agg(
        {
            "Description": lambda chunks: " ".join(chunks),
            "Vector_np": lambda vs: np.mean(np.stack(vs), axis=0),
        }
    )
    .reset_index()
)

agg_df["Vector"] = agg_df["Vector_np"].apply(lambda v: v.tolist())

# ---------------------------------------------------------
# 4. CREATE TABLE IN IRIS – PROCESS VECTORS
# ---------------------------------------------------------
TABLE_NAME = "Hospital.ProcessVectors"

print(f"\nCreating table {TABLE_NAME}...")
create_table_sql = f"""
CREATE TABLE {TABLE_NAME} (
    ID IDENTITY,
    MainDepartment VARCHAR(255),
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

    # iFind index on Description
    cursor.execute(
        f"""
        CREATE INDEX ProcessDescIdx
        ON {TABLE_NAME}(Description)
        AS %iFind.Index.Basic
        """
    )
    print(
        "Created iFind index ProcessDescIdx "
        "on Hospital.ProcessVectors.Description"
    )

    conn.commit()
except Exception as e:
    print(f"Error creating table or index: {e}")
    conn.close()
    raise SystemExit(1)

# ---------------------------------------------------------
# 5. INSERT DATA INTO PROCESS VECTORS
# ---------------------------------------------------------
print("Inserting data into Hospital.ProcessVectors...")

insert_query = f"""
INSERT INTO {TABLE_NAME} (
    MainDepartment,
    Department,
    ProcessName,
    Description,
    SourceFile,
    ProcessVector
)
VALUES (?, ?, ?, ?, ?, TO_VECTOR(?, DOUBLE))
"""

rows_to_insert = []
for _, row in agg_df.iterrows():
    rows_to_insert.append(
        [
            str(row["MainDepartment"]),
            str(row["Department"]),
            str(row["ProcessName"]),
            str(row["Description"]),
            str(row["SourceFile"]),
            str(row["Vector"]),
        ]
    )

try:
    cursor.executemany(insert_query, rows_to_insert)
    conn.commit()
    print("Data insertion into ProcessVectors complete.")
except Exception as e:
    print(f"Error inserting data into ProcessVectors: {e}")

# ---------------------------------------------------------
# 6. CREATE MAIN-DEPARTMENT VECTORS
# ---------------------------------------------------------
MAIN_DEPT_TABLE = "Hospital.MainDeptVectors"

print(f"\nCreating table {MAIN_DEPT_TABLE}...")
create_main_table_sql = f"""
CREATE TABLE {MAIN_DEPT_TABLE} (
    ID IDENTITY,
    MainDepartment VARCHAR(255),
    Description LONGVARCHAR,
    DeptVector VECTOR(DOUBLE, {VECTOR_DIMENSIONS})
)
"""

try:
    cursor.execute(f"DROP TABLE IF EXISTS {MAIN_DEPT_TABLE}")
    cursor.execute(create_main_table_sql)
    print("MainDept table created.")

    # iFind index on Description
    cursor.execute(
        f"""
        CREATE INDEX MainDeptDescIdx
        ON {MAIN_DEPT_TABLE}(Description)
        AS %iFind.Index.Basic
        """
    )
    print(
        "Created iFind index MainDeptDescIdx "
        "on Hospital.MainDeptVectors.Description"
    )

    conn.commit()
except Exception as e:
    print(f"Error creating main-dept table or index: {e}")
    conn.close()
    raise SystemExit(1)

print("Aggregating main-department vectors...")

main_agg = (
    agg_df.groupby("MainDepartment")
    .agg(
        {
            "Department": lambda depts: ", ".join(
                sorted(
                    set(
                        [
                            str(d)
                            for d in depts
                            if str(d).strip()
                        ]
                    )
                )
            ),
            "Description": lambda descs: " ".join(descs),
            "Vector_np": lambda vs: np.mean(np.stack(vs), axis=0),
        }
    )
    .reset_index()
)

main_agg["Description"] = (
    "Sub-departments: " + main_agg["Department"] + ". " + main_agg["Description"]
)
main_agg["Vector"] = main_agg["Vector_np"].apply(lambda v: v.tolist())

insert_main = f"""
INSERT INTO {MAIN_DEPT_TABLE} (
    MainDepartment,
    Description,
    DeptVector
)
VALUES (?, ?, TO_VECTOR(?, DOUBLE))
"""

rows_main = []
for _, row in main_agg.iterrows():
    rows_main.append(
        [
            str(row["MainDepartment"]),
            str(row["Description"]),
            str(row["Vector"]),
        ]
    )

try:
    cursor.executemany(insert_main, rows_main)
    conn.commit()
    print("Main-department vectors inserted.")
except Exception as e:
    print(f"Error inserting main-dept data: {e}")

conn.close()
print("\nETL + synonym + vector setup completed.")