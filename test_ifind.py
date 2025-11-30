import iris

IRIS_HOST = "localhost"
IRIS_PORT = 32782
IRIS_NAMESPACE = "DEMO"
IRIS_USER = "_SYSTEM"
IRIS_PASSWORD = "ISCDEMO"

try:
    conn = iris.connect(IRIS_HOST, IRIS_PORT, IRIS_NAMESPACE, IRIS_USER, IRIS_PASSWORD)
    cursor = conn.cursor()
    print("Connected.")

    # Get some sample text
    cursor.execute("SELECT TOP 3 Description FROM Hospital.ProcessVectors WHERE Description IS NOT NULL")
    rows = cursor.fetchall()
    print("Sample descriptions:")
    for r in rows:
        print(f"- {r[0][:100]}...")

    # Pick a word from the first description if available
    if rows:
        # Simple split to find a word
        words = rows[0][0].split()
        if len(words) > 3:
            search_term = words[3] # Pick 4th word
            # Clean punctuation
            search_term = ''.join(filter(str.isalnum, search_term))
            
            print(f"\nSearching for '{search_term}' using iFind...")
            
            sql = """
SELECT TOP 5 ID, Description
FROM Hospital.ProcessVectors
WHERE %ID %FIND search_index(ProcessDescIdx, ?)
            """
            
            try:
                cursor.execute(sql, [search_term])
                results = cursor.fetchall()
                print(f"Found {len(results)} results.")
                for row in results:
                    print(f"ID: {row[0]}, Desc: {row[1][:50]}...")
            except Exception as e:
                print(f"Search failed: {e}")

    conn.close()

except Exception as e:
    print(f"Connection failed: {e}")
