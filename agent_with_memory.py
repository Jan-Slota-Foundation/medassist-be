import os
import sqlite3
import json
import time
import uuid
from typing import List, Dict, Any

# Third-party imports
import iris
import pandas as pd
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
# LM Studio Configuration
# Make sure you have loaded a model in LM Studio and started the Local Server
# Recommended Model: Llama-3.1-8B-Instruct or Qwen-2.5-7B-Instruct
LM_STUDIO_BASE_URL = "http://localhost:1234/v1"
LM_STUDIO_API_KEY = "lm-studio" # Not used locally usually, but required by SDK

# IRIS Configuration
IRIS_HOST = "localhost"
IRIS_PORT = 32782
IRIS_NAMESPACE = "DEMO"
IRIS_USER = "_SYSTEM"
IRIS_PASSWORD = "ISCDEMO"
TABLE_NAME = "Hospital.ProcessVectors"

# Embedding Model (Must match the one used to create the DB)
EMBEDDING_MODEL_NAME = 'intfloat/multilingual-e5-large'

# SQLite Configuration
DB_FILE = "chat_memory.sqlite"

# ---------------------------------------------------------
# 1. DATABASE & MEMORY SETUP
# ---------------------------------------------------------
def init_sqlite():
    """Initialize SQLite table for conversation history."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            timestamp REAL
        )
    ''')
    conn.commit()
    conn.close()

def save_message(session_id: str, role: str, content: str):
    """Save a message to SQLite."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "INSERT INTO conversations (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        (session_id, role, content, time.time())
    )
    conn.commit()
    conn.close()

def get_history(session_id: str, limit: int = 10) -> List[Dict[str, str]]:
    """Retrieve recent conversation history."""
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute(
        "SELECT role, content FROM conversations WHERE session_id = ? ORDER BY id DESC LIMIT ?",
        (session_id, limit)
    )
    rows = c.fetchall()
    conn.close()
    # Return in chronological order (oldest first)
    return [{"role": row["role"], "content": row["content"]} for row in rows][::-1]

# ---------------------------------------------------------
# 2. IRIS VECTOR SEARCH TOOL
# ---------------------------------------------------------
class VectorSearchTool:
    def __init__(self):
        print(f"Načítám model pro embedding {EMBEDDING_MODEL_NAME}...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.conn = None
        self.connect_iris()

    def connect_iris(self):
        try:
            self.conn = iris.connect(IRIS_HOST, IRIS_PORT, IRIS_NAMESPACE, IRIS_USER, IRIS_PASSWORD)
            print("Připojeno k IRIS.")
        except Exception as e:
            print(f"Nepodařilo se připojit k IRIS: {e}")

    def search(self, query_text: str, top_k: int = 5) -> str:
        """
        Searches the IRIS vector database for relevant hospital processes.
        """
        if not self.conn:
            self.connect_iris()
            if not self.conn:
                return "Error: Database connection unavailable."

        try:
            # Generate embedding
            # e5 models expect "query: " prefix for retrieval queries
            # Ensure we don't double prefix if the LLM added it
            clean_query = query_text.replace("query: ", "").strip()
            formatted_query = f"query: {clean_query}"
            
            print(f"DEBUG: Embedding query: '{formatted_query}'")
            
            query_vector = self.embedder.encode(formatted_query, normalize_embeddings=True).tolist()
            query_vector_str = str(query_vector)

            cursor = self.conn.cursor()
            
            # SQL query using vector dot product
            search_sql = f"""
            SELECT TOP ? Department, ProcessName, Description, VECTOR_DOT_PRODUCT(ProcessVector, TO_VECTOR(?, DOUBLE)) as Score
            FROM {TABLE_NAME}
            ORDER BY Score DESC
            """
            
            cursor.execute(search_sql, [top_k, query_vector_str])
            results = cursor.fetchall()
            
            if not results:
                return "V databázi nebyla nalezena žádná relevantní oddělení."

            # Format results for the LLM
            formatted_results = []
            print(f"DEBUG: Found {len(results)} results.")
            for row in results:
                dept, process, desc, score = row
                
                # Ensure score is a float (IRIS driver might return it as string)
                try:
                    score = float(score)
                except (ValueError, TypeError):
                    score = 0.0

                print(f"DEBUG: Result: {process} (Dept: {dept}, Score: {score:.4f})")
                
                formatted_results.append(
                    f"Oddělení: {dept}\nProces: {process}\nPopis: {desc}\nSkóre relevance: {score:.4f}\n---"
                )
            
            return "\n".join(formatted_results)

        except Exception as e:
            return f"Chyba při vyhledávání: {e}"

# ---------------------------------------------------------
# 3. AGENT LOGIC
# ---------------------------------------------------------
def run_agent():
    # Initialize
    init_sqlite()
    search_tool = VectorSearchTool()
    
    # Setup OpenAI client for LM Studio
    client = OpenAI(base_url=LM_STUDIO_BASE_URL, api_key=LM_STUDIO_API_KEY)
    
    # Generate a session ID for this run (or let user specify)
    session_id = str(uuid.uuid4())[:8]
    print(f"\nZahajuji chatovací relaci: {session_id}")
    print("Napište 'exit' nebo 'quit' pro ukončení.")

    # System Prompt
    system_prompt = """
    Jsi inteligentní asistent pro navigaci v nemocnici. 
    Tvým cílem je pomoci uživatelům najít správné oddělení nebo kontaktní osobu.
    
    NÁSTROJE:
    Máš přístup k nástroji `search_database`. 
    - VŽDY použij tento nástroj, když se uživatel na něco ptá.
    - Jako dotaz pro vyhledávání použij klíčová slova z dotazu uživatele. Nesnaž se dotaz příliš měnit nebo přeformulovat, databáze je citlivá na přesné termíny.
    
    CHOVÁNÍ:
    1. Neotálej s hledáním. Pokud je dotaz alespoň trochu srozumitelný, IHNED zavolej `search_database`. Neptej se na doplňující otázky, pokud to není nezbytně nutné.
    2. Analyzuj výsledky vyhledávání. 
       - Vyber nejlepší shodu (podle skóre a obsahu).
       - Odpověz uživateli přímo a stručně. Řekni mu, jaké oddělení řeší jeho problém.
       - Pokud je skóre relevance nízké, upozorni uživatele, že si nejsi jistý, ale nabídni nejlepší nalezenou možnost.
       - Pouze pokud výsledky nedávají vůbec žádný smysl, řekni, že to v databázi není.
    3. Pokud první hledání nevrátí dobré výsledky, můžeš zkusit hledat znovu s jinými klíčovými slovy (např. synonyma).
    4. Udržuj konverzační tón v češtině.
    """

    # Initial system message in history? 
    # Usually we send system prompt with every request, but don't store it in user-visible history.
    
    while True:
        try:
            user_input = input("\nUser: ")
            if user_input.lower() in ['exit', 'quit']:
                break

            # 1. Save User Input
            save_message(session_id, "user", user_input)

            # 2. Prepare Messages for LLM
            history = get_history(session_id)
            messages = [{"role": "system", "content": system_prompt}] + history

            # 3. First Call to LLM (Decide to use tool or answer)
            # Note: We are using standard chat completion. 
            # We will instruct the model to output a specific JSON format or just detect intent if it supports function calling.
            # For broad compatibility with local models, we'll use a tool definition if supported, 
            # or a robust prompt if we want to be safe. 
            # Here we assume the model supports OpenAI-style tool calling (Llama 3.1 usually does via LM Studio).
            
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "search_database",
                        "description": "Vyhledat v nemocniční databázi. Použij klíčová slova z dotazu uživatele.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "Dotaz pro vyhledávání."
                                }
                            },
                            "required": ["query"]
                        }
                    }
                }
            ]

            response = client.chat.completions.create(
                model="local-model", # LM Studio ignores this usually, or uses the loaded model
                messages=messages,
                tools=tools,
                tool_choice="auto"
            )

            response_message = response.choices[0].message
            
            # 4. Handle Tool Calls (Loop to allow multiple calls if needed)
            while response_message.tool_calls:
                # The model wants to use a tool
                # Append the model's decision to history (temporary for this turn)
                messages.append(response_message)
                
                tool_calls_results = []
                
                for tool_call in response_message.tool_calls:
                    if tool_call.function.name == "search_database":
                        args = json.loads(tool_call.function.arguments)
                        query = args.get("query")
                        print(f"Agent: (Hledám v databázi: '{query}')...")
                        
                        # Execute Tool
                        tool_result = search_tool.search(query)
                        print(f"DEBUG: Full Tool Output sent to LLM:\n{tool_result}")
                        
                        # Append result to messages
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": tool_result
                        })
                        tool_calls_results.append(tool_result)

                # Call LLM again with the tool results
                response = client.chat.completions.create(
                    model="local-model",
                    messages=messages,
                    tools=tools,
                    tool_choice="auto" 
                )
                response_message = response.choices[0].message
                
                # If the model decides to stop calling tools, break the loop
                if not response_message.tool_calls:
                    bot_reply = response_message.content
                    print(f"Agent: {bot_reply}")
                    save_message(session_id, "assistant", bot_reply)
                    break
            else:
                # No tool call initially, just a direct reply
                if not response_message.tool_calls and "bot_reply" not in locals():
                     bot_reply = response_message.content
                     print(f"Agent: {bot_reply}")
                     save_message(session_id, "assistant", bot_reply)

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    run_agent()
