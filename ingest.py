import os
from modules.ingestion import load_and_split_contacts
from modules.vectorstore import create_vector_store
from dotenv import load_dotenv

load_dotenv()

def run_ingestion():
     # Path to your phone book
    print(f"--- Starting Ingestion for ---")
    
    # 1. Split into chunks
    chunks = load_and_split_contacts()
    print(f"Created {len(chunks)} chunks.")
    
    # 2. Vectorize and persist to disk
    # We pass a persist_directory so it saves to a folder
    create_vector_store(chunks)
    print("--- Success: Vector Database saved to ./chroma_db ---")

if __name__ == "__main__":
    run_ingestion()