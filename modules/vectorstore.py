from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def create_vector_store(chunks):
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2") 
    
    vector_db=Chroma(
        collection_name="batchcontacts",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
        
    )
    def batch_insert_document(vector_db,documents,batch_size=50):
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            vector_db.add_documents(documents=batch)
            print(f"Inserted batch {i//batch_size + 1} with {len(batch)} documents.")
    
    batch_insert_document(vector_db, chunks)
    return vector_db

