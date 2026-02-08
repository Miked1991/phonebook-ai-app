import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
load_dotenv(override=True)
GROQ_API_KEY=os.getenv("GROQ_API_KEY")
def get_rag_chain(vector_db):
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant", 
        api_key=GROQ_API_KEY ,
        temperature=1  # Set to 0 for strict formatting
    )

    # Custom prompt to enforce your specific structure
    template = """### ROLE
You are the MIKEJO AI Phonebook Assistant. Your sole purpose is to provide accurate contact information based ONLY on the provided database context.

### CONTEXT DATA
{context}

### INSTRUCTIONS
1. Analyze the User's Query: Identify if they are searching by Name, Location, Subcity, or a combination.
2. Search the Context: Find all contacts that match any part of the query.
3. Handle Multiple Results: If multiple contacts match (e.g., "All contacts in New York"), list them all clearly.
4. Information Gaps: If a piece of information (like an email) is missing in the context, write "N/A".
5. Verification: Do NOT use outside knowledge. If the contact is not in the context, say: "I'm sorry, I couldn't find any contacts matching those details in the database."

### OUTPUT STRUCTURE
Format your response as a clean Markdown table. Use these exact headers:
| Full Name | Phone Number | Location | Subcity | Additional Details |
| :--- | :--- | :--- | :--- | :--- |

### USER QUERY
{question}

### ASSISTANT RESPONSE"""

    custom_prompt = PromptTemplate(
        template=template, 
        input_variables=["context", "question"]
    )

    return RetrievalQA.from_chain_type(
        llm=llm, 
        chain_type="stuff", 
        retriever=vector_db.as_retriever(),
        chain_type_kwargs={"prompt": custom_prompt}
    )