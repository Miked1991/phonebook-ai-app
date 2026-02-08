# import streamlit as st
# from langchain_chroma import Chroma
# from langchain_huggingface import HuggingFaceEmbeddings
# from modules.brain import get_rag_chain
# import os
# from dotenv import load_dotenv
# load_dotenv()

# st.title("📇 MIKEJO AI Assistant")

# # Load the existing database from the local folder
# @st.cache_resource
# def load_stored_db():
#     embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
#     return Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# if os.path.exists("./chroma_db"):
#     vdb = load_stored_db()
    
#     if prompt := st.chat_input("Search contacts..."):
#         with st.chat_message("user"):
#             st.markdown(prompt)
#         chain = get_rag_chain(vdb)
#         response = chain.invoke(prompt)
        
#         with st.chat_message("assistant"):
#             st.markdown(response["result"])
# else:
#     st.error("Database not found! Please run 'python ingest.py' first.")  

import streamlit as st
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from modules.brain import get_rag_chain
import os
import uuid
from dotenv import load_dotenv

# --- 1. INITIAL SETUP ---
load_dotenv()
st.set_page_config(page_title="MIKEJO AI", page_icon="📇", layout="wide")

# White Background Theme with High-Contrast Text
st.markdown("""
    <style>
    /* Main App Background */
    .stApp { 
        background-color: #FFFFFF; 
        color: #1E1E1E; 
    }
    
    /* Sidebar Background */
    [data-testid="stSidebar"] { 
        background-color: #F0F2F6; 
        border-right: 1px solid #E0E0E0; 
    }
    
    /* Text colors for standard elements */
    h1, h2, h3, p, span, label {
        color: #1E1E1E !important;
    }

    /* Chat Message Bubbles */
    .stChatMessage { 
        background-color: #F8F9FA;
        border-radius: 10px; 
        margin-bottom: 15px; 
        border: 1px solid #E0E0E0; 
        color: #1E1E1E !important;
    }

    /* Sidebar Buttons (History Items) */
    .stButton>button { 
        width: 100%; 
        text-align: left; 
        border: 1px solid #E0E0E0; 
        background: #FFFFFF; 
        color: #1E1E1E; 
        margin-bottom: 5px;
    }
    
    .stButton>button:hover { 
        background: #E8EAED; 
        border-color: #1E1E1E;
        color: #000000; 
    }
    
    /* Input Box Text Color */
    input {
        color: #1E1E1E !important;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. LOGIC: DATABASE LOADING ---
@st.cache_resource
def load_stored_db():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# --- 3. LOGIC: SESSION HISTORY STORAGE ---
if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = {} # {id: {"name": str, "messages": []}}
if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = None

# --- 4. SIDEBAR: CHAT HISTORY LIST ---
with st.sidebar:
    st.title("📇 MIKEJO AI")
    if st.button("➕ New Chat"):
        new_id = str(uuid.uuid4())
        st.session_state.chat_sessions[new_id] = {"name": "New Search", "messages": []}
        st.session_state.active_chat_id = new_id
        st.rerun()
    
    st.markdown("---")
    st.subheader("Recent History")
    for chat_id, data in reversed(list(st.session_state.chat_sessions.items())):
        if st.button(f"💬 {data['name'][:20]}...", key=chat_id):
            st.session_state.active_chat_id = chat_id
            st.rerun()

# --- 5. MAIN CONTENT AREA ---
st.title("📇 MIKEJO AI Assistant")

if os.path.exists("./chroma_db"):
    vdb = load_stored_db()
    
    if st.session_state.active_chat_id:
        current_session = st.session_state.chat_sessions[st.session_state.active_chat_id]
        
        # Display previous messages
        for msg in current_session["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(f'<div style="color: #1E1E1E;">{msg["content"]}</div>', unsafe_allow_html=True)

        # User Input
        if prompt := st.chat_input("Search contacts..."):
            if not current_session["messages"]:
                current_session["name"] = prompt

            with st.chat_message("user"):
                st.markdown(prompt)
            current_session["messages"].append({"role": "user", "content": prompt})

            # Process RAG
            chain = get_rag_chain(vdb)
            response = chain.invoke(prompt)
            
            with st.chat_message("assistant"):
                answer = response["result"]
                st.markdown(answer)
            current_session["messages"].append({"role": "assistant", "content": answer})
    else:
        st.write("Welcome! Please select **'New Chat'** on the left to start looking up contacts.")
else:
    st.error("Database not found! Please run 'python ingest.py' first.")