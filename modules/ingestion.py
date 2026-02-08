from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_split_contacts(file_path="data\\Professional-Accountants-List-2016-2017-1.pdf"):
    # Load CSV file
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # Split documents into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, 
        chunk_overlap=50,
        separators=["\n\n","\n",","]
        )
    split_docs = text_splitter.split_documents(documents)

    return split_docs 