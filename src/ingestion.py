import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

import ssl
import os
import urllib3

# Desabilitar avisos SSL
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Configurações para ignorar SSL
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['PYTHONHTTPSVERIFY'] = '0'
os.environ['CURL_CA_BUNDLE'] = ''

def main():
    load_dotenv()
    for k in ("GOOGLE_API_KEY", "PGVECTOR_URL","PGVECTOR_COLLECTION"):
        if not os.getenv(k):
            raise RuntimeError(f"Environment variable {k} is not set")
    
    load_files()

def load_files():
    current_dir = Path(__file__).parent
    files_dir = current_dir / "files"

    for file_path in files_dir.glob("*"):
        if file_path.is_file():
            loader = None
            if file_path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(file_path))
            elif file_path.suffix.lower() == ".txt":
                loader = TextLoader(str(file_path))
            
            if loader:
                try:
                    docs = loader.load()
                    ids, enriched = split_files_texts(docs=docs)
                    create_and_save_embeddings(ids=ids, enriched=enriched)
                    # all_docs.extend(docs) # Usa extend para adicionar todos os documentos do arquivo
                    print(f"Carregado com sucesso: {file_path.name} ({len(docs)} documentos)")
                except Exception as e:
                    print(f"Erro ao carregar o arquivo {file_path.name}: {e}")
    
def split_files_texts(docs: list[Document]) -> tuple[list[str], list[Document]]:
    splits = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150, add_start_index=False).split_documents(docs)
    if not splits:
        raise SystemExit(0)

    enriched = [
        Document(
            page_content=d.page_content,
            metadata={k: v for k, v in d.metadata.items() if v not in ("", None)}
        )
        for d in splits
    ]    

    ids = [f"doc-{i}" for i in range(len(enriched))]
    return ids, enriched

def create_and_save_embeddings(ids: list[str], enriched= list[Document]):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    store = PGVector(
        embeddings=embeddings,
        collection_name=os.getenv("PGVECTOR_COLLECTION"),
        connection=os.getenv("PGVECTOR_URL"),
        use_jsonb=True,
    )

    store.add_documents(documents=enriched, ids=ids)


main()