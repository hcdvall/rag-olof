from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
from docx import Document as DocxDocument

# Directory containing .docx files
data_folder = "data"
db_location = "./chroma_langchain_db"
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

add_documents = not os.path.exists(db_location)

documents = []
ids = []

if add_documents:
    for i, filename in enumerate(os.listdir(data_folder)):
        if filename.endswith(".docx"):
            filepath = os.path.join(data_folder, filename)
            doc = DocxDocument(filepath)
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            
            # Create a Document object for each .docx file
            document = Document(
                page_content=text,
                metadata={"filename": filename},
                id=str(i),
            )
            ids.append(str(i))
            documents.append(document)

vector_store = Chroma(
    collection_name="restaurant_reviews",
    embedding_function=embeddings,
    persist_directory=db_location,
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 5},
)