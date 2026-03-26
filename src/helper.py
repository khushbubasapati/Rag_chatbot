from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from typing import List

#Extract Data From the PDF File
def load_pdf_files(data):
    loader = DirectoryLoader(data,glob="*.pdf", loader_cls=PyPDFLoader)
    document = loader.load()
    return document

#Extracting only page content and metadata from data
def filter_to_minimal_docs (docs: List [Document]) -> List [Document]:
    '''Given a list of Document objects, return a new list of Document objects containing 
only 'source' in metadata and the original page_content.''' 
    minimal_docs: List [Document] = []
    for doc in docs:
       src = doc.metadata.get("source")
       minimal_docs.append(Document(page_content=doc.page_content,metadata={"source": src}))

    return minimal_docs

#Split the Data into Text Chunks
def text_split(minimal_docs):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=20,length_function=len)
    text_chunks = text_splitter.split_documents(minimal_docs)
    return text_chunks

#Download the Embeddings from HuggingFace 
def download_embeddings():
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return embeddings
