from flask import Flask, render_template, jsonify, request
from src.helper import load_pdf_files,filter_to_minimal_docs,text_split,download_embeddings
from src.prompt import *
from langchain_huggingface import HuggingFaceEmbeddings,HuggingFaceEndpoint,ChatHuggingFace
from pinecone import Pinecone,ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from typing import List
import os
from dotenv import load_dotenv


app = Flask(__name__)


load_dotenv()

PINECONE_API_KEY=os.environ.get('PINECONE_API_KEY')
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

embeddings = download_embeddings()

index_name = "medical-chatbot" 
# Embed each chunk and upsert the embeddings into your Pinecone index.
docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k":3})

llm = HuggingFaceEndpoint(repo_id = "openai/gpt-oss-20b",task = "text-generation")
model = ChatHuggingFace(llm = llm)


@app.route("/")
def index():
    return render_template('chat.html')



@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form["msg"]
    input = msg
    print(input)
    retrieved_docs = retriever.invoke(msg)
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    final_prompt = prompt.invoke({"context": context_text, "question": msg})
    response = model.invoke(final_prompt)
    print("Response:", response.content)
    return str(response.content)



if __name__ == '__main__':
    app.run(host="0.0.0.0", port= 8080, debug= True)