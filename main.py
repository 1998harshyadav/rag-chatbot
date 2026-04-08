from fastapi import FastAPI
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from transformers import pipeline

# ----------------------------
# Step 1: Initialize FastAPI
# ----------------------------
app = FastAPI()

# ----------------------------
# Step 2: Load + Process Data (RUNS ONCE)
# ----------------------------
loader = PyPDFLoader("document.pdf")
documents = loader.load()

text_splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(chunks, embeddings)

# Load LLM
llm = pipeline("text-generation", model="gpt2")

# ----------------------------
# Step 3: Request Schema
# ----------------------------
class QueryRequest(BaseModel):
    question: str

# ----------------------------
# Step 4: API Endpoint
# ----------------------------
@app.post("/ask")
def ask_question(request: QueryRequest):
    query = request.question

    # Retrieve relevant chunks
    results = vectorstore.similarity_search(query)

    # Combine context
    context = " ".join([res.page_content for res in results])

    # Create prompt
    prompt = f"""
    Answer the question based on the context below:

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    # Generate response
    response = llm(prompt, max_length=200)

    return {
        "question": query,
        "answer": response[0]["generated_text"]
    }