'''
1. Load document
2. Split document into chunks
3. Convert chunks → embeddings (vectors)
4. Store vectors in vector database
5. When user asks a question:
      find most relevant chunks
6. Send those chunks to the LLM
7. LLM generates answer
'''
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)
# Load PDF
loader = PyPDFLoader("document.pdf")
documents = loader.load()

# Split into chunks
text_splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)
vectorstore = FAISS.from_documents(chunks, embeddings)
'''
1. Takes chunks
2. Extracts chunk.page_content
3. Converts to embeddings
4. Stores in vector DB
'''
llm = pipeline("text-generation", model="gpt2")
query = input("Ask something:")
results=vectorstore.similarity_search(query)
'''
1. Convert query → vector
2. Compare with all stored vectors
3. Find closest ones
4. Return those chunks
'''
context = " ".join([res.page_content for res in results])
prompt = f"""
Answer the question based on the context below:

Context:
{context}

Question:
{query}

Answer:
"""

response = llm(prompt, max_length=200)

print("\n--- FINAL ANSWER ---\n")
print(response[0]["generated_text"])


'''
I developed an AI-powered question-answering system using a Retrieval-Augmented Generation approach.
 The goal was to enable users to query information from unstructured documents like PDFs.

The pipeline starts by loading the document and splitting it into smaller chunks to handle context limitations.
 Each chunk is then converted into embeddings using a HuggingFace embedding model, which captures the semantic meaning of the text.

These embeddings are stored in a FAISS vector database, which allows fast similarity search. When a user submits a query,
 it is also embedded and compared against stored vectors to retrieve the most relevant chunks.

Instead of directly returning those chunks, I pass them as context to a language model, which generates a coherent and context-aware answer.
 This helps reduce hallucinations and ensures responses are grounded in the document.

I wrapped the entire pipeline into a FastAPI backend, exposing an endpoint where users can send queries and receive answers in real time.
 This makes the system production-ready and easy to integrate with web or mobile applications.

Through this project, I gained hands-on experience with embeddings, vector databases, semantic search, and building end-to-end AI systems using modern tools.
'''