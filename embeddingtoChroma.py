import os
import json
import chromadb
from chromadb.config import Settings
import google.generativeai as genai  

# -----------------------------
# Configuration
# -----------------------------
API_KEY = "AIzaSyCpFR1Uo2iM80JLDmb23BjQks93kg2XHLM"  
genai.configure(api_key=API_KEY)
EMBED_MODEL = "models/embedding-001"

# ChromaDB persistence directory and embeddings folder
persist_dir = "my_chroma_db"
embeddings_dir = "embeddings/"

# Initialize ChromaDB client and collection
client = chromadb.Client(Settings(persist_directory=persist_dir))
collection = client.create_collection("annual_report")

# -----------------------------
# Ingest embeddings into ChromaDB
# -----------------------------
def ingest_embeddings():
    for filename in os.listdir(embeddings_dir):
        if filename.endswith("_embeddings.json"):
            with open(os.path.join(embeddings_dir, filename), "r", encoding="utf-8") as f:
                data = json.load(f)
            ids = [f"{filename}_{item['chunk_id']}" for item in data]
            documents = [item["text"] for item in data]
            embeddings = [item["embedding"] for item in data]
            collection.add(ids=ids, documents=documents, embeddings=embeddings)
            print(f"Inserted {len(ids)} chunks from {filename}")
    print("✅ Ingestion complete.")

# -----------------------------
# Embed user query
# -----------------------------
def embed_query(text):
    response = genai.embed_content(model=EMBED_MODEL, content=text)
    return response["embedding"]

# -----------------------------
# Generate answer from context or fallback
# -----------------------------
def generate_answer(chunks, question):
    # ✅ Use a stable, supported model
    model = genai.GenerativeModel("gemini-2.5-flash")

    # Step 1: Try answering from context
    if chunks:
        context = "\n\n".join(chunks)
        prompt_context = f"""
You are a precise QA assistant.
Context is provided between <<CONTEXT START>> and <<CONTEXT END>>.
Only answer using the context. Do NOT add personal opinions or extra explanations.
If the question asks to select one option, choose exactly ONE option from the context.
If the answer is not present in the context, reply ONLY with "NOT_FOUND".

<<CONTEXT START>>
{context}
<<CONTEXT END>>

Question: {question}
Answer:
"""
        response = model.generate_content(prompt_context, generation_config={"temperature": 0.0})
        answer = getattr(response, "text", "").strip()

        if answer and "NOT_FOUND" not in answer:
            return f"{answer}\n"

    # Step 2: Fallback to Gemini API (general knowledge / acronym expansion)
    prompt_fallback = f"""
You are a precise and factual assistant.
If the question is about an abbreviation or acronym, ALWAYS expand it fully in a concise manner.
If the question asks to select one option, choose exactly ONE.
Do NOT provide extra commentary or advice.
If it is not an acronym, answer concisely using your general knowledge.

Question: {question}
Answer:
"""
    response = model.generate_content(prompt_fallback, generation_config={"temperature": 0.0})
    answer = getattr(response, "text", "").strip()
    return f"{answer}\n"

# -----------------------------
# Interactive query loop
# -----------------------------
def query_loop():
    while True:
        user_query = input("\nEnter your question (or type 'exit' to quit): ")
        if user_query.lower() in ('exit', 'quit'):
            print("Exiting query session.")
            break

        query_embedding = embed_query(user_query)
        results = collection.query(query_embeddings=[query_embedding], n_results=20)
        chunks = results["documents"][0]
        if not chunks:
            print("No relevant documents found.")
            continue

        # Show preview of retrieved chunks
        print("\nRetrieved Chunks Preview:")
        for i, chunk in enumerate(chunks, 1):
            print(f"[{i}] {chunk[:200]}...")

        answer = generate_answer(chunks, user_query)
        print("\nAnswer:\n", answer)

# -----------------------------
# Main execution
# -----------------------------
if __name__ == "__main__":
    print("Starting ingestion...")
    ingest_embeddings()

    print("✅ Ready for queries.")
    query_loop()
