from flask import Flask, request, jsonify
from flask_cors import CORS
import os, json
import chromadb
from chromadb.config import Settings
import google.generativeai as genai

# -----------------------------
# Configuration
# -----------------------------
API_KEY = "AIzaSyCpFR1Uo2iM80JLDmb23BjQks93kg2XHLM"  # ⚠️ Replace with your actual Gemini API key
genai.configure(api_key=API_KEY)
EMBED_MODEL = "models/embedding-001"

PERSIST_DIR = "my_chroma_db"
EMBEDDINGS_DIR = "embeddings/"

app = Flask(__name__)
CORS(app)

# -----------------------------
# Initialize ChromaDB
# -----------------------------
client = chromadb.Client(Settings(persist_directory=PERSIST_DIR))
collection = client.get_or_create_collection("annual_report")

# -----------------------------
# Step 1: Ingest embeddings into ChromaDB (if not already done)
# -----------------------------
def ingest_embeddings():
    files = [f for f in os.listdir(EMBEDDINGS_DIR) if f.endswith("_embeddings.json")]
    if not files:
        print("⚠️ No embedding files found in 'embeddings/' directory.")
        return

    total_inserted = 0
    for filename in files:
        with open(os.path.join(EMBEDDINGS_DIR, filename), "r", encoding="utf-8") as f:
            data = json.load(f)

        ids = [f"{filename}_{item['chunk_id']}" for item in data]
        documents = [item["text"] for item in data]
        embeddings = [item["embedding"] for item in data]

        collection.add(ids=ids, documents=documents, embeddings=embeddings)
        total_inserted += len(ids)
        print(f"✅ Inserted {len(ids)} chunks from {filename}")

    print(f"🎯 Ingestion complete. Total {total_inserted} chunks inserted.\n")


# -----------------------------
# Step 2: Helper – Embed the user’s query
# -----------------------------
def embed_query(text):
    response = genai.embed_content(model=EMBED_MODEL, content=text)
    return response["embedding"]


# -----------------------------
# Step 3: Helper – Generate answer using Gemini
# -----------------------------
def generate_answer(chunks, question):
    model = genai.GenerativeModel("gemini-2.5-flash")

    if chunks:
        context = "\n\n".join(chunks)
        prompt = f"""
You are a precise QA assistant.
Use only the context to answer the question.
If not found, reply with "NOT_FOUND".

<<CONTEXT START>>
{context}
<<CONTEXT END>>

Question: {question}
Answer:
"""
        response = model.generate_content(prompt, generation_config={"temperature": 0.0})
        answer = getattr(response, "text", "").strip()
        if answer and "NOT_FOUND" not in answer:
            return answer

    # fallback if context is not relevant
    fallback_prompt = f"Answer concisely using general knowledge.\nQuestion: {question}\nAnswer:"
    response = model.generate_content(fallback_prompt, generation_config={"temperature": 0.0})
    return getattr(response, "text", "").strip()


# -----------------------------
# Step 4: API endpoint – Ask a question
# -----------------------------
@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Missing 'question' field"}), 400

    try:
        query_embedding = embed_query(question)
        results = collection.query(query_embeddings=[query_embedding], n_results=10)
        chunks = results["documents"][0] if results["documents"] else []

        if not chunks:
            return jsonify({
                "question": question,
                "answer": "No relevant context found in the database."
            })

        answer = generate_answer(chunks, question)
        return jsonify({
            "question": question,
            "answer": answer
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# -----------------------------
# Step 5: Run the app (auto-ingest before starting server)
# -----------------------------
if __name__ == "__main__":
    print("\n🚀 Starting API server...")
    print("📥 Ingesting embeddings into ChromaDB (if not already done)...")
    ingest_embeddings()

    print("✅ Ready to handle questions at http://127.0.0.1:5000/ask\n")
    app.run(host="0.0.0.0", port=5000, debug=True)
