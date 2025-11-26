import os
import json
import time
import google.generativeai as genai

API_KEY = "AIzaSyDIsQfd6OM-MHBhry-R_VFhzDsIpgeQ0Vc"
# AIzaSyCpFR1Uo2iM80JLDmb23BjQks93kg2XHLM

genai.configure(api_key=API_KEY)
EMBED_MODEL = "models/embedding-001"

os.makedirs("embeddings", exist_ok=True)

def embed_batch(texts, batch_size=2, retries=5):
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        for attempt in range(retries):
            try:
                response = genai.embed_content(model=EMBED_MODEL, content=batch)
                embeddings.extend(response["embedding"])
                break
            except Exception as e:
                print(f"Error on batch [{i}-{i+len(batch)}]: {e}")
                if attempt < retries - 1:
                    backoff = 10 * (attempt + 1)
                    print(f"Retrying after {backoff} seconds...")
                    time.sleep(backoff)
                else:
                    raise
        time.sleep(5)  # Long delay between batches to avoid quota issues
    return embeddings

chunked_dir = "chunked_texts/"

for filename in os.listdir(chunked_dir):
    if filename.endswith("motors2425_chunks.txt"):
        with open(os.path.join(chunked_dir, filename), "r", encoding="utf-8") as f:
            data = f.read()
        chunks = [part.split("]", 1)[1].strip() for part in data.split("[CHUNK ") if "]" in part]

        vectors = embed_batch(chunks, batch_size=2)

        embeddings_list = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors), 1):
            embeddings_list.append({
                "chunk_id": f"CHUNK {i}",
                "text": chunk,
                "embedding": vector
            })
            print(f"Embedded chunk {i} of {filename}")

        with open(os.path.join("embeddings", filename.replace("_chunks.txt", "_embeddings.json")), "w", encoding="utf-8") as ef:
            json.dump(embeddings_list, ef)

print("Embedding completed with quota-safe settings.")
