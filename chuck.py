import os

def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = words[i:i + chunk_size]
        if chunk:
            chunks.append(" ".join(chunk))
    return chunks


os.makedirs("chunked_texts", exist_ok=True)

for file in os.listdir("extracted_texts"):
    if file.endswith("2425.txt"):
        with open(f"extracted_texts/{file}", "r", encoding="utf-8") as f:
            text = f.read()
        chunks = chunk_text(text)
        with open(f"chunked_texts/{file.replace('.txt', '_chunks.txt')}", "w", encoding="utf-8") as f:
            for i, chunk in enumerate(chunks, 1):
                f.write(f"[CHUNK {i}]\n{chunk}\n\n")
print("Chunking done.")
