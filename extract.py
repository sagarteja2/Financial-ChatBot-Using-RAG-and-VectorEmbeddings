import pdfplumber
import os
os.makedirs("extracted_texts", exist_ok=True)
for file in os.listdir("pdf_reports"):
    if file.endswith(".pdf"):
        with pdfplumber.open(os.path.join("pdf_reports", file)) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        with open(f"extracted_texts/{file.replace('.pdf', '.txt')}", "w", encoding="utf-8") as f:
            f.write(text)
print("Extraction done.")