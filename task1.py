import os
import hashlib
import json
import time
import pandas as pd
import chromadb

from pypdf import PdfReader
from docx import Document

# Folder containing company documents
DATA_FOLDER = "data/raw"

# Create 50 sample documents
def create_documents():
    os.makedirs(DATA_FOLDER, exist_ok=True)

    topics = [
        "HR leave policy and employee holidays",
        "Employee salary and payroll information",
        "Company attendance policy",
        "IT password security guidelines",
        "Employee work from home policy",
        "Company recruitment process",
        "Employee training guidelines",
        "Customer complaint handling process",
        "Company data security policy",
        "Employee travel reimbursement policy"
    ]

    for i in range(1, 51):
        filename = f"company_doc_{i}.txt"
        filepath = os.path.join(DATA_FOLDER, filename)

        if not os.path.exists(filepath):
            topic = topics[(i - 1) % len(topics)]

            with open(filepath, "w", encoding="utf-8") as f:
                f.write(
                    f"Company Document {i}\n"
                    f"Topic: {topic}\n"
                    f"Employees must follow company guidelines "
                    f"related to {topic}. Contact the department "
                    f"manager for more information."
                )


# Generate file hash
def get_hash(filepath):
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# Read different file formats
def read_file(filepath):
    text = []
    filename = filepath.lower()

    if filename.endswith(".txt"):
        with open(filepath, "r", encoding="utf-8") as f:
            text.append((f.read(), 1))

    elif filename.endswith(".pdf"):
        pdf = PdfReader(filepath)

        for page_number, page in enumerate(pdf.pages, 1):
            text.append((page.extract_text() or "", page_number))

    elif filename.endswith(".docx"):
        doc = Document(filepath)
        content = "\n".join(p.text for p in doc.paragraphs)
        text.append((content, 1))

    elif filename.endswith(".csv"):
        data = pd.read_csv(filepath).fillna("")

        for index, row in data.iterrows():
            row_text = ", ".join(
                f"{column}: {value}"
                for column, value in row.items()
            )
            text.append((row_text, index + 1))

    return text


# Split text into chunks
def split_chunks(text, size=100, overlap=20):
    words = text.split()
    chunks = []

    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i:i + size])

        if chunk:
            chunks.append(chunk)

    return chunks


# Main ingestion function
def ingest_documents():

    start_time = time.time()

    client = chromadb.PersistentClient(path="chroma_db")

    collection = client.get_or_create_collection(
        name="company_documents"
    )

    os.makedirs("chroma_db", exist_ok=True)

    manifest_file = "chroma_db/manifest.json"

    if os.path.exists(manifest_file):
        with open(manifest_file, "r") as f:
            manifest = json.load(f)
    else:
        manifest = {}

    files = 0
    total_chunks = 0
    unchanged = 0
    reindexed = 0
    skipped = []

    for filename in os.listdir(DATA_FOLDER):

        filepath = os.path.join(DATA_FOLDER, filename)

        if not os.path.isfile(filepath):
            continue

        if not filename.lower().endswith(
            (".txt", ".pdf", ".docx", ".csv")
        ):
            skipped.append(filename)
            continue

        files += 1

        file_hash = get_hash(filepath)

        # Skip unchanged files
        if manifest.get(filename) == file_hash:
            unchanged += 1
            continue

        # Delete old chunks
        old_data = collection.get(
            where={"file_name": filename}
        )

        if old_data["ids"]:
            collection.delete(ids=old_data["ids"])

        records = read_file(filepath)

        for text, page in records:

            chunks = split_chunks(text)

            for index, chunk in enumerate(chunks):

                chunk_id = hashlib.sha256(
                    f"{filename}_{page}_{index}".encode()
                ).hexdigest()

                collection.upsert(
                    ids=[chunk_id],
                    documents=[chunk],
                    metadatas=[{
                        "file_name": filename,
                        "page": page,
                        "chunk": index,
                        "file_hash": file_hash
                    }]
                )

                total_chunks += 1

        manifest[filename] = file_hash
        reindexed += 1

    with open(manifest_file, "w") as f:
        json.dump(manifest, f, indent=4)

    elapsed = round(time.time() - start_time, 2)

    print("\nINGESTION SUMMARY")
    print("----------------------")
    print("Files scanned:", files)
    print("Chunks added:", total_chunks)
    print("Unchanged files:", unchanged)
    print("Files re-indexed:", reindexed)
    print("Skipped files:", skipped)
    print("Total chunks in database:", collection.count())
    print("Time taken:", elapsed, "seconds")


if __name__ == "__main__":
    create_documents()
    ingest_documents()