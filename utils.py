import pandas as pd
import chromadb
from openai import OpenAI
import time, math
import os
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


client = OpenAI(api_key=OPENAI_API_KEY)
chroma_client = chromadb.PersistentClient(path="./data/chroma_store")
collection = chroma_client.get_or_create_collection("excel_insights_v2")

def extract_text_from_excel(file_path):
    """Read all sheets and flatten row-wise text for better context preservation"""
    xls = pd.ExcelFile(file_path)
    rows = []
    for sheet in xls.sheet_names:
        df = xls.parse(sheet).astype(str).fillna("")
        for _, row in df.iterrows():
            row_text = f"{sheet} | " + " | ".join(row.values)
            rows.append(row_text)
    return rows  # return list instead of one big string

def embed_and_store(file_path, file_id, batch_size=100):
    """Efficiently create embeddings and store them in Chroma"""
    rows = extract_text_from_excel(file_path)
    total_rows = len(rows)
    print(f"📄 Found {total_rows} rows to embed")

    start_time = time.time()
    batch_count = math.ceil(total_rows / batch_size)

    for b in range(batch_count):
        start_idx = b * batch_size
        end_idx = min((b + 1) * batch_size, total_rows)
        batch_rows = rows[start_idx:end_idx]

        # Batch embed multiple rows
        response = client.embeddings.create(
            model="text-embedding-3-large",
            input=batch_rows
        )

        embeddings = [item.embedding for item in response.data]
        ids = [f"{file_id}_{i}" for i in range(start_idx, end_idx)]
        metadatas = [{"file_id": file_id} for _ in ids]

        collection.add(
            ids=ids,
            documents=batch_rows,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"✅ Stored batch {b+1}/{batch_count} ({len(batch_rows)} rows)")

    elapsed = round(time.time() - start_time, 2)
    print(f"✨ Embedding completed in {elapsed}s for {total_rows} rows.")
    return total_rows
