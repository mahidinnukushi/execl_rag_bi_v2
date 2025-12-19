from fastapi import FastAPI, UploadFile
import uuid
from utils import embed_and_store, collection, client
from fastapi.responses import JSONResponse

app = FastAPI()

@app.post("/upload_excel/")
async def upload_excel(file: UploadFile):
    file_id = str(uuid.uuid4())
    file_path = f"./data/{file_id}_{file.filename}"

    with open(file_path, "wb") as f:
        f.write(await file.read())

    n_rows = embed_and_store(file_path, file_id)
    return {"message": "File processed", "rows_stored": n_rows, "file_id": file_id}

@app.post("/chat/")
async def chat_with_data(query: str, file_id: str):
    # 1️⃣ Embed the query
    query_embedding = client.embeddings.create(
        model="text-embedding-3-large",
        input=query
    ).data[0].embedding

    # 2️⃣ Retrieve top relevant rows
    all_docs = collection.get(where={"file_id": file_id})
    num_docs = len(all_docs["ids"])

    if num_docs < 20:
        docs = all_docs["documents"]
    else:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=10,
            where={"file_id": file_id}
        )
        docs = results["documents"][0]


    # 3️⃣ Combine retrieved context
    context = "\n".join(docs)

    # 4️⃣ Generate an analytical answer
    prompt = f"""
    You are a data analyst. Use the context below to answer the user's question.
    Context:
    {context}

    Question:
    {query}

    Respond with clear, concise insights derived from the data.
    Do not mention missing data or lack of context.
    Provide the answer in a professional tone.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response.choices[0].message.content
    return JSONResponse({"answer": answer})

