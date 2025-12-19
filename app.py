import streamlit as st
import requests
import pandas as pd
import io

# === CONFIG ===
BACKEND_URL = "http://127.0.0.1:8000"  # your FastAPI server URL

st.set_page_config(page_title="AI Business Intelligence", layout="wide")
st.title("📊 AI Business Intelligence Assistant")

# === FILE UPLOAD ===
st.subheader("1️⃣ Upload your Excel file")
uploaded_file = st.file_uploader("Choose an Excel file", type=["xlsx", "xls"])

if uploaded_file:
    # Preview Excel
    st.write("✅ File uploaded successfully!")
    xls = pd.ExcelFile(uploaded_file)
    st.write("Sheets:", xls.sheet_names)

    first_sheet = xls.sheet_names[0]
    df = xls.parse(first_sheet)
    st.write(f"Preview of **{first_sheet}**:")
    st.dataframe(df.head())

    if st.button("Process with AI"):
        with st.spinner("Embedding and storing data..."):
            files = {"file": uploaded_file.getvalue()}
            response = requests.post(f"{BACKEND_URL}/upload_excel/", files=files)
        if response.status_code == 200:
            file_id = response.json()["file_id"]
            st.session_state["file_id"] = file_id
            st.success(f"✅ File processed and stored! File ID: {file_id}")
        else:
            st.error("❌ Error processing file")

# === CHAT WITH DATA ===
if "file_id" in st.session_state:
    st.subheader("2️⃣ Ask questions about your data")
    query = st.text_input("Enter your question:")
    if st.button("Ask AI") and query:
        with st.spinner("Thinking..."):
            payload = {"query": query, "file_id": st.session_state["file_id"]}
            response = requests.post(f"{BACKEND_URL}/chat/", params=payload)
        if response.status_code == 200:
            answer = response.json()["answer"]
            st.markdown("### 💬 AI Insight:")
            st.info(answer)
        else:
            st.error("❌ Failed to get AI response.")
