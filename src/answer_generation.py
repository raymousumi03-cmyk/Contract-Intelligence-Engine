

import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer


# =====================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")


# =====================================
# 2. CONNECT TO GEMINI
# =====================================

gemini_client = genai.Client(api_key=api_key)


# =====================================
# 3. CONNECT TO CHROMADB
# =====================================

db_folder = BASE_DIR / "chroma_db"

chroma_client = chromadb.PersistentClient(
    path=str(db_folder)
)

collection = chroma_client.get_collection(
    name="contract_documents"
)


# =====================================
# 4. LOAD EMBEDDING MODEL
# =====================================

model = SentenceTransformer("all-MiniLM-L6-v2")


# =====================================
# 5. ASK CONTRACT QUESTION
# =====================================

def ask_contract(question, selected_documents):

    if not selected_documents:

        print("Please select at least one contract.")

        return

    # Convert question into vector
    question_embedding = model.encode(
        question
    ).tolist()


    # Filter: search only selected contracts
    where_filter = {
        "document_name": {
            "$in": selected_documents
        }
    }


    # Retrieve relevant chunks only from selected documents
    results = collection.query(

        query_embeddings=[question_embedding],

        n_results=min(3, collection.count()),

        where=where_filter

    )


    retrieved_documents = results["documents"][0]

    retrieved_metadatas = results["metadatas"][0]

    distances = results["distances"][0]


    if not retrieved_documents:

        print("No relevant information found in the selected contracts.")

        return


    # =====================================
    # 6. PREPARE CONTEXT
    # =====================================

    context = ""

    for i in range(len(retrieved_documents)):

        document = retrieved_documents[i]

        metadata = retrieved_metadatas[i]

        context += f"""
Document: {metadata['document_name']}
Page: {metadata['page_number']}
Clause: {metadata['clause_number']}
Clause Title: {metadata['clause_title']}
Paragraph: {metadata['paragraph_number']}
Lines: {metadata['line_start']} - {metadata['line_end']}
Content: {document}

"""


    # =====================================
    # 7. CREATE PROMPT
    # =====================================

    prompt = f"""
You are a Contract Intelligence Assistant.

Answer the user's question using ONLY the
contract information provided below.

If the answer is not available in the context,
clearly say that the information was not found
in the selected contract.

Do not invent contract terms.

CONTRACT CONTEXT:
{context}

USER QUESTION:
{question}

Provide a clear and simple answer.
Mention the relevant document name, page number,
clause number and clause title wherever available.
"""


    # =====================================
    # 8. GENERATE ANSWER USING GEMINI
    # =====================================

    response = gemini_client.models.generate_content(

        model="gemini-3.5-flash-lite",

        contents=prompt

    )


    print("\n========== GEMINI ANSWER ==========")

    print(response.text)


    # =====================================
    # 9. DISPLAY SOURCE REFERENCES
    # =====================================

    print("\n========== SOURCE REFERENCES ==========")

    for i in range(len(retrieved_documents)):

        metadata = retrieved_metadatas[i]

        print(f"\nSOURCE {i + 1}")

        print("Document:", metadata["document_name"])

        print("Page:", metadata["page_number"])

        print("Clause:", metadata["clause_number"])

        print("Clause Title:", metadata["clause_title"])

        print("Paragraph:", metadata["paragraph_number"])

        print(
            "Lines:",
            metadata["line_start"],
            "-",
            metadata["line_end"]
        )

        print("Distance:", round(distances[i], 4))

    print("\n====================================")
