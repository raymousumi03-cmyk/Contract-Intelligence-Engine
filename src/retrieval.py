
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# =====================================
# 1. PROJECT CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DB_FOLDER = BASE_DIR / "chroma_db"

COLLECTION_NAME = "contract_documents"

TOP_K = 5

# Experimental threshold. We will tune this after testing.
DISTANCE_THRESHOLD = 1.0


# =====================================
# 2. CONNECT TO CHROMADB
# =====================================

client = chromadb.PersistentClient(
    path=str(DB_FOLDER)
)

collection = client.get_collection(
    name=COLLECTION_NAME
)


# =====================================
# 3. LOAD EMBEDDING MODEL
# =====================================

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# =====================================
# 4. SEARCH CONTRACT
# =====================================

def search_contract(question):

    if collection.count() == 0:
        print("\nNo contract data found in ChromaDB.")
        return

    # Convert user question into embedding
    question_embedding = model.encode(
        question
    ).tolist()

    # Retrieve top matching chunks
    results = collection.query(

        query_embeddings=[question_embedding],

        n_results=min(
            TOP_K,
            collection.count()
        ),

        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    print("\n========== SEARCH RESULTS ==========")

    relevant_results = 0

    # =====================================
    # 5. FILTER AND DISPLAY RESULTS
    # =====================================

    for index in range(len(results["ids"][0])):

        distance = results["distances"][0][index]

        # Filter irrelevant results
        if distance > DISTANCE_THRESHOLD:
            continue

        relevant_results += 1

        metadata = results["metadatas"][0][index]

        text = results["documents"][0][index]

        print(f"\nRESULT {relevant_results}")

        print("------------------------------------")

        print(
            "Document:",
            metadata["document_name"]
        )

        print(
            "Page:",
            metadata["page_number"]
        )

        print(
            "Clause Number:",
            metadata["clause_number"]
        )

        print(
            "Clause Title:",
            metadata["clause_title"]
        )

        print(
            "Paragraph:",
            metadata["paragraph_number"]
        )

        print(
            "Lines:",
            metadata["line_start"],
            "-",
            metadata["line_end"]
        )

        print(
            "Distance:",
            round(distance, 4)
        )

        print("\nRelevant Text:")

        print(text)

        print("------------------------------------")

    # =====================================
    # 6. NO RELEVANT RESULTS
    # =====================================

    if relevant_results == 0:

        print(
            "\nNo sufficiently relevant information found."
        )

        print(
            "Try asking the question differently."
        )

    else:

        print(
            f"\nTotal relevant results: {relevant_results}"
        )

    print("\n====================================")


# =====================================
# 7. USER QUESTION LOOP
# =====================================

if __name__ == "__main__":

    print("\nCONTRACT INTELLIGENCE ENGINE")

    print("ChromaDB records:", collection.count())

    while True:

        question = input(
            "\nAsk a question (type exit to stop): "
        ).strip()

        if question.lower() == "exit":
            print("\nExiting Contract Intelligence Engine.")
            break

        if not question:
            print("Please enter a question.")
            continue

        search_contract(question)
