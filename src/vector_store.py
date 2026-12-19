
from pathlib import Path
import sys

import chromadb
from sentence_transformers import SentenceTransformer

# Import chunking function
sys.path.append(str(Path(__file__).resolve().parent))

from chunking import create_contract_chunks


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# ChromaDB storage directory
db_folder = BASE_DIR / "chroma_db"

# Initialize ChromaDB
client = chromadb.PersistentClient(
    path=str(db_folder)
)

# Create or access collection
collection = client.get_or_create_collection(
    name="contract_documents"
)

# Load embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


def store_contract_chunks():

    # Generate chunks
    all_chunks = create_contract_chunks()

    if not all_chunks:
        print("No chunks available!")
        return

    for chunk in all_chunks:

        document_name = chunk["document_name"]

        # Delete old records for this document
        existing = collection.get(
            where={"document_name": document_name}
        )

        if existing["ids"]:
            collection.delete(
                ids=existing["ids"]
            )

    # Prepare data for ChromaDB
    documents = []
    metadatas = []
    ids = []

    for index, chunk in enumerate(all_chunks):

        documents.append(chunk["text"])

        metadatas.append({

            "document_name": chunk["document_name"],

            "page_number": chunk["page_number"],

            "clause_number": (
                chunk["clause_number"] or "Not assigned"
            ),

            "clause_title": (
                chunk["clause_title"] or "Not assigned"
            ),

            "paragraph_number": chunk["paragraph_number"],

            "line_start": chunk["line_start"],

            "line_end": chunk["line_end"]

        })

        ids.append(
            f"{chunk['document_name']}_{index}"
        )

    # Generate embeddings
    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    # Store in ChromaDB
    collection.add(

        ids=ids,

        documents=documents,

        embeddings=embeddings.tolist(),

        metadatas=metadatas

    )

    print("\nContracts stored successfully!")

    print("Total chunks stored:", len(documents))

    print("Total records in ChromaDB:", collection.count())


if __name__ == "__main__":

    store_contract_chunks()
