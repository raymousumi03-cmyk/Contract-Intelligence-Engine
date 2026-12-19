
from pathlib import Path
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from document_loader import extract_text_from_pdf

# 1. Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# 2. PDF folder
pdf_folder = BASE_DIR / "data" / "uploaded_contracts"

# 3. Load embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded successfully!")

# 4. Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80
)

# 5. Find PDF files
pdf_files = list(pdf_folder.glob("*.pdf"))

if not pdf_files:
    print("No PDF files found!")

else:
    for pdf_path in pdf_files:

        print("\nProcessing:", pdf_path.name)

        # Extract PDF text
        pages = extract_text_from_pdf(pdf_path)

        all_chunks = []
        metadata = []

        # Split each page into chunks
        for page in pages:

            chunks = text_splitter.split_text(page["text"])

            for chunk in chunks:

                all_chunks.append(chunk)

                metadata.append({
                    "document_name": pdf_path.name,
                    "page_number": page["page_number"]
                })

        # 6. Convert text chunks into embeddings
        embeddings = model.encode(
            all_chunks,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        # 7. Display results
        print("\nTotal chunks:", len(all_chunks))
        print("Embedding shape:", embeddings.shape)

        for i, vector in enumerate(embeddings):
            print(f"\nChunk {i + 1}")
            print("Page:", metadata[i]["page_number"])
            print("Text:", all_chunks[i][:100])
            print("Vector:", vector[:5])
