
from pathlib import Path
from document_loader import extract_text_from_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# PDF upload folder
pdf_folder = BASE_DIR / "data" / "uploaded_contracts"


# Initialize text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80
)


def create_contract_chunks():

    pdf_files = list(pdf_folder.glob("*.pdf"))

    all_chunks = []

    if not pdf_files:

        print("No PDF files found!")
        return all_chunks

    for pdf_path in pdf_files:

        print("\nProcessing:", pdf_path.name)

        # Extract PDF information
        pages = extract_text_from_pdf(pdf_path)

        for page in pages:

            page_number = page["page_number"]

            for paragraph in page["paragraphs"]:

                paragraph_text = paragraph["text"]

                # Split paragraph into chunks
                chunks = text_splitter.split_text(paragraph_text)

                for chunk in chunks:

                    chunk_data = {

                        "document_name": pdf_path.name,

                        "page_number": page_number,

                        "clause_number": paragraph["clause_number"],

                        "clause_title": paragraph["clause_title"],

                        "paragraph_number": paragraph["paragraph_number"],

                        "line_start": paragraph["line_start"],

                        "line_end": paragraph["line_end"],

                        "text": chunk

                    }

                    all_chunks.append(chunk_data)

    return all_chunks


if __name__ == "__main__":

    all_chunks = create_contract_chunks()

    for index, chunk in enumerate(all_chunks):

        print(f"\n========== CHUNK {index + 1} ==========")

        print("Document:", chunk["document_name"])

        print("Page:", chunk["page_number"])

        print("Clause Number:", chunk["clause_number"])

        print("Clause Title:", chunk["clause_title"])

        print("Paragraph:", chunk["paragraph_number"])

        print(
            "Lines:",
            chunk["line_start"],
            "-",
            chunk["line_end"]
        )

        print("Text:", chunk["text"])

    print("\nTotal Chunks:", len(all_chunks))
