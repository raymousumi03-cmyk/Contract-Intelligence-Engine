

import pymupdf
import re
from pathlib import Path


def extract_text_from_pdf(pdf_path):

    document = pymupdf.open(pdf_path)

    extracted_pages = []

    # Clause tracking across pages
    current_clause_number = None
    current_clause_title = None

    # Track whether signature section has started
    in_signature_section = False

    for page_index, page in enumerate(document):

        page_number = page_index + 1
        page_data = page.get_text("dict")

        extracted_lines = []
        extracted_paragraphs = []

        line_number = 0
        paragraph_number = 0

        for block in page_data["blocks"]:

            # Ignore image blocks
            if block["type"] != 0:
                continue

            block_lines = []

            for line in block["lines"]:

                line_number += 1

                line_text = "".join(
                    span["text"] for span in line["spans"]
                ).strip()

                if line_text:

                    extracted_lines.append({
                        "line_number": line_number,
                        "text": line_text
                    })

                    block_lines.append(line_text)

            if not block_lines:
                continue

            paragraph_text = " ".join(block_lines)

            # Detect signature section
            if paragraph_text.strip().casefold() == "signatures":

                in_signature_section = True

                current_clause_number = None
                current_clause_title = None

            # Detect numbered clause headings
            match = None

            if not in_signature_section:

                match = re.match(
                    r"^(\d+(?:\.\d+)*)\.\s+(.+)$",
                    paragraph_text
                )

            if match:

                current_clause_number = match.group(1)
                current_clause_title = match.group(2).strip()

            paragraph_number += 1

            # Store paragraph information
            extracted_paragraphs.append({

                "paragraph_number": paragraph_number,

                "line_start": extracted_lines[
                    -len(block_lines)
                ]["line_number"],

                "line_end": extracted_lines[-1]["line_number"],

                "clause_number": current_clause_number,

                "clause_title": current_clause_title,

                "text": paragraph_text
            })

        # Store page information
        extracted_pages.append({

            "page_number": page_number,

            "paragraphs": extracted_paragraphs,

            "lines": extracted_lines

        })

    document.close()

    return extracted_pages


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent

    pdf_folder = BASE_DIR / "data" / "uploaded_contracts"

    pdf_files = list(pdf_folder.glob("*.pdf"))

    if not pdf_files:

        print("No PDF files found!")

    else:

        for pdf_path in pdf_files:

            print("\nProcessing:", pdf_path.name)

            pages = extract_text_from_pdf(pdf_path)

            for page in pages:

                print(
                    "\n========== PAGE",
                    page["page_number"],
                    "=========="
                )

                for paragraph in page["paragraphs"]:

                    print(
                        "\nParagraph:",
                        paragraph["paragraph_number"]
                    )

                    print(
                        "Clause Number:",
                        paragraph["clause_number"]
                    )

                    print(
                        "Clause Title:",
                        paragraph["clause_title"]
                    )

                    print(
                        "Lines:",
                        paragraph["line_start"],
                        "-",
                        paragraph["line_end"]
                    )

                    print("Text:", paragraph["text"])

            print("\nTotal Pages:", len(pages))
