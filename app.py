
import sys
import io
import contextlib
from pathlib import Path

import streamlit as st


# =====================================
# 1. PROJECT CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent

SRC_DIR = BASE_DIR / "src"

UPLOAD_FOLDER = BASE_DIR / "data" / "uploaded_contracts"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

sys.path.append(str(SRC_DIR))


# =====================================
# 2. STREAMLIT CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Contract Intelligence Engine",
    page_icon="📄",
    layout="wide"
)


# =====================================
# 3. SESSION STATE
# =====================================

if "processed_this_session" not in st.session_state:

    st.session_state.processed_this_session = False


if "messages" not in st.session_state:

    st.session_state.messages = []


if "processing_output" not in st.session_state:

    st.session_state.processing_output = ""


# =====================================
# 4. IMPORT PROJECT FUNCTIONS
# =====================================

from vector_store import store_contract_chunks, collection

from answer_generation import ask_contract


# =====================================
# 5. SIDEBAR - UPLOAD CONTRACTS
# =====================================

st.sidebar.title("📁 Upload Contracts")

uploaded_files = st.sidebar.file_uploader(
    "Choose contract PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# =====================================
# 6. PROCESS CONTRACTS
# =====================================

if st.sidebar.button(
    "Process Contracts",
    use_container_width=True
):

    if not uploaded_files and not list(UPLOAD_FOLDER.glob("*.pdf")):

        st.sidebar.warning(
            "Please upload at least one PDF."
        )

    else:

        try:

            with st.spinner("Processing contracts..."):

                # Save newly uploaded PDFs
                if uploaded_files:

                    for uploaded_file in uploaded_files:

                        file_path = UPLOAD_FOLDER / uploaded_file.name

                        with open(file_path, "wb") as file:

                            file.write(
                                uploaded_file.getbuffer()
                            )

                # Process all saved PDF documents
                output = io.StringIO()

                with contextlib.redirect_stdout(output):

                    store_contract_chunks()

                st.session_state.processing_output = output.getvalue()

                # Mark processing complete for this session
                st.session_state.processed_this_session = True

            st.sidebar.success(
                "Contracts processed successfully!"
            )

            st.rerun()

        except Exception as error:

            st.sidebar.error(
                f"Processing error: {error}"
            )


# =====================================
# 7. GET SAVED PDF DOCUMENTS
# =====================================

pdf_files = sorted(
    UPLOAD_FOLDER.glob("*.pdf")
)

pdf_names = [
    pdf.name for pdf in pdf_files
]


# =====================================
# 8. SIDEBAR - UPLOADED DOCUMENTS
# =====================================

st.sidebar.divider()

st.sidebar.subheader("📂 Uploaded Documents")

if pdf_files:

    for pdf in pdf_files:

        st.sidebar.markdown(
            f"📄 `{pdf.name}`"
        )

else:

    st.sidebar.info(
        "No documents uploaded yet."
    )


# =====================================
# 9. SIDEBAR - SELECT DOCUMENTS
# =====================================

st.sidebar.divider()

st.sidebar.subheader("🔎 Select Documents to Search")

selected_documents = st.sidebar.multiselect(
    "Choose contract documents",
    options=pdf_names,
    default=[],
    key="selected_contract_documents",
    help="Only selected contracts will be searched."
)


# =====================================
# 10. SIDEBAR - CONTRACT INFORMATION
# =====================================

st.sidebar.divider()

st.sidebar.subheader("📊 Contract Information")

if st.session_state.processed_this_session:

    col1, col2 = st.sidebar.columns(2)

    with col1:

        st.metric(
            label="Contracts",
            value=len(pdf_files)
        )

    with col2:

        st.metric(
            label="Indexed Chunks",
            value=collection.count()
        )

    st.sidebar.caption(
        "Each contract is divided into smaller chunks "
        "for semantic search."
    )

else:

    col1, col2 = st.sidebar.columns(2)

    with col1:

        st.metric(
            label="Contracts",
            value=0
        )

    with col2:

        st.metric(
            label="Indexed Chunks",
            value=0
        )

    st.sidebar.caption(
        "Click Process Contracts to view contract information."
    )


# =====================================
# 11. SIDEBAR - PROCESSING DETAILS
# =====================================

if st.session_state.processing_output:

    with st.sidebar.expander(
        "View processing details"
    ):

        st.text(
            st.session_state.processing_output
        )


# =====================================
# 12. MAIN PAGE - TITLE
# =====================================

st.title(
    "📄 Contract Intelligence Engine"
)

st.write(
    "Upload your contracts and ask questions "
    "to get AI-powered answers with source references."
)

st.divider()


# =====================================
# 13. CHAT INTERFACE
# =====================================

st.subheader("💬 Ask Your Contract")


# Display previous chat messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =====================================
# 14. CHAT INPUT
# =====================================

question = st.chat_input(
    "Ask something about your selected contract...",

    disabled=(
        not st.session_state.processed_this_session
        or not selected_documents
        or collection.count() == 0
    )
)


# =====================================
# 15. GENERATE CONTRACT ANSWER
# =====================================

if question:

    # Display user question
    st.session_state.messages.append({

        "role": "user",

        "content": question

    })

    with st.chat_message("user"):

        st.markdown(question)


    # Generate Gemini answer
    with st.chat_message("assistant"):

        with st.spinner(
            "Analyzing selected contract..."
        ):

            try:

                output = io.StringIO()

                with contextlib.redirect_stdout(output):

                    # Search ONLY selected documents
                    ask_contract(
                        question,
                        selected_documents
                    )

                answer = output.getvalue()

                st.markdown(answer)

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer

                })


            except Exception as error:

                st.error(
                    f"Error generating answer: {error}"
                )


# =====================================
# 16. CLEAR CHAT
# =====================================

if st.button("Clear Chat"):

    st.session_state.messages = []

    st.rerun()


# =====================================
# 17. FOOTER
# =====================================

st.divider()

st.caption(
    "Contract Intelligence Engine | "
    "Python | ChromaDB | Sentence Transformers | Gemini | Streamlit"
)

st.caption(
    "AI-generated contract information should be verified "
    "against the original document."
)
