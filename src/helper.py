import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


# --------------------------------------------------
# Load PDF files from a directory
# --------------------------------------------------
def load_pdf_file(data_dir: str) -> List[Document]:
    """
    Loads all PDF files from the given directory.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Directory not found: {data_dir}")

    loader = DirectoryLoader(
        data_dir,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )

    documents = loader.load()

    if not documents:
        raise ValueError("No PDF files found in the specified directory.")

    return documents


# --------------------------------------------------
# Keep only minimal metadata
# --------------------------------------------------
def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """
    Reduces metadata to only essential fields.
    """
    minimal_docs: List[Document] = []

    for doc in docs:
        minimal_docs.append(
            Document(
                page_content=doc.page_content.strip(),
                metadata={
                    "source": doc.metadata.get("source", "unknown")
                }
            )
        )

    return minimal_docs


# --------------------------------------------------
# Split documents into chunks
# --------------------------------------------------
def text_split(extracted_data: List[Document]) -> List[Document]:
    """
    Splits documents into manageable chunks for embedding.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    split_docs = text_splitter.split_documents(extracted_data)

    if not split_docs:
        raise ValueError("Text splitting failed. No chunks created.")

    return split_docs


# --------------------------------------------------
# Embeddings (Free HuggingFace)
# --------------------------------------------------
def download_embeddings():
    """
    Returns HuggingFace embeddings.
    Downloads model on first run (~90MB).
    Works offline after first download.
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )


# Backwards compatibility
download_hugging_face_embeddings = download_embeddings