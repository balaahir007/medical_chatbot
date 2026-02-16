from dotenv import load_dotenv
import os
from src.helper import load_pdf_file, filter_to_minimal_docs, text_split, download_embeddings
from pinecone import Pinecone
from pinecone import ServerlessSpec
from langchain_pinecone import PineconeVectorStore

load_dotenv()

# Validate env vars
PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
missing = [name for name, val in (
    ('PINECONE_API_KEY', PINECONE_API_KEY),
) if not val]
if missing:
    raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

extracted_data = load_pdf_file('data/')
filter_data = filter_to_minimal_docs(extracted_data)
text_chunks = text_split(filter_data)

embeddings = download_embeddings()

pinecone_api_key = PINECONE_API_KEY
pc = Pinecone(api_key=pinecone_api_key)

index_name = "medical-chatbot"

# Using free HuggingFace embeddings (dimension 384)
dimension = 384

# Delete index if it exists (to avoid dimension mismatches)
if pc.has_index(index_name):
    pc.delete_index(index_name)

# Create index with correct dimension
pc.create_index(
    name=index_name,
    dimension=dimension,
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
)

index = pc.Index(index_name)

docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    index_name=index_name,
    embedding=embeddings,
)