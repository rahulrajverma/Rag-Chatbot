import os
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def load_documents(data_folder: str = "Data") -> list:
    """
    Load all text documents from the Data folder.
    
    Args:
        data_folder: Path to the folder containing text files
        
    Returns:
        List of loaded documents
    """
    documents = []
    data_path = Path(data_folder)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data folder '{data_folder}' not found")
    
    # Load all .txt files from the Data folder
    txt_files = list(data_path.glob("*.txt"))
    
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in '{data_folder}'")
    
    print(f"Found {len(txt_files)} text file(s)")
    
    for txt_file in txt_files:
        print(f"Loading: {txt_file.name}")
        loader = TextLoader(str(txt_file), encoding="utf-8")
        docs = loader.load()
        documents.extend(docs)
    
    print(f"Loaded {len(documents)} document(s)\n")
    return documents


def chunk_documents(documents: list, chunk_size: int = 1000, chunk_overlap: int = 200) -> list:
    """
    Split documents into chunks using RecursiveCharacterTextSplitter.
    
    Args:
        documents: List of documents to chunk
        chunk_size: Size of each chunk in characters
        chunk_overlap: Overlap between chunks in characters
        
    Returns:
        List of document chunks
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks from documents")
    print(f"Chunk size range: {min(len(c.page_content) for c in chunks)} - {max(len(c.page_content) for c in chunks)} characters\n")
    
    return chunks


def create_faiss_index(chunks: list, embedding_model: str = "all-MiniLM-L6-v2", index_name: str = "faiss_index") -> FAISS:
    """
    Create a FAISS vector store from document chunks.
    
    Args:
        chunks: List of document chunks
        embedding_model: HuggingFace model for embeddings
        index_name: Name of the FAISS index directory
        
    Returns:
        FAISS vector store object
    """
    print(f"Using embedding model: {embedding_model}")
    print("Generating embeddings (this may take a moment)...")
    
    # Initialize embeddings using HuggingFace
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    
    # Create FAISS vector store from chunks
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Save the FAISS index locally
    vector_store.save_local(index_name)
    print(f"FAISS index saved as '{index_name}'\n")
    
    return vector_store


def upload_data_to_faiss(
    data_folder: str = "Data",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    embedding_model: str = "all-MiniLM-L6-v2",
    index_name: str = "faiss_index"
) -> FAISS:
    """
    Complete pipeline: load data, create chunks, and upload to FAISS.
    
    Args:
        data_folder: Path to the folder containing text files
        chunk_size: Size of each chunk in characters
        chunk_overlap: Overlap between chunks in characters
        embedding_model: HuggingFace model for embeddings
        index_name: Name of the FAISS index directory
        
    Returns:
        FAISS vector store object
    """
    print("Step 1: Loading documents...")
    documents = load_documents(data_folder)
    
    # Step 2: Create chunks
    print("Step 2: Creating chunks...")
    chunks = chunk_documents(documents, chunk_size, chunk_overlap)
    
    # Step 3: Create FAISS index
    print("Step 3: Creating FAISS index...")
    vector_store = create_faiss_index(chunks, embedding_model, index_name)
    
    print("=" * 60)
    print("RAG Data Upload Complete!")
    print("=" * 60)
    
    return vector_store


if __name__ == "__main__":
    # Run the upload pipeline
    vector_store = upload_data_to_faiss(
        data_folder="Data",
        chunk_size=1000,          
        chunk_overlap=200,        
        embedding_model="all-MiniLM-L6-v2",  
        index_name="faiss_index" 
    )
    
    # Example: Search the FAISS index
    print("\n" + "=" * 60)
    print("Testing the vector store...")
    print("=" * 60)
    
    query = "list of students"
    results = vector_store.similarity_search(query, k=3)
    
    print(f"\nQuery: '{query}'\n")
    
    print("Top 3 results:")
    for i, result in enumerate(results, 1):
        # print(f"\n{i}. Source: {result.metadata.get('source', 'Unknown')}")
        print(f"   Content: {result.page_content[:150]}...")
        print(f"   Similarity Score: {result.metadata.get('similarity_score', 'N/A')}")
