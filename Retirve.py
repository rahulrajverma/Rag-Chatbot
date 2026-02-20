from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# make a function ---> querry ---> top 3 documents

def retrive(querry,k=3):
    
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

    docs = db.similarity_search(querry, k=k)

    content = ""
    for doc in docs:
        content += doc.page_content + "\n"
    
    return content

# print(retrive("What is the capital of France?"))
