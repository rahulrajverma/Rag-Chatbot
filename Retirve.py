from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# make a function ---> querry ---> top 3 documents

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

querry = "list of students"

docs = db.similarity_search(querry, k=3)

# print(docs)

for doc in docs:
    print(doc.page_content)
    
