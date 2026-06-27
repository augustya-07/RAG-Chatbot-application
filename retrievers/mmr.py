from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings


docs = [
    Document(page_content="Gradient descent is an optimization algorithm used in machine learning."),
    Document(page_content="Gradient descent minimizes the loss function."),
    Document(page_content="Gradient descent is an optimization that minimizes the loss function."),
    Document(page_content="Neural networks use gradient descent for training."),
    Document(page_content="Support Vector Machines are supervised learning algorithms.")
]

embeddings = HuggingFaceEmbeddings()

vector_store = Chroma.from_documents(docs, embeddings)

similarity_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

similarity_docs = similarity_retriever.invoke("what is gradient descent")

print("\n===== Similarity Search Results ======")

for doc in similarity_docs:
    print(doc.page_content)

mmr_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k":3}
)

mmr_docs = mmr_retriever.invoke("What is gradient descent ?")

print("\n==== MMR results =====\n")

for doc in mmr_docs:
    print(doc.page_content)