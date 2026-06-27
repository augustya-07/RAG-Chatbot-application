from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv

load_dotenv()

docs = [
    Document(page_content="Gradient descent is an optimization algorithm used in machine learning."),
    Document(page_content="Gradient descent minimizes the loss function."),
    Document(page_content="Gradient descent is an optimization that minimizes the loss function."),
    Document(page_content="Neural networks use gradient descent for training."),
    Document(page_content="Support Vector Machines are supervised learning algorithms.")
]

embedding = HuggingFaceEmbeddings()

vector_store = Chroma.from_documents(docs, embedding)

retriever = vector_store.as_retriever()

llm = ChatMistralAI(model="mistral-small-latest")

multi_query_retriver = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm
)

response_docs = multi_query_retriver.invoke("What is gradient descent ?")

print("\n====Retrieved documents======")

for doc in response_docs:
    print(doc.page_content)