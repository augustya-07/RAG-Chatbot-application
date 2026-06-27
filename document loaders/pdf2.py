"""loads a pdf document with the help of 'Pypdf' document loader, and 
then creatin chunks by splitting by using RecursiveCharacterTextSplitter"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=3
)

data = PyPDFLoader(r"C:\Users\shubh\OneDrive\Desktop\RagProject_1\document loaders\GRU.pdf")

docs = data.load()

chunks = splitter.split_documents(docs)
#len(chunks) // 48
print(len(chunks))
print(chunks[0].page_content) 