"""loads a text document with the help of 'TextLoader' document loader, and 
then creatin chunks by splitting by using CharacterTextSplitter"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator= "",
    chunk_size = 500,
    chunk_overlap = 1
)

data = TextLoader(r"C:\Users\shubh\OneDrive\Desktop\RagProject_1\document loaders\notes.txt",encoding="utf-8")

docs = data.load()

chunks = splitter.split_documents(docs)

for i in chunks:
    print(i.page_content)