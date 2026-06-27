from langchain_community.retrievers import ArxivRetriever

retriever = ArxivRetriever(
    load_max_docs=2,
    load_all_available_meta=True
)

#query arxiv
docs = retriever.invoke("large Language models")

# Print results

for i , doc in enumerate(docs):
    print(f"\nResult {i+1}")
    print("Title:", doc.metadata.get("Title"))
    print("Author:", doc.metadata.get("Authors"))
    print("Summary:", doc.page_content)