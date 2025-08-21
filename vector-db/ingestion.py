import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv(override=True)

if __name__ == "__main__":

    print("Vector DB Ingestion...")

    loader = TextLoader(
        "/Users/ajaypise/workspace/langchain/vector-db/medium_blog1.txt"
    )
    documents = loader.load()
    print(len(documents))

    text_splitter = CharacterTextSplitter(chunk_size=1500, chunk_overlap=0)
    splitted_documents = text_splitter.split_documents(documents=documents)
    document = splitted_documents[0]
    print(len(document.page_content))
    print(f"created {len(splitted_documents)} chunks..")

    embedding = OpenAIEmbeddings(api_key=os.environ.get("OPENAI_API_KEY"))

    PineconeVectorStore.from_documents(
        documents=splitted_documents,
        embedding=embedding,
        index_name=os.environ.get("PINECONE_INDEX_NAME"),
    )
