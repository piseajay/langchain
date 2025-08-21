import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

load_dotenv(override=True)

if __name__ == "__main__":
    print("Retrieving Documents..")

    embedding = OpenAIEmbeddings()
    openai_llm = ChatOpenAI()

    query = "What are Vector Database Capabilities? only give points."
    chain = PromptTemplate.from_template(template=query) | openai_llm

    # Retrieving.....
    vectorstore = PineconeVectorStore(
        index_name=os.environ.get("PINECONE_INDEX_NAME"), embedding=embedding
    )

    chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    combine_docs_chain = create_stuff_documents_chain(
        llm=openai_llm, prompt=chat_prompt
    )
    
    retrieval_chain = create_retrieval_chain(
        retriever=vectorstore.as_retriever(), combine_docs_chain=combine_docs_chain
    )

    result = retrieval_chain.invoke(input={"input": query})

    print(result["answer"])
