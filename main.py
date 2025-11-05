import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import PromptTemplate
load_dotenv()

from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

if __name__ == "__main__":

    print("Starting retrieval chain process...")

    embeddings = OpenAIEmbeddings(
        openai_api_key=os.getenv("OPENAI_API_KEY"), 
        model="text-embedding-3-small",
        dimensions=512
    )
    llm = ChatOpenAI()

    query = "Is vector database related to ANN search algorithms"
    chain = PromptTemplate.from_template(template=query) | llm 
    result = chain.invoke(input={})
    print("Answer without RAG: \n" + str(result.content)) #result without RAG 


    vectorstore = PineconeVectorStore(embedding=embeddings, index_name=os.getenv("INDEX_NAME"))
    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    combine_docs_chain = create_stuff_documents_chain(llm , retrieval_qa_chat_prompt)
    retrieval_chain = create_retrieval_chain(
        retriever=vectorstore.as_retriever(),
        combine_docs_chain=combine_docs_chain,
    )

    result_rag = retrieval_chain.invoke(input={"input": query})
    print("Answer from RAG: \n" +result_rag["answer"]) #result with RAG


# Here's how it works:

# Line 28: You create the vectorstore object, but this just establishes the connection - no actual database call yet.

# Line 30-34: You create the retrieval_chain which includes vectorstore.as_retriever(), but this is still just setup.

# Line 34: When you call retrieval_chain.invoke(), this triggers the actual vector database operations:

# The query gets embedded using your OpenAI embeddings
# The embedded query vector is sent to Pinecone to perform similarity search
# Pinecone returns the most similar document chunks
# Those chunks are then passed to the LLM along with your query
# So the vector DB call happens behind the scenes when the retrieval chain is invoked. The retrieval_chain internally handles:

# Converting your text query to embeddings
# Querying Pinecone with those embeddings
# Retrieving relevant documents
# Combining those documents with your original query for the LLM