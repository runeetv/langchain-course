import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

if __name__ == "__main__":

    print("Starting data ingestion process...")
    loader = TextLoader("mediumblog1.txt" , encoding="utf8")
    documents = loader.load()
    print("Loaded documents:")


    print("splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    print (f"created {len(texts)} chunks of data")

    embeddings = OpenAIEmbeddings( openai_api_key=os.getenv("OPENAI_API_KEY") , model="text-embedding-3-small" , dimensions=512 )
    print("created embeddings")

    PineconeVectorStore.from_documents(texts, embeddings, index_name=os.getenv("INDEX_NAME"))
    print("uploaded to Pinecone vector store")

    print("end")

    