import os
from dotenv import load_dotenv
from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate


load_dotenv()

def main():
    print("Hello from langchain-course!")    
    print("your OpenAI_API_KEY is:", os.environ.get("OpenAI_API_KEY"))

if __name__ == "__main__":
    main()
