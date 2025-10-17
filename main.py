# Example of a ReAct agent 
from dotenv import load_dotenv
from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch



tools = [TavilySearch()]

llm = ChatOpenAI(model="gpt-4")
react_prompt = hub.pull("hwchase17/react")

agent=create_react_agent(llm, tools, prompt=react_prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
chain = agent_executor


load_dotenv()


def main():
    result = chain.invoke(input ={"input": "Search 3 job postings for an AI engineer in the bay area on linkedIn and list their details"})

    print("Hello from langchain-course!")
    

if __name__ == "__main__":
    main()
