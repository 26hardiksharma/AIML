from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import ToolNode
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
import asyncio

load_dotenv()

async def main():
    client = MultiServerMCPClient(
        {
            "math":{
                "command":"python",
                "args":["mathserver.py"],
                "transport":"stdio"
            },

            "weather": {
                "url":"http://localhost:8000/mcp",
                "transport":"streamable_http"
            }
        }
    )
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
    tools = await client.get_tools()

    llm = ChatGroq(model = "llama-3.3-70b-versatile")
    agent = llm.bind_tools(tools=tools)

    response = await agent.invoke({
        "messages": [{"role":"user","content":"What is (3+5)*12 ? Also what is the Weather in Delhi?"}]
    })

    print(response["messages"][-1].content)

asyncio.run(main())