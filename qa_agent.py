import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import MessagesState, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, SystemMessage

# Load env
load_dotenv()

# LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.5
)

# 🔹 System Prompt (AGENT BEHAVIOR)
SYSTEM_PROMPT = """
You are a smart, friendly AI assistant.
Answer user questions clearly and simply.
If you don't know something, say honestly.
"""

# Agent function
def qa_agent(state: MessagesState):
    messages = state["messages"]
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = llm.invoke(messages)
    return {"messages": [response]}

# Graph
graph = StateGraph(MessagesState)
graph.add_node("qa_agent", qa_agent)
graph.set_entry_point("qa_agent")

memory = MemorySaver()
app = graph.compile(checkpointer=memory)

# 🔹 Run loop
if __name__ == "__main__":
    print("🤖 AI Agent started (type 'exit' to stop)\n")

    thread_id = "user_1"

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break

        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config={"configurable": {"thread_id": thread_id}},
        )

        print("AI:", result["messages"][-1].content)
