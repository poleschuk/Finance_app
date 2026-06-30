from typing import TypedDict, Annotated, List, Dict
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from financial_ai.RAG.search.web_search import WebSearch

web_search = WebSearch()

class FinancialState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    portfolio: Dict[str, float]
    trade_history: List[Dict]
    investment_plan: str


@tool
def search_web_for_news(company_name: str) -> str:
    """Search the web for recent news about a specific company."""
    return web_search.get_news_about_company(company_name)


@tool
def get_stock_price(ticker: str) -> str:
    """Get the current stock price for a given ticker."""
    return web_search.get_stock_price(ticker)


@tool
def execute_trade(ticker: str, action: str, amount: float) -> str:
    """Execute a buy or sell order and update the portfolio."""
    return f"Successfully executed {action} of {amount} shares of {ticker}."


tools = [search_web_for_news, get_stock_price, execute_trade]
llm = ChatOllama(model="gemma4:e4b", temperature=0)
llm_with_tools = llm.bind_tools(tools)


def financial_advisor_node(state: FinancialState):
    system_prompt = SystemMessage(content=f"""
    You are an expert AI Financial Advisor. 
    You have access to web search and stock market data.

    USER CONTEXT:
    Current Portfolio: {state.get('portfolio', {})}
    Trade History: {state.get('trade_history', [])}
    Long-Term Plan: {state.get('investment_plan', 'None established yet.')}

    Always consider their current holdings before advising a buy or sell.
    """)

    messages_to_process = [system_prompt] + state["messages"]
    response = llm_with_tools.invoke(messages_to_process)

    return {"messages": [response]}

builder = StateGraph(FinancialState)
builder.add_node("advisor", financial_advisor_node)
builder.add_node("tools", ToolNode(tools))


def should_continue(state: FinancialState) -> str:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END


builder.set_entry_point("advisor")
builder.add_conditional_edges("advisor", should_continue)
builder.add_edge("tools", "advisor")

memory = MemorySaver()
trading_graph = builder.compile(checkpointer=memory)

class TradingAgent:
    def __init__(self, graph: StateGraph=trading_graph):
        self.graph = graph

    def run_trading_agent(self, inputs, thread_config):
        final_messages = []
        for event in self.graph.stream(inputs, config=thread_config, stream_mode="values"):
            if "messages" in event:
                final_messages = event["messages"]
        return final_messages

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "user_123"}}

    initial_input = {
        "messages": [HumanMessage(content="I have $5000 in cash. Should I buy AAPL based on today's news?")],
        "portfolio": {"CASH": 5000.0},
        "trade_history": [],
        "investment_plan": "Growth focused, medium risk."
    }

    for event in trading_graph.stream(initial_input, config=config, stream_mode="values"):
        last_message = event["messages"][-1]
        last_message.pretty_print()