import os

from langchain_core.tools import StructuredTool
from typing import Literal
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langgraph.graph import StateGraph,END
from state import GraphState
from langgraph.prebuilt import ToolNode
from chains.define_category import category_definer_chain
from chains.define_intent import intent_classification_chain
from chains.define_priority import priority_definer_chain
from chains.fund_request_eval import financial_info_extractor_chain
from typing import Any, Dict

REFUND="refund_tool"
SEARCH_KB="search_kb_tool"
ASK_USER_FOR_FINANCIAL_INFO="ask_user_for_financial_info"

vector_store = PineconeVectorStore(
    index_name=os.getenv("INDEX_NAME"),
    embedding = GoogleGenerativeAIEmbeddings( model="gemini-embedding-2", google_api_key=os.environ["GOOGLE_API_KEY"],task_type="retrieval_document",
    output_dimensionality=1536)
)

retriever=vector_store.as_retriever(search_kwargs={"k": 1})

def refund_tool_node(refund_info: Literal["order_id", "email", "transaction_id"]):
    """This function creates a fund request based on the provided refund information."""
    
    # Here you would implement the logic to create a fund request using the provided refund information.
    # This is a placeholder implementation and should be replaced with actual logic to create a fund request.
    return {"message": f"Refund request created with the following information: {refund_info}"}


def search_kb_tool_node(state: GraphState)-> Dict[str, Any]:
    """This function searches the knowledge base for information related to the query."""
    docs=retriever.invoke(state["query"])
    return {"message": f"Search results for query: {state['query']} message: {docs}"}



def route_tool(state: GraphState):
    if state["intent"].lower()=="refund":
        res=financial_info_extractor_chain.invoke({"query": state["query"]})
        order_id=res.order_id
        email=res.email
        transaction_id=res.transaction_id
        if order_id.lower() != "no" and email.lower() != "no" and transaction_id.lower() != "no":
            return REFUND
        return ASK_USER_FOR_FINANCIAL_INFO
    elif state["intent"].lower()=="search_kb":
        return SEARCH_KB
    else:
        return END
    

def cat_define_node(state: GraphState)->dict[str,Any]:
    res=category_definer_chain.invoke({"query": state["query"]})
    category="other"
    if(res.Billing.lower()=="yes"):
        category="Billing"
    elif(res.Account_Acess.lower()=="yes"):
        category="Account_Acess"
    elif(res.Technical_Issue.lower()=="yes"):
        category="Technical_Issue"
    elif(res.Feature_Request.lower()=="yes"):
        category="Feature_Request"
    elif(res.Bug_Report.lower()=="yes"):
        category="Bug_Report"
    return {"category": category, "query": state["query"]}


def intent_define_node(state: GraphState)->dict[str,Any]:
    res=intent_classification_chain.invoke({"query": state["query"]})
    intent=res.intent
    return {"intent": intent, "query": state["query"]}

def priority_define_node(state: GraphState)->dict[str,Any]:
    res=priority_definer_chain.invoke({"query": state["query"], "category": state["category"]})
    priority="Low"
    if(res.Critical.lower()=="yes"):
        priority="Critical"
    elif(res.High.lower()=="yes"):
        priority="High"
    elif(res.Medium.lower()=="yes"):
        priority="Medium"
    elif(res.Low.lower()=="yes"):
        priority="Low"
    else:
        priority="Low"
    return {"priority": priority, "query": state["query"], "category": state["category"]}

def ask_user_for_financial_info(state: GraphState)->dict[str,Any]:
    return {"message": "Please provide order_id, email and transaction_id to process your refund request."}


WorkflowGraph=StateGraph(GraphState)
WorkflowGraph.add_node("category_define", cat_define_node)
WorkflowGraph.add_node("intent_define", intent_define_node)
WorkflowGraph.add_node("priority_define", priority_define_node)
WorkflowGraph.add_node(REFUND, refund_tool_node)
WorkflowGraph.add_node(SEARCH_KB, search_kb_tool_node)
WorkflowGraph.add_node(ASK_USER_FOR_FINANCIAL_INFO, ask_user_for_financial_info)


WorkflowGraph.add_edge("category_define", "priority_define")
WorkflowGraph.add_edge("priority_define", "intent_define")
WorkflowGraph.add_conditional_edges("intent_define",route_tool)

# WorkflowGraph.add_edge(ASK_USER_FOR_FINANCIAL_INFO, "intent_define")

WorkflowGraph.add_edge(REFUND, END)
WorkflowGraph.add_edge(SEARCH_KB, END)
WorkflowGraph.add_edge(ASK_USER_FOR_FINANCIAL_INFO, END)

WorkflowGraph.add_edge("intent_define", END)

WorkflowGraph.set_entry_point("category_define")

app=WorkflowGraph.compile()








