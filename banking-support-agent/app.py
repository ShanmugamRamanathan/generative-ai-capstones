import streamlit as st
from dotenv import load_dotenv
import sqlite3
import re
from datetime import datetime
from typing import TypedDict, List
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

# ==========================================
# 1. GRAPH BACKEND LOGIC
# ==========================================
class AgentState(TypedDict):
    user_message: str
    customer_name: str
    classification: str
    ticket_number: str
    response: str
    log: List[str]

class ClassificationOutput(BaseModel):
    category: str = Field(description="Must be exactly one of: 'positive_feedback', 'negative_feedback', 'query'")

load_dotenv()
llm = ChatOpenAI(model="gpt-4o", temperature=0)

system_prompt = """You are an expert routing classifier for a bank's customer support system.
Analyze the customer's message and classify it into EXACTLY ONE of these three categories:

- 'positive_feedback': Praise, gratitude, compliments.
- 'negative_feedback': Complaints, account issues, lost cards, or bad experiences. (NOTE: If a customer reports an issue but also asks a question about it, route it here).
- 'query': ONLY for checking the status of an EXISTING ticket, or general bank information (like hours or locations). Do not use this for account issues."""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("user", "Customer Name: {customer_name}\nMessage: {user_message}")
])
classifier_chain = prompt | llm.with_structured_output(ClassificationOutput)

def init_db():
    conn = sqlite3.connect('support_tickets.db')
    conn.execute("CREATE TABLE IF NOT EXISTS support_tickets (ticket_number INTEGER PRIMARY KEY AUTOINCREMENT, customer_name TEXT, issue TEXT, status TEXT, created_at TIMESTAMP)")
    # start numbering so every ticket has 6 digits
    conn.execute("INSERT INTO sqlite_sequence (name, seq) SELECT 'support_tickets', 100000 WHERE NOT EXISTS (SELECT 1 FROM sqlite_sequence WHERE name = 'support_tickets')")
    conn.commit()
    conn.close()

init_db()

def classify_message_node(state: AgentState) -> dict:
    result = classifier_chain.invoke({"customer_name": state.get("customer_name", "Customer"), "user_message": state["user_message"]})
    return {"classification": result.category, "log": state.get("log", []) + [f"Classifier Node: Routed to '{result.category}'"]}

def handle_positive_feedback_node(state: AgentState) -> dict:
    name = state.get("customer_name", "Customer")
    return {"response": f"Thank you for your kind words, {name}! We're delighted to assist you.", "log": state.get("log", []) + ["Positive Node: Generated thank you."]}

def handle_negative_feedback_node(state: AgentState) -> dict:
    name = state.get("customer_name", "Customer")
    conn = sqlite3.connect('support_tickets.db')
    cursor = conn.cursor()
    cursor.execute('''INSERT INTO support_tickets (customer_name, issue, status, created_at) VALUES (?, ?, ?, ?)''', 
                   (name, state["user_message"], 'Unresolved', datetime.now().isoformat()))
    conn.commit()
    new_ticket = str(cursor.lastrowid)
    conn.close()
    return {"response": f"We are so sorry you experienced this, {name}. We have logged your issue. Your reference ticket number is {new_ticket}.", "log": state.get("log", []) + [f"Negative Node: Created ticket {new_ticket}"]}

def handle_query_node(state: AgentState) -> dict:
    name = state.get("customer_name", "Customer")
    match = re.search(r'\b\d{6}\b', state["user_message"])
    if not match:
        return {"response": f"I couldn't find a 6-digit ticket number, {name}. Please provide it or describe your issue.", "log": state.get("log", []) + ["Query Node: No ticket provided."]}
    
    ticket = match.group(0)
    conn = sqlite3.connect('support_tickets.db')
    cursor = conn.cursor()
    cursor.execute("SELECT customer_name, status FROM support_tickets WHERE ticket_number = ? AND customer_name = ?", (ticket, state.get("customer_name", "")))
    result = cursor.fetchone()
    conn.close()
    
    if result:
        return {"response": f"Hello {result[0]}, the current status of your ticket #{ticket} is: {result[1]}.", "log": state.get("log", []) + [f"Query Node: Found ticket {ticket}."]}
    else:
        return {"response": f"We couldn't find ticket #{ticket}, {name}. Please verify it.", "log": state.get("log", []) + [f"Query Node: Ticket {ticket} not found."]}

def route_classification(state: AgentState) -> str:
    return state["classification"] + "_node" if state["classification"] in ["positive_feedback", "negative_feedback"] else "query_node"

workflow = StateGraph(AgentState)
workflow.add_node("classifier_node", classify_message_node)
workflow.add_node("positive_feedback_node", handle_positive_feedback_node)
workflow.add_node("negative_feedback_node", handle_negative_feedback_node)
workflow.add_node("query_node", handle_query_node)
workflow.add_edge(START, "classifier_node")
workflow.add_conditional_edges("classifier_node", route_classification, {
    "positive_feedback_node": "positive_feedback_node",
    "negative_feedback_node": "negative_feedback_node",
    "query_node": "query_node"
})
workflow.add_edge("positive_feedback_node", END)
workflow.add_edge("negative_feedback_node", END)
workflow.add_edge("query_node", END)
app_graph = workflow.compile()

# ==========================================
# 2. STREAMLIT FRONTEND
# ==========================================
st.set_page_config(page_title="Bank Support Agent", page_icon="🏦")
st.title("🏦 AI Customer Support Agent")

# Sidebar for configuration
with st.sidebar:
    st.header("Session Setup")
    customer_name = st.text_input("Your Name", value="Thaila")
    st.divider()
    st.caption("Agent Logs will appear here during execution:")
    log_container = st.empty()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("How can we help you today?"):
    # Add user message to chat state
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Run the LangGraph State Machine
    with st.spinner("Agent is thinking..."):
        initial_state = {"user_message": prompt, "customer_name": customer_name, "classification": "", "ticket_number": "", "response": "", "log": []}
        final_state = app_graph.invoke(initial_state)
        
        # Display the response
        response = final_state["response"]
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)
        
        # Update sidebar logs
        with log_container.container():
            for log_entry in final_state["log"]:
                st.info(log_entry)
