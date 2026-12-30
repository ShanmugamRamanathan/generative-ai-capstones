import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
from dotenv import load_dotenv

# --- FIX: Modern Import for OpenAI ---
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, PromptTemplate
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from langchain.chains import LLMChain

# --- 1. Page Configuration ---
st.set_page_config(page_title="InsightForge BI", page_icon="📊", layout="wide")
st.title("📊 InsightForge - AI Business Intelligence Assistant")

# --- 2. Environment & Secret Loading ---
load_dotenv()

# --- 3. Data Loading & Caching ---
@st.cache_data
def load_knowledge_base():
    df = pd.read_csv("sales_data.csv")
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.to_period('M').astype(str)
    df['Quarter'] = df['Date'].dt.to_period('Q').astype(str)
    df['Age_Band'] = pd.cut(df['Customer_Age'], bins=[0, 25, 40, 55, 100], labels=['<25', '26-40', '41-55', '55+'])
    
    # Build the dictionary
    kb = {}
    kb["stats_overall"] = {
        "total_sales_revenue": int(df["Sales"].sum()),
        "mean_sales": float(df["Sales"].mean()),
        "median_sales": float(df["Sales"].median()),
        "std_dev_sales": float(df["Sales"].std()),
        "total_transactions": len(df)
    }
    kb["sales_by_time"] = {
        "monthly": df.groupby("Month")["Sales"].sum().to_dict(),
        "quarterly": df.groupby("Quarter")["Sales"].sum().to_dict()
    }
    kb["sales_by_product"] = df.groupby("Product")["Sales"].agg(['sum', 'count']).to_dict(orient='index')
    kb["sales_by_region"] = df.groupby("Region")["Sales"].agg(['sum', 'count']).to_dict(orient='index')
    kb["customer_segmentation"] = {
        "by_gender": df.groupby("Customer_Gender")["Sales"].sum().to_dict(),
        "by_age_band": df.groupby("Age_Band")["Sales"].sum().to_dict()
    }
    return kb

# Initialize the KB in the app state
kb = load_knowledge_base()
st.sidebar.success("✅ Knowledge Base Loaded & Cached")

# --- 4. LangChain Routing & Generation Setup ---
response_schemas = [
    ResponseSchema(
        name="intent_key", 
        description="Must be exactly one of: 'stats_overall', 'sales_by_time', 'sales_by_product', 'sales_by_region', 'customer_segmentation'."
    )
]
output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
format_instructions = output_parser.get_format_instructions()

# Initialize models (Using the modern 'model' argument)
llm = ChatOpenAI(model="gpt-4o", temperature=0)
insight_llm = ChatOpenAI(model="gpt-4o", temperature=0.2)

# Intent Chain
intent_prompt = ChatPromptTemplate(
    messages=[
        SystemMessagePromptTemplate.from_template("You are a precise intent classification engine.\n\n{format_instructions}"),
        HumanMessagePromptTemplate.from_template("{question}")
    ],
    input_variables=["question"],
    partial_variables={"format_instructions": format_instructions}
)
intent_chain = LLMChain(llm=llm, prompt=intent_prompt)

# Insight Generation Chain
insight_prompt = PromptTemplate(
    input_variables=["context", "history", "question"], 
    template="""You are InsightForge, an expert AI BI Assistant.
Data Context: {context}
Conversation History: {history}
User Question: {question}

Instructions: Provide a clear business insight using ONLY the provided data. Do not hallucinate numbers."""
)
insight_chain = LLMChain(llm=insight_llm, prompt=insight_prompt)

# --- 5. Streamlit Conversational Memory ---
# Store history in session_state so it persists across script reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous chat messages and their associated charts
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "chart" in msg:
            st.pyplot(msg["chart"])

# --- 6. Dynamic Charting Function ---
def render_bar_chart(data_dict, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(6, 4))
    keys = list(data_dict.keys())
    
    # Handle both nested dicts (Region/Product) and flat dicts (Time)
    if isinstance(data_dict[keys[0]], dict):
        values = [v['sum'] for v in data_dict.values()]
    else:
        values = list(data_dict.values())
        
    ax.bar(keys, values, color='#4C72B0')
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig

# --- 7. Main Execution Flow ---
user_question = st.chat_input("Ask InsightForge about your sales data...")

if user_question:
    # Display user question
    st.chat_message("user").markdown(user_question)
    st.session_state.messages.append({"role": "user", "content": user_question})
    
    with st.chat_message("assistant"):
        with st.spinner("Analyzing data..."):
            # 1. Format history for the prompt (last 4 messages to keep context window clean)
            history_str = "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.messages[-4:]])
            
            # 2. Intent Routing
            try:
                raw_intent = intent_chain.run(question=user_question)
                intent = output_parser.parse(raw_intent)['intent_key']
            except Exception:
                intent = "stats_overall"
                
            # 3. Data Retrieval
            context_data = kb.get(intent, kb["stats_overall"])
            
            # 4. Insight Generation
            answer = insight_chain.run(context=context_data, history=history_str, question=user_question)
            st.markdown(answer)
            
            # 5. Dynamic Visualization Routing
            fig = None
            if intent == "sales_by_region":
                fig = render_bar_chart(kb["sales_by_region"], "Revenue by Region", "Region", "Total Revenue ($)")
                st.pyplot(fig)
            elif intent == "sales_by_product":
                fig = render_bar_chart(kb["sales_by_product"], "Revenue by Product", "Product", "Total Revenue ($)")
                st.pyplot(fig)
            elif intent == "sales_by_time":
                fig = render_bar_chart(kb["sales_by_time"]["monthly"], "Monthly Revenue", "Month", "Total Revenue ($)")
                st.pyplot(fig)
            
            # Save the response and chart to memory state
            msg_data = {"role": "assistant", "content": answer}
            if fig:
                msg_data["chart"] = fig
            st.session_state.messages.append(msg_data)
