# InsightForge: AI Business Intelligence Assistant

Ask questions about sales data in plain English and get answers grounded in statistics computed with Pandas, with a chart where it helps.

## Architecture
```mermaid
flowchart LR
 Q[Question] --> I[GPT-4o intent classifier]
 I --> R[Custom retriever]
 D[(sales_data.csv)] --> K[Pandas knowledge base] --> R
 R --> G[GPT-4o insight prompt]
 H[Chat history] --> G
 G --> U[Streamlit answer and chart]
```

## Features
- Statistics by time, product, region, gender and age band
- Retrieves only the statistics relevant to the question
- Prompt tells the model to use the provided numbers only
- Answer checking with QAEvalChain in the notebook

## Tech stack
Python, LangChain, OpenAI GPT-4o, Pandas, Matplotlib, Streamlit

## Setup
```bash
git clone https://github.com/ShanmugamRamanathan/generative-ai-capstones.git
cd generative-ai-capstones
pip install -r requirements.txt
cp .env.example insightforge/.env    # add your OPENAI_API_KEY
cd insightforge
streamlit run app.py
```

## Data
Place `sales_data.csv` in this folder with these columns: `Date, Product, Region, Sales, Customer_Age, Customer_Gender, Customer_Satisfaction`.

## Example questions
- Which product generated the highest total revenue?
- How are sales looking across the regions?

## Limitations and next steps
- Retrieval is intent-based lookup, not vector search
- Evaluation covers only a sample question; a larger test set is needed
- Questions spanning two categories retrieve only one
