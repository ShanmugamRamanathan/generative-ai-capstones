# InsightForge

Business intelligence assistant for sales data.

## How it works
An LLM classifies the question intent, a custom retriever picks the matching Pandas statistics, and GPT-4o answers from that data with conversation history and charts.

## Run
1. `pip install -r ../requirements.txt`
2. Copy `../.env.example` to `.env` in this folder and add your OpenAI key.
3. Add `sales_data.csv` with columns Date, Product, Region, Sales, Customer_Age, Customer_Gender, Customer_Satisfaction.
4. `streamlit run app.py`
