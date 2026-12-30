# Banking Support Agent

LangGraph workflow for customer messages.

## How it works
A classifier routes to positive feedback, complaint (creates a 6-digit ticket) or status query. Lookups are limited to the entered customer name. This is a demo, not real authentication.

## Run
1. `pip install -r ../requirements.txt`
2. Copy `../.env.example` to `.env` in this folder and add your OpenAI key.
3. No data file needed; the database is created on first run.
4. `streamlit run app.py`
