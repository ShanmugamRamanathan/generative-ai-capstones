# Agentic Healthcare Assistant

Demo assistant using sample patients. Not for clinical use.

## How it works
A planner splits the request into patient history, booking and PubMed search tasks, with FAISS retrieval, conversation memory and a validator step.

## Run
1. `pip install -r ../requirements.txt`
2. Copy `../.env.example` to `.env` in this folder and add your OpenAI key.
3. Add your own sample `records.xlsx` and patient report PDFs; names must match those in `healthcare_agent_core.py`.
4. `streamlit run app.py`
