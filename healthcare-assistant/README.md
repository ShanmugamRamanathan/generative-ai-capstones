# Agentic Healthcare Assistant

A demo assistant that plans multi-step requests: patient history, appointment booking and medical literature search. **Not for clinical use.**

## Architecture
```mermaid
flowchart LR
 U[Request] --> P[Planner]
 P --> H[Patient context: summary or FAISS]
 H --> B[Booking: SQLite]
 B --> S[PubMed search]
 S --> V[Validator] --> A[Response]
```

## Features
- Breaks a request into ordered sub-tasks
- Direct summary lookup, or vector search for a long record
- Specialty-aware slot booking
- Conversation memory for follow-up requests
- Streamlit tabs for chat, booking, validation, evaluation and logs

## Tech stack
Python, LangGraph, OpenAI GPT-4o and embeddings, FAISS, SQLite, PubMed API, Streamlit

## Setup
```bash
git clone https://github.com/ShanmugamRamanathan/generative-ai-capstones.git
cd generative-ai-capstones
pip install -r requirements.txt
cp .env.example healthcare-assistant/.env    # add your OPENAI_API_KEY
cd healthcare-assistant
streamlit run app.py
```

## Data (not included)
Add `records.xlsx` (`Phone_number, Email, Name, Age, Gender, Summary`) and the sample report PDFs named in `healthcare_agent_core.py`. Use made-up data only.

## Example
> Book a nephrologist for Daniel Sample and find current CKD treatment guidelines.

## Limitations and next steps
- Booking and planner routing tests each passed 2 of 3 cases
- The groundedness check did not pass; the judge needs the booking result as context
- Only one patient uses vector retrieval, chosen by name
