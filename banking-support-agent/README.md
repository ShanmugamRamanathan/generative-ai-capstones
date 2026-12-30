# Banking Customer Support Agent

A LangGraph workflow that classifies customer messages and sends each to the right handler.

## Architecture
```mermaid
flowchart LR
 M[Customer message] --> C{Classifier: GPT-4o}
 C -->|positive| P[Thank-you reply]
 C -->|negative| N[Create ticket]
 C -->|query| Q[Look up ticket]
 N --> DB[(SQLite)]
 Q --> DB
```

## Features
- Structured classifier output with Pydantic
- Creates 6-digit tickets for complaints
- Status lookup limited to the entered customer name
- Agent log shown in the sidebar

## Tech stack
Python, LangGraph, OpenAI GPT-4o, Pydantic, SQLite, Streamlit

## Setup
```bash
git clone https://github.com/ShanmugamRamanathan/generative-ai-capstones.git
cd generative-ai-capstones
pip install -r requirements.txt
cp .env.example banking-support-agent/.env    # add your OPENAI_API_KEY
cd banking-support-agent
streamlit run app.py
```

## Examples
| Message | Route |
|---|---|
| "Great customer service yesterday, thanks." | Positive feedback |
| "My transfer failed and I need my money back now." | New ticket |
| "Can you check ticket number 100001?" | Status lookup |

In the notebook test, 6 of 6 labelled messages were routed correctly. This is a very small test set.

## Limitations and next steps
- A typed name is not authentication
- Replies are fixed templates
- No ticket history screen in the app yet
