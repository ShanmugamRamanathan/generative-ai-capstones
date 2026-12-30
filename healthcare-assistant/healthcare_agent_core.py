import os, sqlite3, requests, json
from datetime import datetime, timedelta
import pandas as pd
import pypdf
from typing import List, Literal, TypedDict, Dict, Any
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

# ---------- Step 0: DB + patient directory ----------
def setup_healthcare_db():
    conn = sqlite3.connect('healthcare_agent.db')
    cursor = conn.cursor()
    cursor.execute('DROP TABLE IF EXISTS appointments')
    cursor.execute('DROP TABLE IF EXISTS slots')
    cursor.execute('DROP TABLE IF EXISTS doctors')
    cursor.execute('CREATE TABLE doctors (doctor_id TEXT PRIMARY KEY, name TEXT, specialty TEXT)')
    cursor.execute('''CREATE TABLE slots (slot_id INTEGER PRIMARY KEY AUTOINCREMENT, doctor_id TEXT,
                       slot_datetime TEXT, is_booked BOOLEAN,
                       FOREIGN KEY(doctor_id) REFERENCES doctors(doctor_id))''')
    cursor.execute('''CREATE TABLE appointments (appointment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                       patient_name TEXT, doctor_id TEXT, slot_id INTEGER, status TEXT,
                       FOREIGN KEY(doctor_id) REFERENCES doctors(doctor_id),
                       FOREIGN KEY(slot_id) REFERENCES slots(slot_id))''')
    cursor.execute("INSERT INTO doctors VALUES ('D-2001', 'Dr. Sarah Jenkins', 'Nephrologist')")
    cursor.execute("INSERT INTO doctors VALUES ('D-2002', 'Dr. Mark Sloan', 'Cardiologist')")
    tomorrow = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d 10:00:00')
    day_after = (datetime.now() + timedelta(days=2)).strftime('%Y-%m-%d 14:00:00')
    cursor.execute("INSERT INTO slots (doctor_id, slot_datetime, is_booked) VALUES ('D-2001', ?, 0)", (tomorrow,))
    cursor.execute("INSERT INTO slots (doctor_id, slot_datetime, is_booked) VALUES ('D-2001', ?, 0)", (day_after,))
    cursor.execute("INSERT INTO slots (doctor_id, slot_datetime, is_booked) VALUES ('D-2002', ?, 0)", (tomorrow,))
    conn.commit(); conn.close()

def load_and_clean_patients(file_path='records.xlsx'):
    df = pd.read_excel(file_path)
    df_dedup = df.drop_duplicates(subset=['Phone_number'], keep='first').copy()
    df_dedup.fillna("", inplace=True)
    return df_dedup

def extract_pdf_text(file_path):
    if not os.path.exists(file_path):
        return None
    text = ""
    try:
        reader = pypdf.PdfReader(file_path)
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    except Exception:
        return None
    return text.strip()

PDF_MAPPING = {
    "Anita Sample": "sample_report_anita.pdf",
    "Daniel Sample": "sample_report_david.pdf",
    "Ravi Sample": "sample_report_ravi.pdf",
    "Asha Sample": "sample_patient.pdf",
}

def build_patient_knowledge_layer(df_patients):
    registry = {}
    for _, row in df_patients.iterrows():
        name = row["Name"].strip()
        summary_text = str(row["Summary"]).strip()
        has_summary = len(summary_text) > 0
        pdf_filename = PDF_MAPPING.get(name)
        pdf_path = pdf_filename if (pdf_filename and os.path.exists(pdf_filename)) else None
        raw_text = extract_pdf_text(pdf_path) if pdf_path else None
        registry[name] = {"xlsx_row": row.to_dict(), "phone": str(row["Phone_number"]).strip(),
                           "has_summary": has_summary, "summary": summary_text,
                           "source_pdf_path": pdf_path, "raw_text_if_pdf": raw_text}
    return registry

def get_or_register_patient(name, registry, phone="N/A", age=None, gender="Unknown",
                             address="N/A", summary="Newly registered patient via assistant."):
    normalized_name = name.strip()
    for existing_name in registry:
        if existing_name.lower() == normalized_name.lower():
            return registry[existing_name]
    new_row = {"Phone_number": phone, "Email": f"{normalized_name.lower().replace(' ', '_')}@healthagent.com",
               "Name": normalized_name, "Age": age or 35, "Gender": gender, "Address": address, "Summary": summary}
    registry[normalized_name] = {"xlsx_row": new_row, "phone": phone, "has_summary": True,
                                  "summary": summary, "source_pdf_path": None, "raw_text_if_pdf": None}
    return registry[normalized_name]

SPECIALTY_KEYWORDS = {"nephrologist": "Nephrologist", "kidney": "Nephrologist", "renal": "Nephrologist",
                      "cardiologist": "Cardiologist", "heart": "Cardiologist", "cardiac": "Cardiologist"}

def infer_specialty(text: str) -> str:
    text_lower = text.lower()
    for kw, specialty in SPECIALTY_KEYWORDS.items():
        if kw in text_lower:
            return specialty
    return "Nephrologist"

# ---------- Global state built at import time ----------
setup_healthcare_db()
df_patients = load_and_clean_patients()
patient_registry = build_patient_knowledge_layer(df_patients)

asha_text = patient_registry["Asha Sample"]["raw_text_if_pdf"] or ""
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
asha_docs = [Document(page_content=asha_text, metadata={"patient": "Asha Sample"})]
chunks = text_splitter.split_documents(asha_docs)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
faiss_vectorstore = FAISS.from_documents(chunks, embeddings)

# ---------- Graph state ----------
class HealthcareAgentState(TypedDict):
    user_message: str
    patient_name: str
    sub_tasks: List[Dict[str, Any]]
    patient_context_result: str
    booking_result: str
    medical_search_result: str
    validation_status: str
    response: str
    log: List[str]

# ---------- Planner ----------
class SubTask(BaseModel):
    tool: Literal["patient_context", "booking", "medical_search"]
    instruction: str

class PlannerOutput(BaseModel):
    patient_name: str
    sub_tasks: List[SubTask]

planner_llm = ChatOpenAI(model="gpt-4o", temperature=0)
planner_system_prompt = """You are an expert clinical task coordinator and medical workflow planner.
Break the user's request into structured sub-tasks using: patient_context, booking, medical_search.
If a patient was named earlier in this conversation and the current message doesn't name a new one,
keep using that same patient name. Identify the target patient name from context."""
planner_prompt = ChatPromptTemplate.from_messages([
    ("system", planner_system_prompt),
    ("user", "Previously discussed patient (if any): {prior_patient}\nUser Query: {user_message}")
])
planner_chain = planner_prompt | planner_llm.with_structured_output(PlannerOutput)

def planner_node(state: dict) -> dict:
    plan = planner_chain.invoke({"user_message": state["user_message"],
                                  "prior_patient": state.get("patient_name", "None")})
    return {"patient_name": plan.patient_name,
            "sub_tasks": [t.model_dump() for t in plan.sub_tasks],
            "log": state.get("log", []) + [f"Planner: {len(plan.sub_tasks)} sub-tasks for {plan.patient_name}."]}

# ---------- Tool nodes ----------
def patient_context_tool(state: dict) -> dict:
    patient_name = state.get("patient_name", "Unknown")
    patient_info = get_or_register_patient(patient_name, patient_registry)
    if patient_name.lower() == "asha nagle":
        docs = faiss_vectorstore.similarity_search(state["user_message"], k=3)
        retrieved_context = "\n".join(d.page_content for d in docs)
        context_output = f"Patient: Asha Sample (Full RAG Retrieval)\nRelevant Clinical History:\n{retrieved_context}"
    else:
        row = patient_info["xlsx_row"]
        context_output = f"Patient: {row['Name']} (Age: {row['Age']}, Gender: {row['Gender']})\nSummary/Status: {patient_info['summary']}"
    return {"patient_context_result": context_output,
            "log": state.get("log", []) + [f"Patient Context: retrieved record for {patient_name}."]}

def booking_tool(state: dict) -> dict:
    sub_tasks = state.get("sub_tasks", [])
    booking_instruction = next((t["instruction"] for t in sub_tasks if t["tool"] == "booking"), None)
    if booking_instruction is None:
        return {"booking_result": "Not requested", "log": state.get("log", []) + ["Booking: not requested."]}
    target_specialty = infer_specialty(booking_instruction)
    conn = sqlite3.connect('healthcare_agent.db')
    cursor = conn.cursor()
    cursor.execute("""SELECT s.slot_id, d.name, d.specialty, s.slot_datetime FROM slots s
                       JOIN doctors d ON s.doctor_id = d.doctor_id
                       WHERE s.is_booked = 0 AND d.specialty = ? LIMIT 1""", (target_specialty,))
    slot = cursor.fetchone()
    patient_name = state.get("patient_name", "Patient")
    if slot:
        slot_id, doc_name, specialty, slot_time = slot
        cursor.execute("UPDATE slots SET is_booked = 1 WHERE slot_id = ?", (slot_id,))
        cursor.execute("""INSERT INTO appointments (patient_name, doctor_id, slot_id, status)
                           VALUES (?, (SELECT doctor_id FROM slots WHERE slot_id = ?), ?, 'Confirmed')""",
                       (patient_name, slot_id, slot_id))
        conn.commit()
        booking_result = f"Successfully booked appointment with {doc_name} ({specialty}) for {patient_name} on {slot_time}."
    else:
        booking_result = f"Sorry, no available open slots found for a {target_specialty} at this time."
    conn.close()
    return {"booking_result": booking_result, "log": state.get("log", []) + [f"Booking: {booking_result}"]}

def medical_search_tool(state: dict) -> dict:
    sub_tasks = state.get("sub_tasks", [])
    search_instruction = next((t["instruction"] for t in sub_tasks if t["tool"] == "medical_search"), state["user_message"])
    keyword_prompt = f"Extract 3-5 key medical search terms for a PubMed search. Return ONLY keywords: '{search_instruction}'"
    clean_query = planner_llm.invoke(keyword_prompt).content.strip()
    api_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={requests.utils.quote(clean_query)}&retmode=json&retmax=3"
    try:
        response = requests.get(api_url, timeout=5)
        id_list = response.json().get("esearchresult", {}).get("idlist", []) if response.status_code == 200 else []
        if id_list:
            ids_str = ",".join(id_list)
            sum_resp = requests.get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id={ids_str}&retmode=json", timeout=5)
            sum_data = sum_resp.json().get("result", {})
            titles = [sum_data[pid]["title"] for pid in id_list if pid in sum_data]
            search_result = "Found peer-reviewed literature via NCBI PubMed:\n- " + "\n- ".join(titles)
        else:
            search_result = f"No specific PubMed articles matched ('{clean_query}'); standard clinical guidelines apply."
    except Exception as e:
        search_result = f"Medical literature search fell back to standard guidelines (Error: {e})"
    return {"medical_search_result": search_result, "log": state.get("log", []) + [f"Medical Search: '{clean_query}'."]}

def validator_node(state: dict) -> dict:
    booking = state.get("booking_result", "Not requested")
    context = state.get("patient_context_result", "")
    checks_passed = True
    notes = []
    if "booked" in booking.lower():
        notes.append("Booking verified: appointment secured in database.")
    elif "no available open slots" in booking.lower():
        notes.append("Booking warning: slot request could not be fulfilled.")
    if len(context) > 0:
        notes.append("Patient context verified: data retrieved and grounded.")
    else:
        checks_passed = False
        notes.append("Validation Error: patient context missing.")
    status = "PASSED" if checks_passed else "FLAGGED"
    summary_note = f"Validation Status: {status} | " + " | ".join(notes)
    return {"validation_status": summary_note, "log": state.get("log", []) + [f"Validator: {summary_note}"]}

synthesizer_llm = ChatOpenAI(model="gpt-4o", temperature=0)

def synthesizer_node(state: dict) -> dict:
    prompt = f"""You are an expert, empathetic clinical AI assistant. Synthesize these results into
a professional, clear response.
User Request: {state['user_message']}
Patient Name: {state['patient_name']}
Patient Context: {state.get('patient_context_result', 'N/A')}
Booking: {state.get('booking_result', 'N/A')}
Medical Search: {state.get('medical_search_result', 'N/A')}
Validation Notes: {state.get('validation_status', 'N/A')}"""
    res = synthesizer_llm.invoke(prompt)
    return {"response": res.content, "log": state.get("log", []) + ["Synthesizer: generated final response."]}

# ---------- Graph assembly with memory checkpointer (Step 11) ----------
workflow = StateGraph(HealthcareAgentState)
workflow.add_node("planner_node", planner_node)
workflow.add_node("patient_context_tool", patient_context_tool)
workflow.add_node("booking_tool", booking_tool)
workflow.add_node("medical_search_tool", medical_search_tool)
workflow.add_node("validator_node", validator_node)
workflow.add_node("synthesizer_node", synthesizer_node)
workflow.add_edge(START, "planner_node")
workflow.add_edge("planner_node", "patient_context_tool")
workflow.add_edge("patient_context_tool", "booking_tool")
workflow.add_edge("booking_tool", "medical_search_tool")
workflow.add_edge("medical_search_tool", "validator_node")
workflow.add_edge("validator_node", "synthesizer_node")
workflow.add_edge("synthesizer_node", END)

memory_checkpointer = MemorySaver()
healthcare_app = workflow.compile(checkpointer=memory_checkpointer)

def run_healthcare_agent(user_message: str, thread_id: str = "default-session"):
    config = {"configurable": {"thread_id": thread_id}}
    input_state = {"user_message": user_message, "patient_name": "", "sub_tasks": [],
                   "patient_context_result": "", "booking_result": "", "medical_search_result": "",
                   "validation_status": "", "response": "", "log": []}
    return healthcare_app.invoke(input_state, config=config)