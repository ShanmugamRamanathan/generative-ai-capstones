import streamlit as st
import json
import pandas as pd
import healthcare_agent_core as core

st.set_page_config(page_title="Agentic Healthcare Assistant", layout="wide")
st.title("🩺 Agentic Healthcare Assistant")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💬 Chat", "📋 Patient Directory & Booking", "🛡️ Validation Panel",
    "📊 Evaluation Metrics", "🧠 Memory & Logs"
])

# --- Tab 1: Chat ---
with tab1:
    st.subheader("Talk to the assistant")
    user_input = st.text_input("Ask about a patient, request a booking, or search medical literature:")
    if st.button("Send") and user_input:
        result = core.run_healthcare_agent(user_input, thread_id="streamlit-session")
        st.session_state.last_result = result
        st.session_state.chat_history.append(("You", user_input))
        st.session_state.chat_history.append(("Assistant", result["response"]))
    for speaker, msg in st.session_state.chat_history:
        st.markdown(f"**{speaker}:** {msg}")

# --- Tab 2: Patient Directory & Booking ---
with tab2:
    st.subheader("Patient Directory (deduplicated)")
    st.dataframe(core.df_patients)
    st.subheader("Current Doctor Slots")
    import sqlite3
    conn = sqlite3.connect('healthcare_agent.db')
    slots_df = pd.read_sql_query("""SELECT s.slot_id, d.name, d.specialty, s.slot_datetime, s.is_booked
                                     FROM slots s JOIN doctors d ON s.doctor_id = d.doctor_id""", conn)
    st.dataframe(slots_df)
    conn.close()

# --- Tab 3: Validation Panel ---
with tab3:
    st.subheader("Latest Validation Result")
    if st.session_state.last_result:
        st.info(st.session_state.last_result["validation_status"])
    else:
        st.write("No queries run yet — use the Chat tab.")

# --- Tab 4: Evaluation Metrics ---
with tab4:
    st.subheader("Offline Evaluation Scorecard")
    try:
        with open("eval_results.json") as f:
            scorecard = json.load(f)
        st.json(scorecard)
    except FileNotFoundError:
        st.warning("Run the Step 9 evaluation cells in the notebook first to generate eval_results.json.")

# --- Tab 5: Memory & Logs (LAST, per spec) ---
with tab5:
    st.subheader("Interaction Log (current session)")
    if st.session_state.last_result:
        for line in st.session_state.last_result["log"]:
            st.text(line)
    else:
        st.write("No logs yet — use the Chat tab.")
