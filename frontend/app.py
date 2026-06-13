import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(
    page_title="Healthcare Knowledge Navigator",
    page_icon="💊",
    layout="wide"
)

st.title("HealCare-A Healthcare Knowledge Navigator")
st.write("Ask healthcare questions and receive evidence-based answers from trusted clinical guidelines.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a medical question...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and analyzing healthcare knowledge..."):
            try:
                response = requests.post(
                    API_URL,
                    json={"question": question},
                    timeout=120
                )

                if response.status_code == 200:
                    data = response.json()
                    answer = data["answer"]

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })
                else:
                    st.error("API error. Check FastAPI terminal.")

            except requests.exceptions.ConnectionError:
                st.error("FastAPI server is not running. Start it first.")