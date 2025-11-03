import streamlit as st
import requests

# App config
st.set_page_config(page_title="LLM Chat")

# Sidebar for model choice
with st.sidebar:
    st.title("Settings")
    model_name = st.selectbox("Choose Model", ["llama2", "mistral", "gemma"])

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask me anything"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display user input
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        try:
            response = requests.post(
                "http://localhost:8000/chat",
                json={"prompt": prompt, "model": model_name},
                headers={"Content-Type": "application/json"}
            )

            if response.status_code == 200:
                response_data = response.json()
                full_response = response_data.get("response", "No response content")
            else:
                full_response = f"API Error ({response.status_code}): {response.text}"

        except requests.exceptions.RequestException as e:
            full_response = f"Connection error: {str(e)}"
        except Exception as e:
            full_response = f"Unexpected error: {str(e)}"

        # Display assistant message
        message_placeholder.markdown(full_response)

    # Save assistant response
    st.session_state.messages.append({"role": "assistant", "content": full_response})
