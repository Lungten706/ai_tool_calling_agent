
import streamlit as st

from main import run_agent


# Page configuration
st.set_page_config(
    page_title="AI Tool Calling Agent",
    page_icon="🤖",
    layout="centered"
)


# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []


# Application heading
st.title("🤖 AI Tool-Calling Agent")

st.caption(
    "An AI assistant powered by a local language model "
    "with local database and web search tools."
)


# Tool information
with st.sidebar:

    st.header("Available Tools")

    st.success("🗄️ Local Product Database")

    st.info("🌐 Web Search")

    st.divider()

    st.markdown("### Technology")

    st.write("Python")
    st.write("Hugging Face Transformers")
    st.write("Qwen2.5-0.5B-Instruct")
    st.write("DuckDuckGo")
    st.write("Streamlit")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("tool"):
            st.caption(
                f"Tool used: {message['tool']}"
            )

        if message.get("result") is not None:
            with st.expander("View tool result"):
                st.json(message["result"])


# Chat input
user_question = st.chat_input(
    "Ask about product prices or search the web..."
)


if user_question:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)


    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("AI agent is thinking..."):

            try:

                response = run_agent(user_question)

                answer = response["answer"]

                st.markdown(answer)

                st.caption(
                    f"Tool used: {response['tool']}"
                )

                with st.expander("View tool execution result"):

                    st.json(response["result"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "tool": response["tool"],
                    "result": response["result"]
                })

            except Exception as error:

                error_message = f"An error occurred: {error}"

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message
                })
