
# ========================= IMPORTS =========================

import streamlit as st
import uuid
import re
from agentic_chatbot_rag_backend import chatbot,get_all_threads,ingest_rag_document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
import sqlite3
import os
import tempfile

def save_title(thread_id, title):
    conn = sqlite3.connect("chatbot.db")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_titles (
            thread_id TEXT PRIMARY KEY,
            title TEXT
        )
    """)

    conn.execute(
        "INSERT OR REPLACE INTO chat_titles VALUES (?, ?)",
        (thread_id, title)
    )

    conn.commit()
    conn.close()


def load_titles():
    conn = sqlite3.connect("chatbot.db")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_titles (
            thread_id TEXT PRIMARY KEY,
            title TEXT
        )
    """)

    data = conn.execute(
        "SELECT thread_id, title FROM chat_titles"
    ).fetchall()

    conn.close()
    return data

# ========================= THREAD MANAGEMENT =========================

# Generate a unique ID for every conversation
def generate_thread_id():
    return str(uuid.uuid4())


# Add a conversation to the sidebar only once
def add_thread(thread_id):

    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


# Create a fresh conversation
def reset_chat():

    st.session_state["thread_id"] = generate_thread_id()

    st.session_state["message_history"] = []
    # Add the new thread to the conversation list
    add_thread(st.session_state["thread_id"])


# ========================= LOAD CONVERSATION =========================

# Retrieve messages from LangGraph checkpoint
def load_conversation(thread_id):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    state = chatbot.get_state(config=config)

    if not state or not state.values:
        return []

    messages = state.values.get("messages", [])

    temp_messages = []

    # Convert only HumanMessage and AIMessage
    for message in messages:

        if isinstance(message, HumanMessage):
            role = "user"

        elif isinstance(message, AIMessage):
            role = "assistant"

        else:
            continue

        # Keep only text messages
        if isinstance(message.content, str):

            temp_messages.append({
                "role": role,
                "content": message.content
            })

    return temp_messages


# ========================= CHAT TITLE GENERATION =========================

# Generate a meaningful title using plain Python
# No LLM or external API is used here

def generate_title(message, max_words=6, max_chars=40):

    # Handle empty input
    if not message or not isinstance(message, str):
        return "New Chat"

    # Remove Markdown links but preserve their visible text
    text = re.sub(
        r'\[([^\]]+)\]\([^)]+\)',
        r'\1',
        message
    )

    # Remove Markdown formatting characters
    text = re.sub(r'[`*_#>~|]', '', text)

    # Remove Markdown list markers
    text = re.sub(
        r'^\s*(?:[-+*]|\d+[.)])\s*',
        '',
        text
    )

    # Collapse multiple spaces and newlines
    text = re.sub(r'\s+', ' ', text).strip()

    # Keep only the first sentence.
    # This avoids splitting words such as app.py.
    sentences = re.split(
        r'(?<=[!?])\s+|(?<=\.)\s+(?=[A-Z])',
        text,
        maxsplit=1
    )

    text = sentences[0].strip()

    # Prefix patterns to remove greetings and unnecessary phrases
    remove_patterns = [

        r'^(?:hi|hello|hey|good morning|good afternoon|good evening)\b[\s,!.:;-]*',

        r'^(?:please)\b[\s,!.:;-]*',

        r'^(?:can you help me|could you help me|would you help me)\b(?:\s+to)?[\s,!.:;-]*',

        r'^(?:can you|could you|would you|will you)\b[\s,!.:;-]*',

        r'^(?:i want to|i would like to|i\'d like to|i need to)\b[\s,!.:;-]*',

        r'^(?:what is|what are|who is|who are|how do i|how can i)\b[\s,!.:;-]*',

        r'^(?:explain|describe|define|tell me about|tell me|show me|give me|help me understand|help me with)\b[\s,!.:;-]*'
    ]

    # Repeatedly remove unnecessary prefixes
    while True:

        previous_text = text

        for pattern in remove_patterns:

            text = re.sub(
                pattern,
                '',
                text,
                flags=re.IGNORECASE
            ).strip()

        if text == previous_text:
            break

    # Remove punctuation from the beginning and end
    text = text.strip(" \t\n.,!?;:-")

    # Split into words
    words = text.split()

    # Keep only the first max_words words
    words = words[:max_words]

    # Remove dangling filler words from the end
    dangling_words = {
        "a", "an", "the", "and", "or", "but",
        "of", "to", "for", "with", "in", "on",
        "at", "by", "from", "about", "is",
        "are", "was", "were", "be", "been",
        "being", "that", "which", "who", "how"
    }

    while words and words[-1].strip(".,!?;:").lower() in dangling_words:
        words.pop()

    # Return fallback if no useful words remain
    if not words:
        return "New Chat"

    # Small words should remain lowercase except at the beginning
    small_words = {
        "of", "to", "in", "for", "and", "or",
        "but", "on", "at", "by", "with", "from",
        "the", "a", "an", "as"
    }

    formatted_words = []

    for index, word in enumerate(words):

        # Preserve punctuation around the word
        match = re.match(r'^([^\w]*)([\w.-]+)([^\w]*)$', word)

        if not match:
            formatted_words.append(word)
            continue

        prefix, core, suffix = match.groups()

        # Preserve acronyms, mixed-case names and dotted terms
        if (
            core.isupper()
            or (
                any(c.isupper() for c in core)
                and any(c.islower() for c in core)
            )
            or "." in core
        ):
            formatted = core

        # Keep small words lowercase
        elif index > 0 and core.lower() in small_words:
            formatted = core.lower()

        # Capitalize ordinary words
        else:
            formatted = core.capitalize()

        formatted_words.append(prefix + formatted + suffix)

    title = " ".join(formatted_words)

    # Enforce maximum character limit
    if len(title) > max_chars:

        title = title[:max_chars].rsplit(" ", 1)[0]

        title = title.rstrip(" .,!?;:-")

    # Final fallback
    return title if title else "New Chat"


# ========================= STREAM AI RESPONSE =========================

def stream_ai_response(user_input, config, status_holder):

    for message_chunk, metadata in chatbot.stream(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config,
        stream_mode="messages"
    ):

        # Detect when a tool is being used
        if isinstance(message_chunk, ToolMessage):

            tool_name = message_chunk.name or "tool"

            if status_holder["box"] is None:

                status_holder["box"] = st.status(
                    f"🔧 Using `{tool_name}` ...",
                    expanded=True
                )

            else:

                status_holder["box"].update(
                    label=f"🔧 Using `{tool_name}` ...",
                    state="running",
                    expanded=True
                )

        # Stream only AI text
        if (
            isinstance(message_chunk, AIMessage)
            and isinstance(message_chunk.content, str)
        ):

            yield message_chunk.content

# ========================= INITIALIZE SESSION STATE =========================

# Initialize message history
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


# Initialize conversation list
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads()


# Initialize conversation title dictionary
if "chat_titles" not in st.session_state:
    st.session_state["chat_titles"] = {}

    for thread_id, title in load_titles():
        st.session_state["chat_titles"][thread_id] = title

        if thread_id not in st.session_state["chat_threads"]:
            st.session_state["chat_threads"].append(thread_id)


# Initialize current thread ID
if "thread_id" not in st.session_state:

    st.session_state["thread_id"] = generate_thread_id()


# ========================= PAGE CONFIGURATION =========================

st.set_page_config(
    page_title="Agentic Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("Agentic Chatbot with LangGraph")


# ========================= SIDEBAR =========================

st.sidebar.title("My Conversations")


# Start a new chat only if the current conversation is not empty
if st.sidebar.button(
    "New Chat",
    use_container_width=True
):

    if st.session_state["message_history"]:

        reset_chat()

        st.rerun()


# Display saved conversations newest first
for thread_id in reversed(st.session_state["chat_threads"]):

    # Get readable title, never display UUID
    chat_title = st.session_state["chat_titles"].get(
        thread_id,
        "New Chat"
    )

    # Highlight the currently active conversation
    button_type = (
        "primary"
        if thread_id == st.session_state["thread_id"]
        else "secondary"
    )

    # Create sidebar conversation button
    if st.sidebar.button(
        chat_title,
        key=f"thread_{thread_id}",
        type=button_type,
        use_container_width=True
    ):

        # Set selected conversation as current
        st.session_state["thread_id"] = thread_id

        # Restore conversation messages
        st.session_state["message_history"] = load_conversation(
            thread_id
        )

        st.rerun()


# ========================= DISPLAY CHAT HISTORY =========================

# Display all messages of the current conversation
for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])



# ========================= CHAT INPUT WITH PDF UPLOAD =========================

submission = st.chat_input(
    "Type here",
    accept_file=True,
    file_type=["pdf"]
)

user_input = None

if submission:

    user_input = submission.text

    uploaded_files = submission.files

    if uploaded_files:

        uploaded_pdf = uploaded_files[0]

        temporary_file_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temporary_file:

                temporary_file.write(
                    uploaded_pdf.getvalue()
                )

                temporary_file_path = temporary_file.name

            with st.spinner(
                f"Processing {uploaded_pdf.name}..."
            ):

                ingest_rag_document(
                    temporary_file_path
                )

            st.toast(
                f"{uploaded_pdf.name} processed successfully.",
                icon="✅"
            )

        except Exception as error:

            st.error(
                f"PDF processing failed: {error}"
            )

        finally:

            if (
                temporary_file_path
                and os.path.exists(temporary_file_path)
            ):

                os.remove(temporary_file_path)

    if uploaded_files and not user_input:
        st.info("PDF uploaded successfully. You can now ask questions about it.")
    

if user_input:
    
    # Get the current thread ID
    current_thread = st.session_state["thread_id"]

    # Check whether this is the first user message
    is_first_message = not any(
        message["role"] == "user"
        for message in st.session_state["message_history"]
    )

    # Save user message in session history
    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })

    # Display user message
    with st.chat_message("user"):

        st.markdown(user_input)

    # Pass thread ID to LangGraph
    config = {
        "configurable": {
            "thread_id": current_thread
        }
    }

    # Generate and stream assistant response
    with st.chat_message("assistant"):
        status_holder = {"box": None}

        ai_message = st.write_stream(
        stream_ai_response(user_input, config, status_holder)
    )

        # Show completion after tool execution
        if status_holder["box"] is not None:
            status_holder["box"].update(
            label="✅ Tool finished",
            state="complete",
            expanded=False
        )

    # Save complete assistant response
    st.session_state["message_history"].append({
        "role": "assistant",
        "content": ai_message
    })

    # Generate title only for the first user message
    if is_first_message:

        title = generate_title(user_input)

        st.session_state["chat_titles"][current_thread] = title
        save_title(current_thread, title)

        # Add conversation to sidebar after receiving its first reply
        add_thread(current_thread)

    # Refresh sidebar to display the generated title
    st.rerun()