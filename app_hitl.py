from agentic_chatbot_hitl_backend import (
    chatbot,
    get_all_threads,
    ingest_rag_document
)

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.types import Command

import streamlit as st
import uuid
import tempfile
import os
import re
import sqlite3


# ========================= CHAT TITLE MANAGEMENT =========================

def save_title(thread_id, title):
    """Persist a conversation title in SQLite."""
    with sqlite3.connect("chatbot.db") as conn:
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


def load_titles():
    """Load previously saved conversation titles."""
    with sqlite3.connect("chatbot.db") as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_titles (
                thread_id TEXT PRIMARY KEY,
                title TEXT
            )
        """)
        return conn.execute(
            "SELECT thread_id, title FROM chat_titles"
        ).fetchall()


def generate_title(message, max_words=6, max_chars=40):
    """Generate a short title from the first user message without an LLM."""
    if not message or not isinstance(message, str):
        return "New Chat"

    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', message)
    text = re.sub(r'[`*_#>~|]', '', text)
    text = re.sub(r'^\s*(?:[-+*]|\d+[.)])\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.split(r'(?<=[!?])\s+|(?<=\.)\s+(?=[A-Z])', text, maxsplit=1)[0]

    remove_patterns = [
        r'^(?:hi|hello|hey|good morning|good afternoon|good evening)\b[\s,!.:;-]*',
        r'^(?:please)\b[\s,!.:;-]*',
        r'^(?:can you help me|could you help me|would you help me)\b(?:\s+to)?[\s,!.:;-]*',
        r'^(?:can you|could you|would you|will you)\b[\s,!.:;-]*',
        r'^(?:i want to|i would like to|i\'d like to|i need to)\b[\s,!.:;-]*',
        r'^(?:what is|what are|who is|who are|how do i|how can i)\b[\s,!.:;-]*',
        r'^(?:explain|describe|define|tell me about|tell me|show me|give me|help me understand|help me with)\b[\s,!.:;-]*'
    ]

    while True:
        previous = text
        for pattern in remove_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE).strip()
        if text == previous:
            break

    words = text.strip(" \t\n.,!?;:-").split()[:max_words]
    dangling = {
        "a", "an", "the", "and", "or", "but", "of", "to", "for",
        "with", "in", "on", "at", "by", "from", "about", "is",
        "are", "was", "were", "be", "been", "being", "that",
        "which", "who", "how"
    }
    while words and words[-1].strip(".,!?;:").lower() in dangling:
        words.pop()
    if not words:
        return "New Chat"

    small_words = {
        "of", "to", "in", "for", "and", "or", "but", "on", "at",
        "by", "with", "from", "the", "a", "an", "as"
    }
    formatted_words = []
    for index, word in enumerate(words):
        match = re.match(r'^([^\w]*)([\w.-]+)([^\w]*)$', word)
        if not match:
            formatted_words.append(word)
            continue
        prefix, core, suffix = match.groups()
        if core.isupper() or (
            any(c.isupper() for c in core)
            and any(c.islower() for c in core)
        ) or "." in core:
            formatted = core
        elif index > 0 and core.lower() in small_words:
            formatted = core.lower()
        else:
            formatted = core.capitalize()
        formatted_words.append(prefix + formatted + suffix)

    title = " ".join(formatted_words)
    if len(title) > max_chars:
        title = title[:max_chars].rsplit(" ", 1)[0].rstrip(" .,!?;:-")
    return title or "New Chat"


# Generate a unique thread ID for each new conversation
def generate_thread_id():
    return str(uuid.uuid4())


# Add a new thread ID to the conversation list
def add_thread(thread_id):

    # Prevent the same thread from being added multiple times
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


# Create a completely new chat conversation
def reset_chat():

    # Generate and assign a new thread ID
    st.session_state["thread_id"] = generate_thread_id()

    # Clear the current chat messages from the UI
    st.session_state["message_history"] = []

    # ========================= HITL ADDED =========================
    # Clear any pending human approval request
    st.session_state["pending_hitl"] = None
    # =============================================================

    # Add the new thread to the conversation list
    add_thread(st.session_state["thread_id"])


# Load a previous conversation from the LangGraph checkpointer
def load_conversation(thread_id):
    """Load and convert saved LangGraph messages for Streamlit."""
    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    if not state or not state.values:
        return []

    messages = state.values.get("messages", [])
    temp_messages = []

    for message in messages:
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            continue

        if isinstance(message.content, str):
            temp_messages.append({
                "role": role,
                "content": message.content
            })

    return temp_messages


# ========================= HITL helper functions =========================

def get_pending_interrupt(thread_id):
    """
    Return the first unresolved LangGraph interrupt for a thread.

    Returns:
        The pending Interrupt object, or None.
    """

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        # Read the current checkpoint state
        state_snapshot = chatbot.get_state(config)

        # Some LangGraph versions expose interrupts directly
        direct_interrupts = getattr(
            state_snapshot,
            "interrupts",
            ()
        ) or ()

        if direct_interrupts:
            return direct_interrupts[0]

        # Other LangGraph versions store interrupts inside tasks
        tasks = getattr(
            state_snapshot,
            "tasks",
            ()
        ) or ()

        for task in tasks:

            task_interrupts = getattr(
                task,
                "interrupts",
                ()
            ) or ()

            if task_interrupts:
                return task_interrupts[0]

    except Exception:

        # A newly created thread may not have a checkpoint yet
        return None

    return None


def save_pending_interrupt(thread_id, interrupt_object):
    """
    Save the pending interrupt information inside Streamlit state.
    """

    st.session_state["pending_hitl"] = {
        "thread_id": thread_id,
        "prompt": str(interrupt_object.value)
    }


def sync_pending_interrupt(thread_id):
    """
    Synchronize Streamlit HITL state with the LangGraph checkpoint.

    This allows a pending approval request to reappear after:
    - a Streamlit rerun
    - a browser refresh
    - switching between conversations
    """

    pending_interrupt = get_pending_interrupt(thread_id)

    if pending_interrupt is not None:

        save_pending_interrupt(
            thread_id,
            pending_interrupt
        )

    else:

        current_pending = st.session_state.get(
            "pending_hitl"
        )

        if (
            current_pending is not None
            and current_pending.get("thread_id") == thread_id
        ):
            st.session_state["pending_hitl"] = None


def resume_hitl_execution(decision):
    """
    Resume an interrupted LangGraph execution.

    Args:
        decision:
            "yes" approves the stock purchase.
            "no" rejects the stock purchase.
    """

    pending_hitl = st.session_state.get(
        "pending_hitl"
    )

    if not pending_hitl:

        st.warning(
            "There is no pending action to approve or reject."
        )

        return

    # Get the thread that originally triggered the interrupt
    interrupted_thread_id = pending_hitl["thread_id"]

    # The same thread ID must be used when resuming
    resume_config = {
        "configurable": {
            "thread_id": interrupted_thread_id
        },
        "metadata": {
            "thread_id": interrupted_thread_id
        },
        "run_name": "hitl_resume_trace",
    }

    try:

        # Display the resumed response
        with st.chat_message("assistant"):

            status_holder = {
                "box": st.status(
                    "🔄 Resuming the requested action...",
                    expanded=True
                )
            }

            def resumed_ai_only_stream():

                # Resume the graph with the human decision
                for message_chunk, metadata in chatbot.stream(
                    Command(resume=decision),
                    config=resume_config,
                    stream_mode="messages",
                ):

                    # Update tool execution status
                    if isinstance(
                        message_chunk,
                        ToolMessage
                    ):

                        tool_name = getattr(
                            message_chunk,
                            "name",
                            "tool"
                        )

                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                    # Stream only assistant-generated text
                    if isinstance(
                        message_chunk,
                        AIMessage
                    ):

                        if message_chunk.content:
                            yield message_chunk.content

            # Display the streamed final answer
            resumed_ai_message = st.write_stream(
                resumed_ai_only_stream()
            )

            # Check whether another interrupt occurred
            next_interrupt = get_pending_interrupt(
                interrupted_thread_id
            )

            if next_interrupt is not None:

                save_pending_interrupt(
                    interrupted_thread_id,
                    next_interrupt
                )

                status_holder["box"].update(
                    label="⚠️ Another approval is required",
                    state="complete",
                    expanded=False
                )

            else:

                # No more pending approval
                st.session_state["pending_hitl"] = None

                status_holder["box"].update(
                    label="✅ Action completed",
                    state="complete",
                    expanded=False
                )

        # Save the assistant response in Streamlit UI history
        if resumed_ai_message:

            st.session_state["message_history"].append({
                "role": "assistant",
                "content": resumed_ai_message
            })

        # Rerun so the response appears in normal chat order
        st.rerun()

    except Exception as error:

        st.error(
            f"Could not resume the requested action: {error}"
        )


# ========================= STREAM AI RESPONSE =========================

def stream_ai_response(user_input, config, status_holder):
    """Stream assistant text and update the tool execution status."""
    for message_chunk, metadata in chatbot.stream(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config,
        stream_mode="messages",
    ):
        if isinstance(message_chunk, ToolMessage):
            tool_name = getattr(message_chunk, "name", None) or "tool"

            if status_holder["box"] is None:
                status_holder["box"] = st.status(
                    f"🔧 Using `{tool_name}` …",
                    expanded=True
                )
            else:
                status_holder["box"].update(
                    label=f"🔧 Using `{tool_name}` …",
                    state="running",
                    expanded=True
                )

        if (
            isinstance(message_chunk, AIMessage)
            and isinstance(message_chunk.content, str)
        ):
            yield message_chunk.content


# ========================= Page configuration =========================

st.set_page_config(
    page_title="Agentic Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Display the main application title
st.title("Agentic Chatbot with LangGraph")


# Create message_history when the app runs for the first time
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


# Create a thread ID when the app runs for the first time
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()


# Create a list for storing all conversation thread IDs
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads()


# Load persisted conversation titles.
if "chat_titles" not in st.session_state:
    st.session_state["chat_titles"] = {}
    for saved_thread_id, saved_title in load_titles():
        st.session_state["chat_titles"][saved_thread_id] = saved_title
        if saved_thread_id not in st.session_state["chat_threads"]:
            st.session_state["chat_threads"].append(saved_thread_id)


# ========================= HITL ADDED =========================

# Store the currently pending human approval request
if "pending_hitl" not in st.session_state:
    st.session_state["pending_hitl"] = None

# =============================================================


# Add the current thread to the conversation list
add_thread(st.session_state["thread_id"])


# ========================= HITL ADDED =========================

# Recover pending approval after page refresh or rerun
sync_pending_interrupt(
    st.session_state["thread_id"]
)

# =============================================================


# ========================= SIDEBAR / CONVERSATION MANAGEMENT =========================

st.sidebar.title("My Conversations")

if st.sidebar.button("New Chat", use_container_width=True):
    if st.session_state["message_history"]:
        reset_chat()
        st.rerun()

for thread_id in reversed(st.session_state["chat_threads"]):
    chat_title = st.session_state["chat_titles"].get(thread_id, "New Chat")
    button_type = (
        "primary"
        if thread_id == st.session_state["thread_id"]
        else "secondary"
    )

    if st.sidebar.button(
        chat_title,
        key=f"thread_{thread_id}",
        type=button_type,
        use_container_width=True
    ):
        st.session_state["thread_id"] = thread_id
        st.session_state["message_history"] = load_conversation(thread_id)
        sync_pending_interrupt(thread_id)
        st.rerun()


# ========================= Main chat interface =========================

# Display all messages from the currently selected conversation
for message in st.session_state["message_history"]:

    # Create either a user chat bubble or assistant chat bubble
    with st.chat_message(message["role"]):

        # Display the message content
        st.markdown(message["content"])


# ========================= HITL approval interface =========================

# Get the currently pending approval request
pending_hitl = st.session_state.get(
    "pending_hitl"
)

# Check whether the pending approval belongs to
# the currently selected conversation
current_thread_has_pending_hitl = (
    pending_hitl is not None
    and pending_hitl.get("thread_id")
    == st.session_state["thread_id"]
)


# Display approval controls
if current_thread_has_pending_hitl:

    st.warning(
        "🧑 Human approval required\n\n"
        f"{pending_hitl['prompt']}"
    )

    approve_column, reject_column = st.columns(2)

    # Approve button
    with approve_column:

        if st.button(
            "✅ Approve Purchase",
            key=f"approve_{st.session_state['thread_id']}",
            type="primary",
            use_container_width=True
        ):

            # Send "yes" back to interrupt()
            resume_hitl_execution("yes")

    # Reject button
    with reject_column:

        if st.button(
            "❌ Reject Purchase",
            key=f"reject_{st.session_state['thread_id']}",
            use_container_width=True
        ):

            # Send "no" back to interrupt()
            resume_hitl_execution("no")


# ========================= Fixed chat input with PDF upload =========================

# Keep st.chat_input directly in the main body.
# This keeps it fixed at the bottom of the screen.
#
# accept_file=True adds the attachment button inside the chat input.
# file_type=["pdf"] allows PDF files only.
submission = st.chat_input(
    "Type here",
    accept_file=True,
    file_type=["pdf"],

    # Disable input while waiting for human approval
    disabled=current_thread_has_pending_hitl
)


# Default user input value
user_input = None


# Process the submitted text and PDF
if submission:

    # Get the text entered by the user
    user_input = submission.text

    # Get the uploaded files
    # This is always a list when accept_file is enabled
    uploaded_files = submission.files

    # Process the uploaded PDF if one was attached
    if uploaded_files:

        uploaded_pdf = uploaded_files[0]

        # Store the temporary file path
        temporary_file_path = None

        try:

            # Save the uploaded PDF as a temporary local file
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temporary_file:

                temporary_file.write(
                    uploaded_pdf.getvalue()
                )

                temporary_file_path = temporary_file.name

            # Call the existing backend RAG ingestion function
            with st.spinner(
                f"Processing {uploaded_pdf.name}..."
            ):

                ingest_rag_document(
                    temporary_file_path
                )

            # Display PDF processing confirmation
            st.toast(
                f"{uploaded_pdf.name} processed successfully.",
                icon="✅"
            )

        except Exception as error:

            # Display PDF processing error
            st.error(
                f"PDF processing failed: {error}"
            )

        finally:

            # Delete the temporary PDF after indexing
            if (
                temporary_file_path
                and os.path.exists(temporary_file_path)
            ):
                os.remove(temporary_file_path)


# Run this block after the user submits a text message
if user_input:

    # Save the user's message in Streamlit session state
    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })

    # Display the user's message in the chat interface
    with st.chat_message("user"):
        st.text(user_input)

    # Pass the current thread ID to LangGraph
    # LangGraph uses this ID to save and retrieve conversation memory
    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        },
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_trace",
    }

    # Assistant streaming block
    with st.chat_message("assistant"):

        # Use a mutable holder so the generator can set/modify it
        status_holder = {
            "box": None
        }

        def ai_only_stream():
            yield from stream_ai_response(
                user_input,
                CONFIG,
                status_holder
            )

            # Checkpoint inspection is required because interrupt() does not
            # necessarily emit a completed ToolMessage.
            pending_interrupt = get_pending_interrupt(
                st.session_state["thread_id"]
            )

            if pending_interrupt is not None:
                save_pending_interrupt(
                    st.session_state["thread_id"],
                    pending_interrupt
                )
                yield (
                    "\n\n⚠️ This action requires your approval. "
                    "Use the Approve Purchase or Reject Purchase button below."
                )

        ai_message = st.write_stream(
            ai_only_stream()
        )

        # Finalize only if a tool was actually used
        if status_holder["box"] is not None:

            # Check whether execution is waiting for approval
            if get_pending_interrupt(
                st.session_state["thread_id"]
            ) is not None:

                status_holder["box"].update(
                    label="⏸️ Waiting for human approval",
                    state="complete",
                    expanded=False
                )

            else:

                status_holder["box"].update(
                    label="✅ Tool finished",
                    state="complete",
                    expanded=False
                )

    # Save the complete assistant response in Streamlit session state
    st.session_state["message_history"].append({
        "role": "assistant",
        "content": ai_message
    })

    # Generate and persist a title from the first user message only.
    is_first_message = sum(
        1 for message in st.session_state["message_history"]
        if message["role"] == "user"
    ) == 1

    if is_first_message:
        title = generate_title(user_input)
        current_thread = st.session_state["thread_id"]
        st.session_state["chat_titles"][current_thread] = title
        save_title(current_thread, title)
        add_thread(current_thread)

    # Refresh the sidebar so the generated title appears immediately.
    st.rerun()

    # ========================= HITL ADDED =========================

    # Approval controls are rendered earlier in the script.
    # Rerun so they appear immediately after interrupt().
    if (
        st.session_state.get("pending_hitl") is not None
        and st.session_state["pending_hitl"].get("thread_id")
        == st.session_state["thread_id"]
    ):
        st.rerun()

    # =============================================================