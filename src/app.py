"""Streamlit chat UI for Master Companion."""

import hmac
import os

import streamlit as st

from src.llm.config import GameConfig
from src.llm.engine import LLMEngine
from src.rag.retriever import Retriever

CONFIG_DIR = os.environ.get("MC_CONFIG_DIR", "config")
AUTH_PASSWORD = os.environ.get("AUTH_PASSWORD", "")
GAME_FILTER = os.environ.get("MC_GAME", "")


def check_password() -> bool:
    """Show a password gate if AUTH_PASSWORD is set."""
    if not AUTH_PASSWORD:
        return True

    if st.session_state.get("authenticated"):
        return True

    password = st.text_input("Password", type="password", key="password_input")
    if st.button("Login"):
        if hmac.compare_digest(password.encode(), AUTH_PASSWORD.encode()):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Wrong password.")
    return False


def get_engine(game: str) -> LLMEngine:
    """Load or retrieve cached LLM engine for the selected game."""
    cache_key = f"engine_{game}"
    if cache_key not in st.session_state:
        config = GameConfig.from_yaml(f"{CONFIG_DIR}/{game}.yaml")
        retriever = None
        if config.rag_enabled and config.rag_index_path:
            retriever = Retriever.load(config.rag_index_path, config.embedding_model)
        st.session_state[cache_key] = LLMEngine(config, retriever=retriever)
        st.session_state[f"config_{game}"] = config
    engine: LLMEngine = st.session_state[cache_key]
    return engine


def main() -> None:
    st.set_page_config(page_title="Master Companion", page_icon="🎲", layout="wide")

    if not check_password():
        return

    # Sidebar
    with st.sidebar:
        st.title("Master Companion")

        available = GameConfig.available_configs(CONFIG_DIR)
        if GAME_FILTER:
            available = [g for g in available if g == GAME_FILTER]
        if not available:
            st.error(f"No game configs found in {CONFIG_DIR}/")
            return

        if len(available) == 1:
            game = available[0]
            st.markdown(f"**Game:** {game}")
        else:
            game = st.selectbox("Game System", available, index=0)
            assert isinstance(game, str)

        st.divider()
        temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
        max_tokens = st.slider("Max tokens", 128, 4096, 1024, 128)

        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()

    # Init chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Ask your companion..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            try:
                engine = get_engine(game)
                full_response = st.write_stream(
                    engine.chat_stream(
                        st.session_state.messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                )
            except Exception as e:
                full_response = f"**Error**: {e}"
                st.error(full_response)

        st.session_state.messages.append({"role": "assistant", "content": full_response})


if __name__ == "__main__":
    main()
