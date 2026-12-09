"""LexAI — Streamlit interface.

Design notes
------------
Streamlit gives you a working page in ten lines and an anonymous one in a
hundred. This file keeps the plumbing (session state, caching, error handling)
and adds a deliberate visual layer on top: a branded header, a citation card for
every source, and a visible trace of what the retrieval agent did.

All styling is CSS injected once, so there is no build step and nothing to
install. Run with:  streamlit run app.py
"""

from __future__ import annotations

# Shown in the header; identifies the running build at a glance.
BUILD = "2026-12-08"

import html
import uuid

import streamlit as st

from src import agent, hybrid, retriever
from src.config import (
    AGENT_ENABLED,
    DISCLAIMER,
    LLM_ENABLED,
    MAX_ATTEMPTS,
    MAX_DISTANCE,
    SARVAM_MODEL,
    TOP_K,
)
from src.logger import set_feedback
from src.generator import llm_available
from src.pipeline import answer_question

st.set_page_config(
    page_title="LexAI — cited answers on Indian IP law",
    page_icon="§",
    layout="wide",
    # Force the sidebar open: on a narrow window Streamlit collapses it by default,
    # and the sidebar is where the answer mode and the corpus size are reported.
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- css
# Two appearances, one token set. The CSS below is a template: the palette is
# substituted per render, so a theme switch changes colours and nothing else.
THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "ground": "#0e1114", "panel": "#161a1f", "panel2": "#1c2228", "line": "#262d35",
        "ink": "#e9e6df", "ink2": "#a9b2bb", "ink3": "#77828c",
        "accent": "#e0b252", "accent_ink": "#1a1305", "accent_soft": "rgba(224,178,82,.12)",
        "good": "#5fbf8a", "bad": "#e0705f",
    },
    "light": {
        "ground": "#fbfaf7", "panel": "#ffffff", "panel2": "#f3f1ea", "line": "#ddd8cc",
        "ink": "#10202b", "ink2": "#4a5b68", "ink3": "#77828c",
        "accent": "#8a5a12", "accent_ink": "#ffffff", "accent_soft": "rgba(138,90,18,.10)",
        "good": "#1f7a4d", "bad": "#b4432f",
    },
}

CSS_TEMPLATE = """
<style>
:root{
  --ground:__GROUND__; --panel:__PANEL__; --panel-2:__PANEL2__; --line:__LINE__;
  --ink:__INK__; --ink-2:__INK2__; --ink-3:__INK3__;
  --accent:__ACCENT__; --accent-ink:__ACCENT_INK__; --accent-soft:__ACCENT_SOFT__;
  --good:__GOOD__; --bad:__BAD__;
  --radius:14px; --tap:44px;
}
.stApp{background:var(--ground);color:var(--ink);
  --background-color:var(--ground); --secondary-background-color:var(--panel);
  --text-color:var(--ink); --primary-color:var(--accent);}
html,body,[class*="css"]{font-family:'Inter','Segoe UI',system-ui,-apple-system,sans-serif;}
/* Hide the chrome, but keep the toolbar alive: in current Streamlit the sidebar toggle
   lives inside it, so hiding the whole toolbar hides the only way back to the sidebar.
   Hide the individual items instead. */
#MainMenu,footer{visibility:hidden;}
[data-testid="stToolbar"]{visibility:visible;background:transparent;}
[data-testid="stAppDeployButton"]{display:none;}
[data-testid="stStatusWidget"]{display:none;}
[data-testid="stDecoration"]{display:none;}
[data-testid="stHeader"]{background:transparent;}
/* the toggle itself: shown, sized to a tap target, and visible against both palettes */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"]{
  visibility:visible !important;opacity:1 !important;display:flex !important;
  color:var(--ink) !important;background:var(--panel) !important;
  border:1px solid var(--line) !important;border-radius:10px !important;
  min-width:34px;min-height:34px;align-items:center;justify-content:center;
  margin:8px 0 0 8px;
}
.block-container{padding-top:2.2rem;max-width:1080px;}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px;border-radius:6px;}

/* brand header */
.lex-head{display:flex;align-items:center;gap:14px;margin-bottom:6px;}
.lex-mark{width:44px;height:44px;border-radius:12px;background:var(--accent);
  color:var(--accent-ink);display:grid;place-items:center;font-weight:700;font-size:22px;}
.lex-title{font-size:1.55rem;font-weight:650;letter-spacing:-.01em;margin:0;color:var(--ink);}
.lex-sub{color:var(--ink-3);font-size:.86rem;margin:2px 0 0;}
.lex-chips{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 22px;}
.chip{border:1px solid var(--line);background:var(--panel);color:var(--ink-2);
  border-radius:999px;padding:6px 12px;font-size:.74rem;letter-spacing:.02em;}
.chip b{color:var(--ink);font-weight:600;}
.chip.on{border-color:var(--accent);color:var(--accent);background:var(--accent-soft);}

/* chat */
[data-testid="stChatMessageAvatarAssistant"]{background:var(--accent)!important;color:#fff!important;
  font-weight:600;}
[data-testid="stChatMessageAvatarUser"]{background:var(--panel)!important;color:var(--ink)!important;
  border:1px solid var(--line)!important;}
[data-testid="stChatMessage"]{background:var(--panel);border:1px solid var(--line);
  border-radius:var(--radius);padding:16px 18px;margin-bottom:12px;}
[data-testid="stChatMessage"] p{color:var(--ink);line-height:1.62;}
[data-testid="stChatInput"]{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);}
[data-testid="stChatInput"] textarea{color:var(--ink);}

/* source cards */
.src{border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:10px;
  background:var(--panel-2);padding:12px 14px;margin-bottom:10px;}
.src-top{display:flex;justify-content:space-between;gap:12px;font-size:.78rem;
  color:var(--ink-2);margin-bottom:6px;flex-wrap:wrap;}
.src-top b{color:var(--ink);font-weight:600;}
.src-body{color:var(--ink-2);font-size:.82rem;line-height:1.55;}
.badge{display:inline-block;margin-left:6px;padding:1px 7px;border-radius:999px;
  border:1px solid var(--line);color:var(--accent);font-size:.68rem;letter-spacing:.03em;}
.src-note{color:var(--ink-3);font-size:.74rem;margin:-2px 0 10px;}

/* agent trace */
.trace-row{display:grid;grid-template-columns:26px 118px 1fr auto;gap:10px;
  align-items:baseline;padding:7px 0;border-top:1px solid var(--line);font-size:.8rem;}
.trace-row:first-of-type{border-top:0;}
.trace-step{color:var(--ink-3);}
.trace-src{color:var(--accent);letter-spacing:.02em;}
.trace-q{color:var(--ink-2);}
.trace-score{color:var(--ink);font-variant-numeric:tabular-nums;}
.ok{color:var(--good);} .no{color:var(--bad);} .warn{color:var(--accent);}

/* sidebar and controls */
section[data-testid="stSidebar"]{background:var(--panel);border-right:1px solid var(--line);}
section[data-testid="stSidebar"] *{color:var(--ink-2);}
section[data-testid="stSidebar"] h2{color:var(--ink);font-size:.9rem;letter-spacing:.06em;text-transform:uppercase;}
.stat{display:flex;justify-content:space-between;font-size:.82rem;padding:6px 0;border-bottom:1px solid var(--line);}
.stat b{color:var(--ink);font-variant-numeric:tabular-nums;}
.stButton>button{min-height:var(--tap);border-radius:10px;border:1px solid var(--line);
  background:var(--panel-2);color:var(--ink);font-size:.83rem;}
.stButton>button:hover{border-color:var(--accent);color:var(--accent);}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:10px;background:transparent;}
[data-testid="stExpander"] summary{color:var(--ink-2);font-size:.82rem;}
.lex-note{color:var(--ink-3);font-size:.75rem;line-height:1.5;}
.lex-empty{border:1px dashed var(--line);border-radius:var(--radius);padding:22px;
  color:var(--ink-3);font-size:.88rem;line-height:1.6;}
@media (prefers-reduced-motion: reduce){*{transition:none !important;animation:none !important;}}
</style>
"""


def build_css(theme: str) -> str:
    """Substitute one palette into the template. Placeholders avoid brace escaping."""
    palette = THEMES.get(theme, THEMES["dark"])
    replacements = {
        "__GROUND__": palette["ground"], "__PANEL__": palette["panel"],
        "__PANEL2__": palette["panel2"], "__LINE__": palette["line"],
        "__INK__": palette["ink"], "__INK2__": palette["ink2"], "__INK3__": palette["ink3"],
        "__ACCENT__": palette["accent"], "__ACCENT_INK__": palette["accent_ink"],
        "__ACCENT_SOFT__": palette["accent_soft"], "__GOOD__": palette["good"], "__BAD__": palette["bad"],
    }
    css = CSS_TEMPLATE
    for token, value in replacements.items():
        css = css.replace(token, value)
    return css


# --------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Building the index from the bundled documents…")
def ensure_index() -> int:
    """Build the vector store if it is empty.

    A hosted deployment starts with an empty filesystem, so without this the app
    would show zero chunks and refuse every question. Locally it is a no-op.
    """
    from src.config import DATA_DIR
    from src.ingestor import ingest_folder

    try:
        if retriever.stats()["chunks"] == 0:
            retriever.add_chunks(ingest_folder(DATA_DIR))
    except Exception as exc:                                      # noqa: BLE001
        st.error(f"Could not build the index: {exc}")
    return retriever.stats()["chunks"]


@st.cache_resource(show_spinner="Loading the embedding model (first run downloads ~470 MB)…")
def warm_embeddings() -> bool:
    """Load the embedding model once per process, not on every rerun."""
    from src.embedder import embedding_dimension

    embedding_dimension()
    return True


def current_theme() -> str:
    return st.session_state.get("theme", "dark")


def header() -> None:
    st.markdown(build_css(current_theme()), unsafe_allow_html=True)
    if LLM_ENABLED and not llm_available():
        # One line, no traceback: the app is fully usable in quote mode.
        st.caption("No valid API key configured — answering with quoted statute passages.")
    st.markdown(
        """
        <div class="lex-head">
          <div class="lex-mark">§</div>
          <div>
            <p class="lex-title">LexAI</p>
            <p class="lex-sub">Source-cited answers from Indian intellectual property documents</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        chunks = retriever.stats()["chunks"]
    except Exception:                                            # noqa: BLE001
        chunks = 0

    # llm_available() also requires a key, so a deployment with no secret shows quote mode
    # rather than claiming the model is in use.
    live_llm = llm_available()
    mode = "LLM answers" if live_llm else "quote mode"
    agent_state = f"agent · up to {MAX_ATTEMPTS} searches" if AGENT_ENABLED else "single search"
    st.markdown(
        f"""
        <div class="lex-chips">
          <span class="chip"><b>{chunks}</b> chunks indexed</span>
          <span class="chip"><b>{TOP_K}</b> passages per question</span>
          <span class="chip"><b>{MAX_DISTANCE}</b> refusal threshold</span>
          <span class="chip">{agent_state}</span>
          <span class="chip {'on' if live_llm else ''}">{mode}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar() -> None:
    with st.sidebar:
        st.header("Appearance")
        # keyed, so Streamlit owns the value; no manual rerun and no state edit mid-run
        st.radio(
            "Theme",
            options=["dark", "light"],
            key="theme",
            horizontal=True,
            label_visibility="collapsed",
            help="Switch between the dark and light palettes.",
        )

        st.divider()
        st.header("Knowledge base")
        try:
            info = retriever.stats()
        except Exception as exc:                                  # noqa: BLE001
            info, store_error = None, str(exc)
        else:
            store_error = ""

        if store_error:
            st.error(f"Vector store unavailable: {store_error}")
        else:
            # Rendering sits OUTSIDE the try on purpose: a NameError here must surface as a
            # traceback in the logs, not be disguised as a database problem.
            st.markdown(
                f"""
                <div class="stat"><span>Chunks indexed</span><b>{info['chunks']}</b></div>
                <div class="stat"><span>Collection</span><b>{html.escape(str(info['collection']))}</b></div>
                <div class="stat"><span>Answer model</span><b>{html.escape(SARVAM_MODEL or 'not set')}</b></div>
                <div class="stat"><span>Answer mode</span><b>{'LLM' if llm_available() else 'quote'}</b></div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        # a callback, so the clear happens before the page renders - not in the middle of a run
        st.button(
            "Clear conversation",
            key="clear-conversation",
            use_container_width=True,
            on_click=clear_conversation,
            disabled=st.session_state.get("busy", False),
        )

        st.write("")
        st.header("How it answers")
        st.markdown(
            "<p class='lex-note'>Retrieval runs first. A passage is accepted when it is close "
            "enough by distance <i>or</i> when it contains the exact statutory wording; if nothing "
            "qualifies, the assistant refuses and no model is called. When it does answer, every "
            "claim must cite a retrieved passage.</p>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(f"<p class='lex-note'>{html.escape(DISCLAIMER)}</p>", unsafe_allow_html=True)


def source_cards(passages: list[dict], question: str = "", evidence_query: str = "") -> None:
    if not passages:
        return
    with st.expander(f"Sources ({len(passages)})", expanded=False):
        st.markdown(
            "<p class='src-note'>A low similarity score is not a bad source: a passage can be "
            "the right one because it contains the exact statutory phrase.</p>",
            unsafe_allow_html=True,
        )
        needles = ([evidence_query] if evidence_query else []) + \
            agent.statutory_terms(question) + agent.key_terms(question)
        for hit in passages:
            snippet = hybrid.focus_snippet(hit["text"], needles)
            # Everything below comes from a PDF or the user, so it is escaped before it is
            # placed in an HTML block: a document containing markup must render as text.
            st.markdown(
                f"""
                <div class="src">
                  <div class="src-top">
                    <span><b>{html.escape(str(hit['source']))}</b> · page {int(hit['page'])}
                      <span class="badge">{html.escape(str(hit.get('matched_by', 'vector')))}</span></span>
                    <span>similarity {float(hit['score']):.3f} · distance {float(hit['distance']):.3f}</span>
                  </div>
                  <div class="src-body">{html.escape(snippet)} …</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def trace_panel(result: dict) -> None:
    trace = result.get("trace") or []
    if not trace:
        return
    with st.expander(f"How the agent searched ({len(trace)} attempt(s))", expanded=False):
        rows = []
        for step in trace:
            score = f"{step['top_score']:.3f}" if step["top_score"] is not None else "n/a"
            level = step.get("level", 0)
            verdict = (
                "<span class='ok'>strong</span>" if level >= 2
                else "<span class='warn'>provisional</span>" if level == 1
                else "<span class='no'>rejected</span>"
            )
            via = step.get("matched_by") or "vector"
            rows.append(
                f"<div class='trace-row'><span class='trace-step'>{int(step['step'])}</span>"
                f"<span class='trace-src'>{html.escape(str(step['source']))}</span>"
                f"<span class='trace-q'>\"{html.escape(str(step['query']))}\"</span>"
                f"<span class='trace-score'>p.{step['top_page']} · {score} · "
                f"{html.escape(str(via))} · {verdict}</span></div>"
            )
        st.markdown("".join(rows), unsafe_allow_html=True)


EXAMPLES = [
    "What is not patentable?",
    "Can I patent software?",
    "What counts as an invention?",
    "What rights does a patent give me?",
]


# ------------------------------------------------------------------ session state
def init_state() -> None:
    """Every key the app touches, initialised once, before anything reads it."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_question", None)
    st.session_state.setdefault("busy", False)
    st.session_state.setdefault("theme", "dark")
    st.session_state.setdefault("truncated", False)


MAX_QUESTION_CHARS = 1000


def queue_question(question: str) -> None:
    """The only way a question enters the app: buttons and the chat box both call this.

    `busy` is set here, not in the processing block. Callbacks run before the page renders, so
    the following run draws the buttons and the chat box disabled. Setting it later meant the
    widgets were already drawn enabled and a second click was silently dropped.
    """
    text = (question or "").strip()
    if not text:
        return                                   # empty or whitespace: nothing happens, no error
    if len(text) > MAX_QUESTION_CHARS:
        text = text[:MAX_QUESTION_CHARS].rstrip()
        st.session_state.truncated = True
    else:
        st.session_state.truncated = False
    st.session_state.pending_question = text
    st.session_state.busy = True


def clear_conversation() -> None:
    """Reset everything the conversation owns. Runs before the page renders, by design."""
    st.session_state.messages = []
    st.session_state.pending_question = None
    st.session_state.busy = False


# Streamlit treats a non-emoji string as an image path: "§" raised
# FileNotFoundError -> MediaFileStorageError on the deployed app.
AVATARS = {"user": "🧑", "assistant": "⚖️"}


def avatar(role: str):
    """A valid emoji for this role, or None.

    Streamlit treats any non-emoji string as an image path: passing "§" raised
    FileNotFoundError -> MediaFileStorageError and took the whole app down in production.
    This returns None rather than risk that, so a bad value degrades to the default icon.
    """
    value = AVATARS.get(role)
    try:
        from streamlit.string_util import is_emoji

        return value if value and is_emoji(value) else None
    except Exception:                                            # noqa: BLE001
        return None


def suggestions() -> None:
    """The example questions. Always available, so a second example can be tried at any time."""
    if not st.session_state.messages:
        st.markdown(
            "<div class='lex-empty'>Ask a question in plain language. The assistant answers only "
            "from the ingested documents and cites the page. If the documents do not cover it, "
            "it will say so.</div>",
            unsafe_allow_html=True,
        )
        st.write("")
    busy = st.session_state.get("busy", False)
    columns = st.columns(2)
    for index, example in enumerate(EXAMPLES):
        columns[index % 2].button(
            example,
            key=f"sug-{index}",
            use_container_width=True,
            on_click=queue_question,
            args=(example,),
            disabled=busy,
        )


# --------------------------------------------------------------------- rendering
def render_message(message: dict) -> None:
    """Draw one stored message. Everything on screen comes from session state."""
    with st.chat_message(message["role"], avatar=avatar(message["role"])):
        st.markdown(message["content"])

        if message.get("sources"):
            source_cards(message["passages"], message.get("question", ""),
                         message.get("evidence_query", ""))
        if message.get("trace"):
            trace_panel(message)
        if message.get("mode"):
            st.caption(
                f"{message['mode']} · retrieval {message.get('retrieval_ms', 0)} ms · "
                f"model {message.get('llm_ms', 0)} ms · total {message.get('total_ms', 0)} ms"
            )
        if message.get("confidence") == "low":
            st.caption("Low confidence — this answer rests on a provisional match.")
        if message.get("error"):
            st.caption(f"error: {str(message['error'])[:220]}")

        query_id = message.get("query_id")
        is_error = bool(message.get("error")) and not message.get("mode")
        if message["role"] == "assistant" and query_id and not is_error:
            left, right, _ = st.columns([1, 1, 6])
            if left.button("Helpful", key=f"up-{message['id']}", use_container_width=True):
                set_feedback(query_id, "up")
                st.toast("Feedback saved")
            if right.button("Not helpful", key=f"down-{message['id']}", use_container_width=True):
                set_feedback(query_id, "down")
                st.toast("Feedback saved")


# --------------------------------------------------------------------- the pipeline
def ask(question: str) -> dict:
    """Run the pipeline. Never raises: a failure becomes a result the UI can render."""
    try:
        return answer_question(question, history=list(st.session_state.messages))
    except Exception as exc:                                     # noqa: BLE001
        return {"__error__": f"{type(exc).__name__}: {exc}"}


def build_messages(question: str, result: dict) -> list[dict]:
    """The two messages a question produces, in the shape the renderer expects.

    Every message carries a unique id, and every widget key is derived from it. A deterministic
    id would collide when the same question fails twice, and Streamlit raises DuplicateWidgetID.
    """
    user = {"role": "user", "content": question, "id": uuid.uuid4().hex[:8]}

    if "__error__" in result:
        assistant = {
            "role": "assistant",
            "content": "Something went wrong while answering that question. "
                       "The error is shown below.",
            "error": result["__error__"],
            "id": uuid.uuid4().hex[:8],
        }
        return [user, assistant]

    assistant = {
        "role": "assistant",
        "content": result.get("answer") or "(the pipeline returned no text)",
        "question": question,
        "evidence_query": result.get("evidence_query", ""),
        "sources": result.get("sources", []),
        "passages": result.get("passages", []),
        "trace": result.get("trace", []),
        "mode": result.get("mode", ""),
        "retrieval_ms": result.get("retrieval_ms", 0),
        "llm_ms": result.get("llm_ms", 0),
        "total_ms": result.get("total_ms", 0),
        "confidence": result.get("confidence", ""),
        "error": result.get("error", ""),
        "query_id": result.get("query_id", ""),
        "id": uuid.uuid4().hex[:8],
    }
    return [user, assistant]


# --------------------------------------------------------------------------- page
def main() -> None:
    init_state()

    # Safety: a run that ends with busy set and nothing queued would leave the UI locked
    # forever. Clear it, so the page can never become permanently disabled.
    if st.session_state.busy and not st.session_state.pending_question:
        st.session_state.busy = False

    header()
    warm_embeddings()
    ensure_index()
    sidebar()

    try:
        empty_index = retriever.stats()["chunks"] == 0
    except Exception:                                            # noqa: BLE001
        empty_index = True
    if empty_index:
        st.warning(
            "No documents indexed yet. Put PDFs in `data/documents/` and run "
            "`python -m scripts.ingest --reset`."
        )

    with st.expander("About this project — what it does and how it works"):
        st.markdown(
            "**The problem.** Indian IP law sits in long, dense statutes. A general chatbot answers "
            "fluently from memory and sometimes invents a section number — and a wrong legal answer "
            "looks exactly like a right one.\n\n"
            "**What this does.** It searches two Acts, retrieves the passages that match your question, "
            "and answers using only those, citing the document and page for every claim. If the "
            "documents do not cover the question, it refuses instead of guessing.\n\n"
            "**How it works.** Clean and chunk the PDFs, embed them locally, search by meaning *and* "
            "by exact statutory wording, grade the evidence as strong, provisional or reject, then "
            "answer — or refuse before any model call. When the evidence is weak it rephrases and "
            "searches again, up to four times, and shows every attempt under *How the agent searched*."
        )
        st.markdown(
            "**Corpus:** Patents Act, 1970 (69 pages, as amended to 01-08-2024) and Trade Marks Act, "
            "1999 (51 pages, as published by IP India). Questions outside these two Acts are refused "
            "by design. General information, not legal advice."
        )

    # the examples stay on the page, so a second question can be tried without reloading
    suggestions()

    # every answer on screen comes from state, so it survives any rerun
    for message in st.session_state.messages:
        render_message(message)

    typed = st.chat_input("Ask about patents or trade marks …",
                          disabled=st.session_state.get("busy", False))
    if typed:
        queue_question(typed)

    # ---------------------------------------------------------------- one processing block
    pending = st.session_state.get("pending_question")
    if pending and st.session_state.get("busy", False):
        # Show the question being answered, so the spinner has context. This is a transient
        # render: the run ends in st.rerun(), and the question then appears once from messages.
        with st.chat_message("user", avatar=avatar("user")):
            st.markdown(pending)
        if st.session_state.get("truncated"):
            st.caption(f"Your question was longer than {MAX_QUESTION_CHARS} characters, "
                       f"so it was shortened before searching.")
        with st.chat_message("assistant", avatar=avatar("assistant")):
            try:
                with st.spinner("Searching the documents …"):
                    result = ask(pending)
            finally:
                st.session_state.busy = False      # always resets, even if the pipeline raised

        st.session_state.messages.extend(build_messages(pending, result))
        st.session_state.pending_question = None
        st.rerun()                                  # once, outside the spinner


if __name__ == "__main__":
    main()
