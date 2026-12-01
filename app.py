"""
MangaScope — Streamlit UI.

One page, top to bottom. Input form → staged agent execution → result cards.
Each agent shows a live status update during execution via st.status.
Fallback agent_status renders a warning badge instead of a blank section.
"""

import re
import streamlit as st
import html
from datetime import date
import threading
import time
from coordinator import run as coordinator_run
from mcp_tools.mcp_server import clean_text, safe_href
from agents import tracker_agent
from agents.tracker_agent import DISCLAIMER

# Helper to escape HTML characters safely inside f-strings using unsafe_allow_html=True
def esc(val) -> str:
    if val is None:
        return ""
    return html.escape(str(val))


def safe_url(url) -> str:
    """Only plain http(s) URLs with a simple host are rendered as links; javascript:, data:, userinfo etc. are dropped."""
    return safe_href(url)


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~])")


def md_escape(text) -> str:
    """Escape Markdown so third-party text shown in Markdown widgets (st.error, st.info...) stays literal."""
    return _MD_SPECIAL.sub(r"\\\1", clean_text(text))


def link(url) -> str:
    url = safe_url(url)
    if not url:
        return ""
    host = url.split("/")[2]
    return f'<a href="{esc(url)}" target="_blank" rel="noopener noreferrer nofollow">{esc(host)}</a>'


def grounding_html(out, from_anilist: bool = False) -> str:
    """Where an answer came from: AniList, saved mappings, web sources, or an explicit 'unverified' label."""
    links = " · ".join(filter(None, (link(u) for u in out.sources[:4])))
    if from_anilist:
        lines = ["📚 Answered from AniList data."]
    elif out.search_status == "cached":
        lines = ["💾 From your saved mappings" + (f" · sources: {links}" if links else " (entered by you).")]
    elif links:
        lines = [f"🔎 Web sources: {links}"]
    elif out.sources or out.search_status == "ok":
        lines = ["🔎 Based on web results whose links were hidden (not plain http/https URLs)."]
    else:
        lines = [f"⚠️ Unverified – no web context (search: {esc(out.search_status or 'not run')})."]
    if getattr(out, "blocked", 0):
        lines.append(f"🛡️ {int(out.blocked)} search result(s) dropped as possible prompt injection.")
    if getattr(out, "screening", "") == "unavailable":
        lines.append("🛡️ Prompt-injection screening was unavailable for this answer; numbers still need a quoted source.")
    if getattr(out, "model", ""):
        lines.append(f"🤖 Answered by {esc(out.model)}")
    return "".join(f'<div class="card-note">{line}</div>' for line in lines)


EVIDENCE_LABELS = {"next_arc": "Arc", "end_chapter": "Arc ends at", "summary": "Quoted from"}


def evidence_html(evidence: dict) -> str:
    """The verbatim source sentences behind each number or name shown on a card."""
    if not evidence:
        return ""
    items = "".join(
        f'<li><strong>{esc(EVIDENCE_LABELS.get(label, label.replace("_", " ")))}</strong>: '
        f'“{esc(proof.get("quote"))}” {link(proof.get("source"))}</li>'
        for label, proof in evidence.items()
    )
    return f'<details class="evidence"><summary>📌 Evidence ({len(evidence)})</summary><ul>{items}</ul></details>'


# ── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="MangaScope 🎌",
    page_icon="🎌",
    layout="centered",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
    }
    .main-header h1 {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #f093fb 50%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.2rem;
    }
    .main-header p {
        color: #888;
        font-size: 1.05rem;
        font-weight: 400;
    }

    /* Result cards */
    .result-card {
        background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(102, 126, 234, 0.25);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(102, 126, 234, 0.15);
    }
    .result-card h3 {
        margin-top: 0;
        font-weight: 700;
        font-size: 1.15rem;
    }
    .result-card .card-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #667eea;
    }
    .result-card .card-label {
        font-size: 0.85rem;
        color: #aaa;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .result-card .card-note {
        font-size: 0.92rem;
        color: #ccc;
        margin-top: 0.5rem;
        font-style: italic;
    }

    /* Fallback warning */
    .fallback-badge {
        background: rgba(255, 193, 7, 0.12);
        border: 1px solid rgba(255, 193, 7, 0.35);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
        color: #ffc107;
        font-size: 0.95rem;
    }
    .fallback-badge .badge-icon {
        font-size: 1.1rem;
        margin-right: 0.4rem;
    }

    /* Stat pills */
    .stat-row {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
        margin-top: 0.75rem;
    }
    .stat-pill {
        background: rgba(102, 126, 234, 0.1);
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 8px;
        padding: 0.4rem 0.85rem;
        font-size: 0.88rem;
        color: #b8c4ff;
    }

    /* Confidence badges */
    .confidence-high {
        color: #4caf50;
        font-weight: 600;
    }
    .confidence-low {
        color: #ff9800;
        font-weight: 600;
    }
    .confidence-unknown {
        color: #f44336;
        font-weight: 600;
    }

    /* Priority badges */
    .priority-high {
        background: rgba(244, 67, 54, 0.15);
        border: 1px solid rgba(244, 67, 54, 0.3);
        color: #f44336;
        border-radius: 6px;
        padding: 0.2rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
    }
    .priority-up-to-date {
        background: rgba(76, 175, 80, 0.15);
        border: 1px solid rgba(76, 175, 80, 0.3);
        color: #4caf50;
        border-radius: 6px;
        padding: 0.2rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
    }

    /* Memory note */
    .memory-note {
        background: rgba(102, 126, 234, 0.08);
        border-left: 3px solid #667eea;
        border-radius: 0 8px 8px 0;
        padding: 0.75rem 1rem;
        margin-top: 1rem;
        font-size: 0.9rem;
        color: #b8c4ff;
    }

    /* Sidebar mapping list: long titles wrap instead of overflowing */
    [data-testid="stSidebar"] [data-testid="stText"] {
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }

    /* Evidence quotes */
    .evidence {
        margin-top: 0.6rem;
        font-size: 0.85rem;
        color: #bbb;
    }
    .evidence summary {
        cursor: pointer;
        color: #b8c4ff;
    }
    .evidence li {
        margin-top: 0.3rem;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #666;
        font-size: 0.8rem;
        margin-top: 2rem;
        padding-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>MangaScope 🎌</h1>
    <p>Your multi-agent manga reading companion</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Abuse limits: a short per-session cooldown and at most two analyses at once (each one spends Groq quota) ──

RUN_COOLDOWN_SECONDS = 10


@st.cache_resource
def _run_slots() -> threading.BoundedSemaphore:
    return threading.BoundedSemaphore(2)


_RUN_SLOTS = _run_slots()


def _cooldown_left() -> int:
    last = st.session_state.get("last_run_at", 0.0)
    return max(0, int(RUN_COOLDOWN_SECONDS - (time.time() - last) + 0.999))


# ── Sidebar: user-verified mappings ──────────────────────────────────────────

with st.sidebar:
    st.header("🔒 Verified mappings")
    st.caption("Chapter numbers you verified. They are used before any web search and never expire.")
    locked = tracker_agent.locked_mappings()
    if not locked:
        st.caption("None yet: use Verify & Lock under an Anime Adaptation result.")
    for key, m in locked.items():
        title = m["title"] if len(m["title"]) <= 60 else m["title"][:57] + "..."
        st.text(f"{title}\nchapters {m['first_chapter'] or '?'} – {m['last_chapter'] or '?'}")
        if st.button("Unlock", key=f"unlock_{key}"):
            tracker_agent.unlock_mapping(key)
            if st.session_state.get("report"):
                st.session_state.flash = "Unlocked. The results below still use the old number until you run again."
            st.rerun()
    st.download_button("⬇️ Export (JSON)", data=tracker_agent.export_locked(), file_name="mangascope_mappings.json",
                       mime="application/json", disabled=not locked, use_container_width=True)
    upload = st.file_uploader("⬆️ Import mappings", type=["json"], help="A file exported from MangaScope.")
    if upload is not None and st.button("Import file", use_container_width=True):
        raw = upload.getvalue()
        if len(raw) > 200_000:
            st.error("File too large (max 200 KB).")
        else:
            imported, problems = tracker_agent.import_locked(raw)  # bytes: strict UTF-8, no silent replacement
            (st.success if imported else st.warning)(f"Imported {imported} mapping(s).")
            for problem in problems[:5]:
                st.text(problem)  # plain text: keys and titles come from the uploaded file

# ── Input Form ───────────────────────────────────────────────────────────────

col1, col2 = st.columns(2)
with col1:
    username = st.text_input(
        "AniList Username",
        value=str(st.query_params.get("user", ""))[:50],
        max_chars=50,
        placeholder="your AniList username",
        help="Letters, numbers, underscores and hyphens. MangaScope reads your AniList manga and anime lists "
             "(no login). After a run it is kept in this page's URL (?user=...), so a bookmark remembers it.",
    )
with col2:
    series_name = st.text_input(
        "Manga Series",
        max_chars=50,
        placeholder="e.g. One Piece",
        help="The manga series you want to check",
    )

# Initialize session state for report and memory note if not present
if "report" not in st.session_state:
    st.session_state.report = None
if "memory_note" not in st.session_state:
    st.session_state.memory_note = ""
if "flash" not in st.session_state:
    st.session_state.flash = ""

run_button = st.button("🚀 Run Agent", use_container_width=True, type="primary")
auto_inputs = st.session_state.pop("auto_run", None)  # re-run after Verify & Lock, for the report that was locked
if auto_inputs:
    run_button, username, series_name = True, auto_inputs[0], auto_inputs[1]

st.caption(f"📅 **Reference date:** {date.today():%B %d, %Y} *(today; agents search the live web as of this date)*")

st.divider()

# ── Agent Execution ──────────────────────────────────────────────────────────

wait = _cooldown_left() if run_button and not auto_inputs else 0
if run_button and wait:
    st.warning(f"Please wait {wait} s before running again (protects your Groq quota).")
elif run_button and not _RUN_SLOTS.acquire(blocking=False):
    st.warning("Another analysis is already running. Try again in a moment.")
elif run_button:
    try:
        st.session_state.last_run_at = time.time()
        if not username or not series_name:
            st.error("Please enter both your AniList username and a manga series name.")
        else:
            # Clear previous state on new run
            st.session_state.report = None
            st.session_state.memory_note = ""

            # Staged rendering — each agent step is visible
            agent_statuses = {}

            with st.status("🔍 Running MangaScope analysis...", expanded=True) as status:
                step_containers = {
                    "progress": st.empty(),
                    "tracker": st.empty(),
                    "recommendation": st.empty(),
                    "community": st.empty(),
                }

                step_labels = {
                    "progress": "📖 Progress Agent",
                    "tracker": "📺 Adaptation Tracker",
                    "recommendation": "🗺️ Recommendation Agent",
                    "community": "💬 Community Agent",
                }

                # Initialize all steps as pending
                for key, container in step_containers.items():
                    container.markdown(f"{step_labels[key]}: ⏳ Pending...")

                def on_step(step_name: str, msg: str):
                    """Callback from coordinator to update UI per-agent."""
                    if step_name in step_containers:
                        if msg.startswith("Done") or msg.startswith("Skipped"):
                            step_containers[step_name].markdown(
                                f"{step_labels[step_name]}: ✅ {md_escape(msg)}"
                            )
                        else:
                            step_containers[step_name].markdown(
                                f"{step_labels[step_name]}: ⏳ {md_escape(msg)}"
                            )

                # Run the coordinator (fetch_community=False by default to avoid spoilers/save API calls)
                result = coordinator_run(username, series_name, on_step=on_step, fetch_community=False)

                if result.validation_error:
                    status.update(label="❌ Validation failed", state="error", expanded=False)
                elif result.report is None:
                    status.update(label="❌ Analysis failed", state="error")
                    st.error("An unexpected error occurred. Please try again.")
                else:
                    status.update(label="✅ Analysis complete!", state="complete")
                    st.session_state.report = result.report
                    st.session_state.report_inputs = (username, series_name)
                    st.session_state.memory_note = result.memory_note
                    if result.report.progress.agent_status == "success":
                        st.query_params["user"] = result.report.username  # remembered in the URL only

            if result.validation_error:
                st.error(result.validation_error)
    finally:
        _RUN_SLOTS.release()

# ── Render Results ───────────────────────────────────────────────────────────

if st.session_state.report:
    report = st.session_state.report
    memory_note = st.session_state.memory_note

    # HTML (escaped), not Markdown: a title like "[x](javascript:...)" or "![x](https://...)" must stay literal text
    st.markdown(f'<h3>Results for <strong>{esc(report.series)}</strong> — <em>{esc(report.username)}</em></h3>',
                unsafe_allow_html=True)

    # Memory note
    if memory_note:
        st.markdown(
            f'<div class="memory-note">ℹ️ {esc(memory_note)}</div>',
            unsafe_allow_html=True,
        )

    if st.session_state.flash:
        st.success(st.session_state.flash)
        st.session_state.flash = ""

    st.markdown("")  # spacer

    # ── Progress Card ────────────────────────────────────────────
    if report.progress.agent_status == "success":
        score_html = ""
        if report.progress.user_score:
            score_val = report.progress.user_score
            if isinstance(score_val, float):
                formatted_score = int(score_val) if score_val.is_integer() else score_val
            else:
                formatted_score = score_val
            suffix = "/100" if score_val > 10 else "/10"
            score_html = f'<div class="stat-pill">Score: <strong>{esc(formatted_score)}{suffix}</strong></div>'
        
        st.markdown(f"""
<div class="result-card">
<h3>📖 Your Progress</h3>
<div class="stat-row">
<div class="stat-pill">Status: <strong>{esc(report.progress.status)}</strong></div>
<div class="stat-pill">Chapters Read: <strong>{esc(report.progress.chapters_read)}</strong></div>
<div class="stat-pill">Volumes Read: <strong>{esc(report.progress.volumes_read)}</strong></div>
{score_html}
</div>
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
<div class="fallback-badge">
<span class="badge-icon">⚠️</span>
<strong>Progress Agent:</strong> {esc(report.progress.message or "Could not retrieve reading progress from AniList.")}
</div>
""", unsafe_allow_html=True)

    # ── Adaptation Card ──────────────────────────────────────────
    a = report.adaptation
    if a.agent_status == "success":
        conf_class = f"confidence-{esc(a.confidence)}"
        episodes_html = ""
        if a.anime_episodes_aired is not None:
            episodes_html = f'<div class="stat-pill">Episodes Aired: <strong>{int(a.anime_episodes_aired)}</strong></div>'

        resume_html = ""
        if a.safe_resume_chapter is not None:
            resume_html = f'<div class="stat-pill">Safe Resume: <strong>Chapter {int(a.safe_resume_chapter)}</strong></div>'
        watched_html = f'<div class="card-note">📺 {esc(a.watched)}</div>' if a.watched else ""
        note = f"{a.note} [{DISCLAIMER}]" if a.confidence == "low" else a.note

        st.markdown(f"""
<div class="result-card">
<h3>📺 Anime Adaptation</h3>
<div class="stat-row">
<div class="stat-pill">Anime: <strong>{esc(a.anime_status)}</strong></div>
{episodes_html}
{resume_html}
<div class="stat-pill">Confidence: <span class="{conf_class}">{esc(a.confidence.upper())}</span></div>
</div>
{watched_html}
<div class="card-note">{esc(note)}</div>
{grounding_html(a, from_anilist=a.basis == "no_adaptation")}
{evidence_html(a.evidence)}
</div>
""", unsafe_allow_html=True)

        # Verify & Lock: confirm or correct the per-season chapter numbers (saved as user-verified, never expire)
        if a.entries_used and a.confidence != "high":
            with st.expander("🔒 Verify & Lock these chapter numbers", expanded=a.safe_resume_chapter is None):
                with st.form("lock_form"):
                    values = []
                    for u in a.entries_used:
                        st.text(f"{u['title']}  (needed: {u['needed'].replace('_', ' ')})")
                        c1, c2 = st.columns(2)
                        first = c1.number_input("First chapter it adapts", min_value=0, max_value=20000, step=1,
                                                value=int(u["first_chapter"] or 0), key=f"lf_{u['anime_id']}",
                                                help="0 = unknown")
                        last = c2.number_input("Last chapter it adapts", min_value=0, max_value=20000, step=1,
                                               value=int(u["last_chapter"] or 0), key=f"ll_{u['anime_id']}",
                                               help="0 = unknown")
                        values.append((u, first or None, last or None))
                    submitted = st.form_submit_button("Save as verified", use_container_width=True)
                if submitted:
                    problems = [f"{u['title']}: enter the {u['needed'].replace('_', ' ')}."
                                for u, f, l in values if (f if u["needed"] == "first_chapter" else l) is None]
                    problems += [f"{u['title']}: the first chapter is after the last." for u, f, l in values if f and l and f > l]
                    if problems:
                        for problem in problems:
                            st.error(md_escape(problem))
                    elif all(tracker_agent.lock_mapping(u["anime_id"], u["title"], f, l, a.sources) for u, f, l in values):
                        st.session_state.flash = "🔒 Saved as verified. Results below are recomputed with your numbers."
                        st.session_state.auto_run = st.session_state.get("report_inputs")
                        st.rerun()
                    else:
                        st.error("Failed to save to the local mappings file.")
    elif a.agent_status == "skipped":
        st.info(f"📺 Adaptation Tracker: {md_escape(a.message or a.note)}")
    else:
        st.markdown(f"""
<div class="fallback-badge">
<span class="badge-icon">⚠️</span>
<strong>Adaptation Tracker:</strong> {esc(a.message or "Could not determine anime-to-manga chapter mapping.")}
</div>
""", unsafe_allow_html=True)

    # ── Recommendation Card ──────────────────────────────────────
    if report.recommendation.agent_status == "success":
        priority = report.recommendation.reading_priority
        priority_class = {"up_to_date": "priority-up-to-date", "unknown": "confidence-unknown"}.get(priority, "priority-high")
        priority_label = "UP TO DATE" if priority == "up_to_date" else priority.upper()

        arc_info = ""
        if report.recommendation.start_chapter is not None:
            chapter_range = f"Ch. {report.recommendation.start_chapter}"
            if report.recommendation.end_chapter:
                chapter_range += f" → {report.recommendation.end_chapter}"
            else:
                chapter_range += " → end unknown"

            remaining_pill = ""
            if report.recommendation.estimated_chapters_remaining is not None:
                remaining_pill = f'<div class="stat-pill">{int(report.recommendation.estimated_chapters_remaining)} chapters in this arc from here</div>'

            arc_info = (
                f'<div class="card-value" style="font-size: 1.3rem; margin-top: 0.5rem;">{esc(report.recommendation.next_arc or "Arc name not verified")}</div>'
                f'<div class="stat-row">'
                f'<div class="stat-pill">{chapter_range}</div>'
                f'{remaining_pill}'
                f'</div>'
            )

        grounding = "" if priority == "up_to_date" else grounding_html(report.recommendation) + evidence_html(report.recommendation.evidence)
        st.markdown(f"""
<div class="result-card">
<h3>🗺️ What to Read Next <span class="{priority_class}">{esc(priority_label)}</span></h3>
{arc_info}
<div class="card-note">{esc(report.recommendation.description)}</div>
{grounding}
</div>
""", unsafe_allow_html=True)
    elif report.recommendation.agent_status == "skipped":
        st.info(f"🗺️ Recommendation Agent: {md_escape(report.recommendation.message)}")
    else:
        st.markdown(f"""
<div class="fallback-badge">
<span class="badge-icon">⚠️</span>
<strong>Recommendation Agent:</strong> {esc(report.recommendation.message or "Could not generate reading recommendation.")}
</div>
""", unsafe_allow_html=True)

    # ── Community Card ───────────────────────────────────────────
    lookup_ok = report.progress.agent_status == "success"
    if report.community_context.agent_status == "success":
        st.markdown(f"""
<div class="result-card">
<h3>💬 Community Buzz</h3>
<div style="font-size: 1rem; color: #ddd; margin-top: 0.5rem; line-height: 1.6;">
{esc(report.community_context.top_discussion_summary)}
</div>
{grounding_html(report.community_context)}
{evidence_html(report.community_context.evidence)}
</div>
""", unsafe_allow_html=True)
    elif report.community_context.agent_status == "skipped" and lookup_ok:
        st.markdown(f"""
<div class="result-card" style="border: 1px dashed rgba(102, 126, 234, 0.45);">
    <h3>💬 Community Buzz</h3>
    <div style="font-size: 0.95rem; color: #aaa; margin-top: 0.5rem; font-style: italic; margin-bottom: 1rem;">
        ⚠️ Community discussion summaries may contain major manga spoilers. Fetch only if you want to see them.
    </div>
</div>
""", unsafe_allow_html=True)

        # On-demand community fetch button (Search Grounded)
        col_c_btn, _ = st.columns([1, 1])
        with col_c_btn:
            if st.button("💬 Fetch Community Buzz", key="fetch_community_buzz_on_demand", use_container_width=True):
                with st.spinner("💬 Fetching recent community discussions..."):
                    from agents import community_agent
                    comm_res = community_agent.run(report.series, report.progress.aliases)
                    st.session_state.report.community_context = comm_res

                    # Update memory.json with final state (only for titles in the user's list)
                    if report.progress.status != "NOT_IN_LIST":
                        try:
                            from memory import save_memory
                            save_memory(
                                username=report.username,
                                series=report.series,
                                chapters_read=report.progress.chapters_read,
                                recommendation_given=report.recommendation.next_arc,
                            )
                        except Exception:
                            pass
                    st.rerun()
    elif report.community_context.agent_status != "skipped":
        st.markdown(f"""
<div class="fallback-badge">
    <span class="badge-icon">⚠️</span>
    <strong>Community Agent:</strong> {esc(report.community_context.message or "Could not retrieve community discussion.")}
</div>
""", unsafe_allow_html=True)

    # ── Footer ──────────────────────────────────────────────────
    st.markdown(f"""
<div class="footer">
Generated at {esc(report.generated_at)} · MangaScope v1.2
</div>
""", unsafe_allow_html=True)
