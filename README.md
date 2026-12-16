# MangaScope 🎌 — Multi-Agent Anime-to-Manga Transition Orchestrator

MangaScope is a multi-agent manga reading companion. It answers one question for anime watchers: **"I watched the anime this far. Which manga chapter do I start from, without spoilers and without skipping anything?"**

It reads your **AniList** manga *and* anime progress, works out which season, ONA or movie you stopped at, and maps that point to a manga chapter. The agents run on the **Groq Cloud API** (`openai/gpt-oss-120b`, with fallback models) and use deterministic sources first: AniList for what aired and what you watched, the series' **Fandom wiki** for episode-to-chapter data, and live web search ([`ddgs`](https://pypi.org/project/ddgs/), with Wikipedia's API as a fallback) only when those run out (and for the optional Community Buzz).

Open **📌 Evidence** to see the wiki data or search excerpt supporting a mapping. For a chapter number extracted by Groq, the app checks that the quoted text states that number. You can supply missing season boundaries with **🔒 Verify & Lock**.

---

## 🏗️ System Architecture & Control Flow

The pipeline is **deterministic first, probabilistic last**: AniList and the fan wiki answer most questions without an LLM call.

```mermaid
flowchart TD
    In[Input: AniList user + manga] --> Progress[Progress Agent: AniList manga + anime lists]
    Progress --> Found{User & title found?}
    Found -- No --> Stop[Stop: show AniList error, no LLM calls]
    Found -- Yes --> UpToDate{Caught up on the manga?}
    UpToDate -- Yes --> End[Up-to-date short-circuit]
    UpToDate -- No --> Tracker[Tracker: your furthest watched entry]
    Tracker --> Partial{Partway through a series?}
    Partial -- Yes --> Episode{Wiki maps the watched episode?}
    Episode -- Yes --> Rec
    Episode -- No --> Store
    Partial -- No --> Store{Locked or cached season mapping?}
    Store -- No --> Wiki{Finished: fan wiki page for its last episode?}
    Wiki -- No --> LLM[LLM over web search, quotes required]
    Store -- Yes --> Rec
    Wiki -- Yes --> Rec
    LLM --> Rec[Recommendation: arc from fan wiki, else quoted web result]
    Rec --> Contract[Coordinator: contract checks]
    Contract --> UI[Streamlit UI]
    UI --> Comm[On-demand Community Agent: spoiler shield]
```

### Core Pipeline Steps

1. **Input sanitization**: the username and title are validated, and invisible characters such as zero-width or right-to-left overrides are removed.
2. **AniList progress**: the Progress Agent resolves the title (exact title matches beat AniList's fuzzy ranking; adult titles are excluded), reads your manga progress, lists the manga's anime adaptations, and reads your watch progress for each. `memory.json` then supplies the chapter you were on last time. If AniList has no such user or title, or cannot be reached, the run stops with a clear message: no LLM calls, nothing cached.
3. **Caught-up check**: if you completed the manga or read every chapter, the tracker and recommendation agents are skipped.
4. **Adaptation mapping (your anime progress)**: the Tracker picks the furthest entry you watched (a series that is still airing counts as further than a film or recap that started after it).
   - *Finished it*: resume after the last chapter that season adapts.
   - *Partway through*: resume after the exact episode you stopped at (fan wiki), or at the start of that season's material.
   - *Watched nothing on AniList*: assume the whole aired anime (and say so).
   - *An unmapped movie*: fall back to the last season you finished (or the last one aired, if AniList has no anime progress), with a note.
   - *No aired anime*: answered from AniList alone.

   For season boundaries, the tracker checks locked or unexpired cached mappings, then the fan wiki's episode page (episodes are numbered along AniList's prequel chain, so a reboot starts again at 1), then the LLM over a web search with a verbatim quote. Numbers from the web, the wiki or an import that go beyond the manga's length, or far beyond what the aired episodes could cover, are discarded (numbers you lock yourself are kept).
5. **Arc recommendation**: the arc containing your resume chapter comes from the fan wiki's chapter page (and its range from the arc page), else from a quoted web result. The text is built from verified fields only.
6. **Coordinator contract checks**: the start chapter is never below `chapters read + 1`, and an unknown resume point is flagged.
7. **On-demand Community Buzz**: runs only when you click it. The summary must rest on a quote from a web result about the series; otherwise the card shows a fallback message.

---

## 🚀 Installation & Setup Guide

You need **Python 3.10 or newer** and a free [Groq API key](https://console.groq.com/keys). There is nothing else to download: the models run on Groq, and AniList, wiki and search data are fetched live on each run. The only data stored on disk is the chapter mappings in `agents/verified_mappings.json`, your reading history in `memory.json` and the last run's trace.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Krishna2805/MangaScope-Multi-Agent-Manga-Reading-Companion.git
cd MangaScope-Multi-Agent-Manga-Reading-Companion
```

### Step 2: Set up a Virtual Environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the script, allow it for this window with `Set-ExecutionPolicy -Scope Process RemoteSigned` and try again.

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Requirements

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

```bash
cp .env.example .env
```

Open `.env` and add your Groq key:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Optional settings (defaults in `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_FALLBACK_MODELS` | `openai/gpt-oss-20b,qwen/qwen3.8-27b:1000` | Tried in order when a model is rate-limited (429), removed or overloaded. `model:N` sets that model's token cap. |
| `GROQ_MAX_TOKENS` | `4000` | Completion-token cap; reasoning models spend part of it reasoning. |
| `GROQ_REASONING_EFFORT` | `low` | For `openai/gpt-oss-*` models. |
| `PROMPT_GUARD_MODEL` | `meta-llama/llama-prompt-guard-2-86m` | Screens web results for prompt injection; `off` disables screening. |
| `MAPPING_TTL_DAYS` | `30` | Days before a cached web mapping is re-checked (locked ones never expire). |
| `MANGASCOPE_TRACE_FILE` | `mangascope_trace.json` | Where the execution trace is written. |

### Step 5: Start the App

```bash
streamlit run app.py
```

It opens at `http://localhost:8501`. The shipped `.streamlit/config.toml` makes it listen on this computer only, caps uploads at 1 MB and hides error details in the browser.

### Run the offline tests

They use canned AniList, wiki and LLM responses, so they need no network, no API key and no AniList account:

```bash
python -m unittest discover -s tests -v
```

---

## 📖 Using It

1. **AniList Username**: your own AniList username. There is no login: MangaScope reads your lists through AniList's public API, so it can only see what your profile shows publicly. After a successful lookup the username is kept in the page URL (`?user=...`), so a bookmark can refill it. The local run trace and saved reading history also include the username.
2. **Manga Series**: e.g. `Frieren`, `Jujutsu Kaisen`, `Demon Slayer`.
3. **🚀 Run Agent**, then read the cards:
   - **Your Progress**: AniList status, chapters and volumes read, score.
   - **Anime Adaptation**: what you watched (from AniList), the safe resume chapter, confidence (`HIGH` = verified by you or determined without a web estimate, `LOW` = from the fan wiki or quoted from a web source, `UNKNOWN` = no source states it), sources, and **📌 Evidence** with the available source excerpts.
   - **🔒 Verify & Lock these chapter numbers**: confirm or correct the season's first/last chapter. Saving a lock recomputes the report. Locked season boundaries take precedence over season-level searches and never expire.
   - **What to Read Next**: the arc containing your resume chapter and where it ends, with evidence.
   - **Community Buzz (spoiler shield)**: loads only when you click **💬 Fetch Community Buzz**.
4. **Sidebar → Verified mappings**: every number you locked, with **Unlock**, **Export (JSON)** and **Import** (for sharing verified mappings between machines).

---

## 🛡️ Security

MangaScope treats everything from the web, the fan wiki, AniList and imported files as untrusted:

- **Output**: all third-party text is HTML-escaped; Markdown-rendering widgets get escaped text; links are rendered only for plain `http(s)` URLs with `rel="noopener noreferrer nofollow"`.
- **Prompt injection**: web results are screened by Llama Prompt Guard 2 (results that look like instructions are dropped and the card says so); the system prompt marks results as data; source-link fields are omitted from the prompt; and no model text is trusted on its own. Chapter numbers extracted by the model need a verbatim quote that states them as chapters (negated, decimal or price-like matches are rejected), must be plausible for the episodes aired, and the start chapter and recommendation text come from code.
- **Imports and local files**: mapping imports enforce strict JSON (no duplicate keys, UTF-8 only, nesting and size limits), type-checked fields, `http(s)`-only sources; the mapping and memory files are written atomically under a lock, and a corrupt file is set aside instead of overwritten.
- **Abuse limits**: a short per-session cooldown and at most two analyses at a time protect your Groq quota.

---

## 🔒 Privacy & Local State Management

Runtime files stay out of the repository (all are in `.gitignore`):

- **`memory.json`**: your run history (last chapter read per series), updated only after a successful lookup of a title on your list.
- **`agents/verified_mappings.json`**: per-season chapter mappings (key `anime:<AniList id>`). Created on first run from the tracked seed `agents/verified_mappings.example.json`. Web entries expire after `MAPPING_TTL_DAYS`; locked ones never do.
- **`mangascope_trace.json`**: the latest coordinator trace. Input validation failures return before writing it. The default location is the project folder and can be overridden with `MANGASCOPE_TRACE_FILE`.
