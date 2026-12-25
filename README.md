# MangaScope

MangaScope maps your AniList anime and manga progress to the exact manga chapter to resume from without spoilers or skipped chapters.

It queries **AniList** for your watch and reading lists, checks the series' **Fandom wiki** for episode-to-chapter and arc data, and falls back to live web search ([`ddgs`](https://pypi.org/project/ddgs/), then Wikipedia's API) paired with the **Groq Cloud API** (`openai/gpt-oss-120b`, with fallback models) only when deterministic lookups cannot answer. Any LLM-extracted chapter or arc requires a verbatim quote from the search results. You can override or supply missing season boundaries with **Verify & Lock**.

## Architecture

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

Key pipeline rules:

1. **Input validation**: invisible characters (zero-width, bidi overrides, control codes) are stripped and inputs are checked before querying AniList or writing traces.
2. **AniList lookup**: exact title matches beat AniList's fuzzy search ranking and adult titles are excluded. On missing user/title or API failure, the run stops with no LLM calls or writes.
3. **Caught-up short-circuit**: if the manga is `COMPLETED` on AniList or `chapters_read >= total_chapters`, the tracker and recommendation agents are skipped.
4. **Adaptation mapping**: picks the furthest watched entry (an airing TV/ONA series outranks a later film or recap):
   - *Finished*: resumes after the last chapter adapted.
   - *Partway through*: checks the fan wiki for the exact episode watched, else starts at the season's first chapter.
   - *Watched nothing on AniList*: assumes all aired anime was watched.
   - *Unmapped movie*: falls back to the last finished season (or last aired if no anime progress is tracked).
   - *No aired anime*: answered directly from AniList.

   Episode numbers follow AniList `PREQUEL` chains so reboots reset at episode 1. Web, wiki, and imported numbers past the manga length or episode plausibility bounds are discarded (user-locked numbers are kept).
5. **Coordinator checks**: `start_chapter` is clamped to at least `chapters_read + 1`, and unknown resume points are flagged.
6. **Community Buzz**: runs only on button click and requires a verbatim quote from a search result about the series.

## Setup

Requires **Python 3.10+** and a [Groq API key](https://console.groq.com/keys). No local model weights or datasets are downloaded; models run on Groq and AniList/wiki/search data is fetched live.

1. Clone the repository:

```bash
git clone https://github.com/Krishna2805/MangaScope-Multi-Agent-Manga-Reading-Companion.git
cd MangaScope-Multi-Agent-Manga-Reading-Companion
```

2. Create and activate a virtual environment:

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Configure environment variables:

```bash
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env` (`GROQ_MODEL` defaults to `openai/gpt-oss-120b`). Optional variables from `.env.example`:

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_FALLBACK_MODELS` | `openai/gpt-oss-20b,qwen/qwen3.8-27b:1000` | Fallback chain on rate limit (429), decommissioned model, or overload (`model:N` caps tokens). |
| `GROQ_MAX_TOKENS` | `4000` | Completion-token cap per call (reasoning models share this budget). |
| `GROQ_REASONING_EFFORT` | `low` | Reasoning effort for `openai/gpt-oss-*` models. |
| `PROMPT_GUARD_MODEL` | `meta-llama/llama-prompt-guard-2-86m` | Screens search snippets for prompt injection (`off` disables). |
| `MAPPING_TTL_DAYS` | `30` | Days before cached web/wiki mappings expire (user locks never expire). |
| `MANGASCOPE_TRACE_FILE` | `mangascope_trace.json` | Output path for the execution trace. |

5. Start the app:

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. The included `.streamlit/config.toml` binds to `localhost`, caps uploads at 1 MB, and hides browser error tracebacks.

### Offline tests

Uses mocked AniList, wiki, and LLM responses (no network, API key, or AniList account required):

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

## Usage

1. Enter your public **AniList Username** (no login; kept in `?user=...` after a successful lookup) and a **Manga Series** name, then click **🚀 Run Agent**.
2. Inspect the **Your Progress**, **Anime Adaptation** (`HIGH` = user-locked or no anime to skip, `LOW` = fan wiki or quoted web source, `UNKNOWN` = unverified), and **What to Read Next** cards, along with **📌 Evidence** excerpts.
3. Use **🔒 Verify & Lock these chapter numbers** to store confirmed season boundaries and recompute the report, or manage/export/import locked mappings from the sidebar.
4. Click **💬 Fetch Community Buzz** only if you want live web discussion summaries.

## Security

- **Output hygiene**: third-party text is HTML-escaped (and Markdown-escaped inside Streamlit status widgets); only plain `http(s)` URLs render as links with `rel="noopener noreferrer nofollow"`.
- **Prompt-injection defense**: search snippets are screened with Llama Prompt Guard 2, URLs are omitted from prompts, and LLM numbers/arcs are discarded unless backed by a verbatim quote (rejecting negations, decimals, prices, and implausible chapter counts).
- **Storage & quota limits**: JSON imports reject duplicate keys, non-UTF-8 bytes, excessive nesting, and invalid URLs; stores write atomically under a lock and set aside corrupt files instead of overwriting; UI runs use a 10 s per-session cooldown and a 2-slot concurrency cap.

## Local state

All runtime files are git-ignored:

- `memory.json`: last chapters read per user/series, updated only after a successful lookup of a listed manga.
- `agents/verified_mappings.json`: cached and user-locked mappings keyed by `anime:<AniList id>`, seeded from `agents/verified_mappings.example.json`.
- `mangascope_trace.json`: trace from the most recent valid run (override via `MANGASCOPE_TRACE_FILE`).
