"""SourceMind AI - a NotebookLM-style study workspace (Streamlit + Gemini + SQLite)."""
import csv, html, io, json, os, re, sqlite3, time
from datetime import datetime

import requests
import streamlit as st
import streamlit.components.v1 as components
from bs4 import BeautifulSoup
from docx import Document
from google import genai
from google.genai import types
from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="SourceMind AI", page_icon="🧠", layout="wide")
DB_PATH = os.environ.get("SOURCEMIND_DB", "sourcemind.db")
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# ------------------------------------------------------------------ database
@st.cache_resource
def db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS sources(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, kind TEXT, added TEXT);
    CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY AUTOINCREMENT, source_id INTEGER, loc TEXT, text TEXT);""")
    con.commit()
    return con

def list_sources():
    return db().execute("SELECT s.id,s.name,s.kind,s.added,COUNT(c.id) FROM sources s LEFT JOIN chunks c ON c.source_id=s.id GROUP BY s.id ORDER BY s.id").fetchall()

def all_chunks():
    return db().execute("SELECT s.name,c.loc,c.text,s.id FROM chunks c JOIN sources s ON s.id=c.source_id ORDER BY s.id,c.id").fetchall()

def save_source(name, kind, chunks):
    if not chunks:
        raise ValueError("No readable text was found.")
    cur = db().execute("INSERT INTO sources(name,kind,added) VALUES(?,?,?)", (name, kind, datetime.now().strftime("%Y-%m-%d %H:%M")))
    db().executemany("INSERT INTO chunks(source_id,loc,text) VALUES(?,?,?)", [(cur.lastrowid, l, t) for l, t in chunks])
    db().commit()

def remove_source(sid):
    db().execute("DELETE FROM chunks WHERE source_id=?", (sid,))
    db().execute("DELETE FROM sources WHERE id=?", (sid,))
    db().commit()

def clear_all():
    db().executescript("DELETE FROM chunks; DELETE FROM sources;")
    db().commit()
    for k in ("messages", "outputs"):
        st.session_state.pop(k, None)

# ------------------------------------------------------------------ ingestion
def chunk_segments(segments, size=220, overlap=40):
    """segments: [(location, text)] -> [(location, chunk_text)] with word-window chunking."""
    out = []
    for loc, text in segments:
        words = re.sub(r"[ \t]+", " ", text).split()
        if not words:
            continue
        step = size - overlap
        for i in range(0, len(words), step):
            piece = " ".join(words[i:i + size])
            if len(piece) > 20:
                out.append((loc, piece))
            if i + size >= len(words):
                break
    return out

def parse_upload(f):
    name, ext = f.name, f.name.lower().rsplit(".", 1)[-1]
    data = f.getvalue()
    if not data:
        raise ValueError("The file is empty.")
    segs = []
    if ext == "pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                reader.decrypt("")
            for n, page in enumerate(reader.pages, 1):
                segs.append((f"p.{n}", page.extract_text() or ""))
        except Exception as e:
            raise ValueError(f"Corrupted or unreadable PDF ({e}).")
    elif ext == "docx":
        try:
            d = Document(io.BytesIO(data))
            text = "\n".join(p.text for p in d.paragraphs)
            for t in d.tables:
                for r in t.rows:
                    text += "\n" + " | ".join(c.text.strip() for c in r.cells)
            segs.append(("doc", text))
        except Exception as e:
            raise ValueError(f"Corrupted or unreadable DOCX ({e}).")
    elif ext in ("txt", "md", "markdown", "csv"):
        text = None
        for enc in ("utf-8-sig", "utf-16", "latin-1"):
            try:
                text = data.decode(enc)
                break
            except Exception:
                continue
        if ext == "csv":
            rows = list(csv.reader(io.StringIO(text)))
            if not rows:
                raise ValueError("The CSV is empty.")
            head = rows[0]
            for i in range(1, len(rows), 25):
                block = "\n".join("; ".join(f"{h}: {v}" for h, v in zip(head, r)) for r in rows[i:i + 25])
                segs.append((f"rows {i}-{min(i + 24, len(rows) - 1)}", block))
        else:
            segs.append(("text", text))
    else:
        raise ValueError(f"Unsupported file type '.{ext}'. Use PDF, DOCX, TXT, MD or CSV.")
    chunks = chunk_segments(segs)
    if not chunks:
        raise ValueError("No readable text found (scanned/image-only PDFs need OCR).")
    return name, ext, chunks

def parse_url(url):
    if not re.match(r"https?://", url):
        raise ValueError("Enter a full URL starting with http:// or https://")
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0 SourceMindAI"})
        r.raise_for_status()
    except Exception as e:
        raise ValueError(f"Could not fetch the page ({e}).")
    soup = BeautifulSoup(r.text, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        t.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    text = "\n".join(p.get_text(" ", strip=True) for p in soup.find_all(["h1", "h2", "h3", "p", "li"]))
    return title[:80], "web", chunk_segments([("page", text)])

def mmss(sec):
    sec = int(sec)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:02d}:{sec % 60:02d}"

def parse_youtube(url):
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([\w-]{11})", url)
    if not m:
        raise ValueError("That does not look like a YouTube video URL.")
    vid = m.group(1)
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            items = [(i["start"], i["text"]) for i in YouTubeTranscriptApi.get_transcript(vid)]
        else:
            api = YouTubeTranscriptApi()
            try:
                tr = api.fetch(vid, languages=["en", "en-US", "en-GB"])
            except Exception:
                tr = next(iter(api.list(vid))).fetch()
            items = [(s.start, s.text) for s in tr]
    except Exception as e:
        raise ValueError(f"Transcript unavailable or blocked ({type(e).__name__}). Use the manual transcript paste option.")
    segs, start, buf = [], None, []
    for s, t in items:
        if start is None:
            start = s
        buf.append(t.replace("\n", " "))
        if s - start >= 45:
            segs.append((f"t={mmss(start)}", " ".join(buf)))
            start, buf = None, []
    if buf:
        segs.append((f"t={mmss(start)}", " ".join(buf)))
    return f"YouTube {vid}", "youtube", chunk_segments(segs, size=120, overlap=15)

# ------------------------------------------------------------------ retrieval + Gemini
def retrieve(query, k=6):
    rows = all_chunks()
    if not rows:
        return []
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        X = vec.fit_transform([r[2] for r in rows] + [query])
        sims = cosine_similarity(X[-1], X[:-1])[0]
    except ValueError:
        return rows[:k]
    top = [i for i in sims.argsort()[::-1][:k] if sims[i] > 0]
    return [rows[i] for i in top] or rows[:k]

def build_context(max_chars=60000):
    rows, by = all_chunks(), {}
    for r in rows:
        by.setdefault((r[3], r[0]), []).append(r)
    if not by:
        return ""
    budget, parts = max_chars // len(by), []
    for (_, name), chs in by.items():
        used, step = 0, max(1, len(chs) * 600 // budget) if budget else 1
        parts.append(f"=== SOURCE: {name} ===")
        for c in chs[::step]:
            if used + len(c[2]) > budget:
                break
            parts.append(f"[{name} · {c[1]}] {c[2]}")
            used += len(c[2])
    return "\n".join(parts)

def llm(prompt, system=None, as_json=False):
    key = st.session_state.get("api_key") or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise RuntimeError("Add your Gemini API key in the sidebar first (free at aistudio.google.com/apikey).")
    client = genai.Client(api_key=key)
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.4,
                                      response_mime_type="application/json" if as_json else None)
    last = None
    for attempt in range(3):
        try:
            r = client.models.generate_content(model=st.session_state.get("model", DEFAULT_MODEL), contents=prompt, config=cfg)
            if r.text:
                return r.text
            raise RuntimeError("Gemini returned an empty answer (possibly blocked by safety filters).")
        except Exception as e:
            last = e
            if not re.search(r"429|500|503|overload|unavailable", str(e), re.I):
                break
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Gemini error: {str(last)[:300]}")

def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
        if m:
            return json.loads(m.group(1))
        raise RuntimeError("The model returned malformed JSON. Please try again.")

# ------------------------------------------------------------------ studio definitions
TOOLS = {
    "Document summary": ("Write a clear summary: a 3-sentence overview, then key points as bullets, then main conclusions.", "text"),
    "Detailed study guide": ("Create a detailed study guide with markdown headings: Overview, Key Concepts (with definitions), Important Facts, Common Misconceptions, Study Tips, Review Checklist.", "text"),
    "Important Q&A": ("Write 10 important questions with thorough answers. Format: '### Q1. question' then the answer.", "text"),
    "Flashcards": ("Create flashcards covering the most important concepts.", "cards"),
    "Interactive MCQ quiz": ("Create multiple-choice questions testing understanding.", "quiz"),
    "Mind map (Mermaid)": ("Create a mind map of the sources.", "mindmap"),
    "Podcast discussion script": ("Write an engaging podcast script between two hosts, Alex and Sam, explaining the material simply. Every line must start with 'Alex:' or 'Sam:'. About 30-40 lines, with an intro and outro.", "text"),
    "Presentation outline": ("Create a presentation outline: title slide, then 8-12 slides each with a '## Slide N: title', 3-5 bullets and a one-line speaker note.", "text"),
    "Research report": ("Write a structured research report: Title, Abstract, Introduction, Main Findings (sections), Discussion, Conclusion, and a list of sources used.", "text"),
    "Compare documents": ("Compare the uploaded sources: similarities, differences, a markdown comparison table, contradictions, and a synthesis. Refer to each source by name.", "text"),
}
SYSTEM = ("You are SourceMind AI, a study assistant. Use ONLY the provided sources. Cite sources like [filename · p.3]. "
          "If the sources do not contain the answer, say so plainly. Never invent facts.")

def run_tool(tool, n, focus):
    instr, kind = TOOLS[tool]
    ctx = build_context()
    f = f"\nFocus especially on: {focus}" if focus else ""
    head = f"SOURCES:\n{ctx}\n\nTASK: {instr}{f}\n"
    if kind == "cards":
        data = parse_json(llm(head + f'Return a JSON array of exactly {n} objects: {{"front": "...", "back": "..."}}.', SYSTEM, True))
        data = [d for d in data if isinstance(d, dict) and d.get("front") and d.get("back")]
        text = "\n\n".join(f"Q: {d['front']}\nA: {d['back']}" for d in data)
    elif kind == "quiz":
        raw = parse_json(llm(head + f'Return a JSON array of exactly {n} objects: {{"question": "...", "options": ["A","B","C","D"], "answer": 0, "explanation": "..."}} where answer is the 0-based index of the correct option and options has exactly 4 distinct entries.', SYSTEM, True))
        data = [q for q in raw if isinstance(q, dict) and isinstance(q.get("options"), list) and len(q["options"]) >= 2
                and isinstance(q.get("answer"), int) and 0 <= q["answer"] < len(q["options"])]
        text = "\n\n".join(f"{i+1}. {q['question']}\n" + "\n".join(f"   {'ABCDEF'[j]}. {o}" for j, o in enumerate(q["options"])) +
                           f"\n   Answer: {'ABCDEF'[q['answer']]} - {q.get('explanation','')}" for i, q in enumerate(data))
    elif kind == "mindmap":
        out = llm(head + "Return ONLY Mermaid mindmap syntax: first line 'mindmap', second line '  root((Topic))', then 2-space indented branches (3-6 main branches, 2-4 children each). Node text must be short plain words: no parentheses, brackets, quotes or colons.", SYSTEM)
        data = re.sub(r"```(?:mermaid)?", "", out).strip()
        data = data[data.find("mindmap"):] if "mindmap" in data else "mindmap\n  root((Topic))\n" + data
        text = data
    else:
        data = text = llm(head + "Use markdown. " , SYSTEM)
    if kind in ("cards", "quiz") and not data:
        raise RuntimeError("The model returned no usable items. Please try again.")
    return {"kind": kind, "data": data, "text": text, "gid": int(time.time() * 1000), "tool": tool}

# ------------------------------------------------------------------ renderers & export
def show_cards(cards, gid):
    k = f"fc{gid}"
    st.session_state.setdefault(k, 0)
    def nav(d):
        st.session_state[k] = (st.session_state[k] + d) % len(cards)
        st.session_state[k + "f"] = False
    def flip():
        st.session_state[k + "f"] = not st.session_state.get(k + "f", False)
    i = st.session_state[k] % len(cards)
    st.caption(f"Card {i + 1} of {len(cards)}")
    st.info(f"**{cards[i]['front']}**")
    if st.session_state.get(k + "f"):
        st.success(cards[i]["back"])
    c1, c2, c3 = st.columns(3)
    c1.button("⬅ Previous", on_click=nav, args=(-1,), key=f"p{gid}")
    c2.button("🔄 Flip card", on_click=flip, key=f"f{gid}")
    c3.button("Next ➡", on_click=nav, args=(1,), key=f"n{gid}")

def show_quiz(qs, gid):
    with st.form(f"quiz{gid}"):
        for n, q in enumerate(qs):
            st.markdown(f"**{n + 1}. {q['question']}**")
            st.radio("Answer", q["options"], index=None, key=f"q{gid}_{n}", label_visibility="collapsed")
        done = st.form_submit_button("Submit quiz", type="primary")
    if done:
        score = 0
        for n, q in enumerate(qs):
            pick, right = st.session_state.get(f"q{gid}_{n}"), q["options"][q["answer"]]
            if pick == right:
                score += 1
                st.success(f"Q{n + 1}: Correct ✅ — {q.get('explanation', '')}")
            else:
                st.error(f"Q{n + 1}: {'Not answered' if pick is None else 'Wrong'} ❌ — correct answer: **{right}**. {q.get('explanation', '')}")
        st.metric("Your score", f"{score}/{len(qs)}", f"{round(100 * score / len(qs))}%")

def show_mermaid(code):
    page = f"""<pre class="mermaid" style="text-align:center">{html.escape(code)}</pre>
    <script type="module">import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.esm.min.mjs';
    mermaid.initialize({{startOnLoad:true,theme:'default'}});</script>"""
    components.html(page, height=600, scrolling=True)
    with st.expander("Mermaid code (paste into mermaid.live)"):
        st.code(code, language="text")

def esc(t):
    t = html.escape(t.encode("latin-1", "replace").decode("latin-1"))
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)

def make_pdf(title, text):
    buf, styles = io.BytesIO(), getSampleStyleSheet()
    story = [Paragraph(esc(title), styles["Title"]), Spacer(1, 10)]
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            story.append(Spacer(1, 6))
        elif line.startswith("#"):
            story.append(Paragraph(esc(line.lstrip("# ")), styles["Heading2"]))
        else:
            line = re.sub(r"^[-*] ", "• ", line)
            story.append(Paragraph(esc(line), styles["BodyText"]))
    SimpleDocTemplate(buf, pagesize=A4).build(story)
    return buf.getvalue()

def downloads(title, text, key):
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇ Markdown", text, f"{title}.md", "text/markdown", key=f"m{key}")
    c2.download_button("⬇ Text", text, f"{title}.txt", "text/plain", key=f"t{key}")
    c3.download_button("⬇ PDF", make_pdf(title, text), f"{title}.pdf", "application/pdf", key=f"p{key}")

def speak(text, podcast=False):
    from gtts import gTTS
    text = re.sub(r"[#*_`>|]", "", text)
    turns = [(("co.uk" if l.startswith("Sam:") else "com"), l.split(":", 1)[1].strip())
             for l in text.split("\n") if re.match(r"(Alex|Sam):", l)] if podcast else []
    if not turns:
        turns = [("com", text[:8000])]
    audio = io.BytesIO()
    for tld, t in turns[:60]:
        if t.strip():
            gTTS(t, lang="en", tld=tld).write_to_fp(audio)
    return audio.getvalue()

# ------------------------------------------------------------------ sidebar
st.session_state.setdefault("messages", [])
st.session_state.setdefault("outputs", {})
with st.sidebar:
    st.title("🧠 SourceMind AI")
    st.session_state["api_key"] = st.text_input("Gemini API key", type="password", value=st.session_state.get("api_key", os.environ.get("GEMINI_API_KEY", "")), help="Free key: aistudio.google.com/apikey")
    st.session_state["model"] = st.text_input("Gemini model", value=st.session_state.get("model", DEFAULT_MODEL))
    st.divider()
    st.subheader("➕ Add sources")
    t1, t2, t3 = st.tabs(["Files", "Website", "YouTube"])
    with t1:
        files = st.file_uploader("PDF, DOCX, TXT, MD, CSV", type=None, accept_multiple_files=True)
        if st.button("Process files", disabled=not files):
            with st.status("Processing…", expanded=True) as stt:
                for f in files:
                    try:
                        save_source(*parse_upload(f))
                        st.write(f"✅ {f.name}")
                    except Exception as e:
                        st.write(f"❌ {f.name}: {e}")
                stt.update(label="Done", state="complete")
            st.rerun()
    with t2:
        url = st.text_input("Website URL")
        if st.button("Add website", disabled=not url):
            try:
                with st.spinner("Fetching…"):
                    save_source(*parse_url(url.strip()))
                st.rerun()
            except Exception as e:
                st.error(str(e))
    with t3:
        st.caption("Uses the video's captions/transcript only. It does NOT analyze the actual video footage.")
        yurl = st.text_input("YouTube URL")
        if st.button("Fetch transcript", disabled=not yurl):
            try:
                with st.spinner("Fetching transcript…"):
                    save_source(*parse_youtube(yurl.strip()))
                st.rerun()
            except Exception as e:
                st.error(str(e))
        with st.expander("Manual transcript paste (fallback)"):
            mname = st.text_input("Video title", "YouTube transcript")
            mtext = st.text_area("Paste transcript (timestamps like 02:15 are kept)", height=150)
            if st.button("Add pasted transcript", disabled=not mtext.strip()):
                try:
                    save_source(mname, "youtube-manual", chunk_segments([("pasted", mtext)], 120, 15))
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
    st.divider()
    srcs = list_sources()
    st.subheader(f"📚 Sources ({len(srcs)})")
    for sid, name, kind, added, nch in srcs:
        a, b = st.columns([5, 1])
        a.markdown(f"**{name}**  \n`{kind}` · {nch} chunks")
        if b.button("🗑", key=f"rm{sid}", help="Remove"):
            remove_source(sid)
            st.rerun()
    if srcs and st.button("Clear workspace", type="secondary"):
        clear_all()
        st.rerun()
    with st.expander("💾 Library backup (commit to GitHub)"):
        lib = {"sources": [{"name": n, "kind": k, "chunks": [[c[1], c[2]] for c in all_chunks() if c[3] == i]} for i, n, k, _, _ in srcs]}
        st.download_button("Export library JSON", json.dumps(lib), "sourcemind_library.json", "application/json")
        up = st.file_uploader("Import library JSON", type="json", key="libup")
        if up and st.button("Import"):
            try:
                for s in json.loads(up.getvalue())["sources"]:
                    save_source(s["name"], s["kind"], [tuple(c) for c in s["chunks"]])
                st.rerun()
            except Exception as e:
                st.error(f"Invalid library file ({e})")

# ------------------------------------------------------------------ main
st.header("SourceMind AI")
st.caption("Chat with your documents, generate study material, and learn by listening — grounded only in your sources.")
if not srcs:
    st.info("👈 Add a file, website or YouTube transcript in the sidebar to begin.")
chat_tab, studio_tab, audio_tab, export_tab = st.tabs(["💬 Chat", "🎓 Studio", "🔊 Audio learning", "📤 Export"])

with chat_tab:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("cites"):
                with st.expander("Sources used"):
                    for c in m["cites"]:
                        st.caption(f"**{c[0]} · {c[1]}** — {c[2][:250]}…")
    if q := st.chat_input("Ask a question about your sources", disabled=not srcs):
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            try:
                hits = retrieve(q)
                ctx = "\n\n".join(f"[{h[0]} · {h[1]}]\n{h[2]}" for h in hits)
                hist = "\n".join(f"{m['role']}: {m['content']}" for m in st.session_state.messages[-7:-1])
                with st.spinner("Thinking…"):
                    ans = llm(f"CONVERSATION SO FAR:\n{hist}\n\nSOURCE EXCERPTS:\n{ctx}\n\nQUESTION: {q}", SYSTEM)
                st.markdown(ans)
                st.session_state.messages.append({"role": "assistant", "content": ans, "cites": hits})
            except Exception as e:
                st.error(str(e))

with studio_tab:
    if not srcs:
        st.info("Add sources to use the Studio.")
    else:
        tool = st.selectbox("Studio tool", list(TOOLS))
        kind = TOOLS[tool][1]
        n = 10
        if kind == "cards":
            n = st.slider("Number of flashcards", 5, 30, 12)
        if kind == "quiz":
            n = st.slider("Number of questions", 3, 20, 8)
        focus = st.text_input("Optional focus (topic, chapter, audience)")
        if tool == "Compare documents" and len(srcs) < 2:
            st.warning("Add at least two sources to compare.")
        elif st.button(f"✨ Generate {tool}", type="primary"):
            try:
                with st.spinner("Generating…"):
                    st.session_state.outputs[tool] = run_tool(tool, n, focus)
            except Exception as e:
                st.error(str(e))
        out = st.session_state.outputs.get(tool)
        if out:
            st.divider()
            if out["kind"] == "cards":
                show_cards(out["data"], out["gid"])
            elif out["kind"] == "quiz":
                show_quiz(out["data"], out["gid"])
            elif out["kind"] == "mindmap":
                show_mermaid(out["data"])
            else:
                st.markdown(out["text"])

with audio_tab:
    avail = {k: v for k, v in st.session_state.outputs.items() if v["kind"] in ("text", "mindmap") and v["kind"] == "text"}
    if not avail:
        st.info("Generate a text output in Studio first (e.g. Document summary or Podcast discussion script), then turn it into audio here.")
    else:
        pick = st.selectbox("Choose content to hear", list(avail))
        st.caption("Podcast scripts use two voices (Alex and Sam). Audio is generated with Google Text-to-Speech and needs internet.")
        if st.button("🎧 Generate audio"):
            try:
                with st.spinner("Creating audio…"):
                    st.session_state["audio"] = (pick, speak(avail[pick]["text"], pick == "Podcast discussion script"))
            except Exception as e:
                st.error(f"Audio generation failed: {e}")
        if st.session_state.get("audio"):
            st.audio(st.session_state["audio"][1], format="audio/mp3")
            st.download_button("⬇ Download MP3", st.session_state["audio"][1], "sourcemind_audio.mp3", "audio/mpeg")

with export_tab:
    items = {k: v["text"] for k, v in st.session_state.outputs.items()}
    if st.session_state.messages:
        items["Chat transcript"] = "\n\n".join(f"**{m['role'].title()}:** {m['content']}" for m in st.session_state.messages)
    if not items:
        st.info("Nothing to export yet. Chat or generate Studio content first.")
    else:
        sel = st.selectbox("Export item", list(items))
        title = re.sub(r"\W+", "_", sel)
        st.text_area("Preview", items[sel], height=250)
        downloads(title, items[sel], "x" + title)
        st.caption("PDF export supports Latin characters; use Markdown for other scripts.")
