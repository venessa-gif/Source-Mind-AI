# 🧠 SourceMind AI

A NotebookLM-inspired study workspace. Upload sources, chat with them, and generate study material, all grounded in your documents.

**Stack:** Python · Streamlit · Gemini (`google-genai`) · SQLite · scikit-learn (TF-IDF retrieval) · PyPDF · python-docx · ReportLab · gTTS · Mermaid.

## Features
- **Sources:** PDF, DOCX, TXT, MD, CSV, website URLs, YouTube transcripts (timestamps kept) with a manual-paste fallback. Page numbers / timestamps / row ranges are kept as citations.
- **Chat** with citations and an expandable "Sources used" panel.
- **Studio:** summary, study guide, Q&A, flashcards (flip viewer), interactive MCQ quiz (scored), Mermaid mind map, podcast script, presentation outline, research report, multi-document comparison.
- **Audio learning:** MP3 from any text output; podcast scripts use two voices.
- **Export:** Markdown, TXT, PDF. **Library backup:** export/import JSON to commit to GitHub.
- Sources are stored in SQLite (`sourcemind.db`).

> YouTube support reads **captions/transcripts only**. It does not analyze the video footage. If YouTube blocks the request (common on cloud IPs like Colab), paste the transcript manually.

## Model choice
Default: `gemini-2.5-flash`, a stable Flash model with a free tier, fast and cheap, with a large context window suited to long documents. You can change the model name in the sidebar if Google releases or retires models (see ai.google.dev/gemini-api/docs/models).

## Get an API key
Create a free key at https://aistudio.google.com/apikey and paste it in the sidebar (or set `GEMINI_API_KEY`).

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run in Google Colab with Cloudflare Tunnel
```python
# Cell 1 - get code (replace with your repo)
!git clone https://github.com/YOUR_USER/sourcemind-ai.git
%cd sourcemind-ai
!pip install -q -r requirements.txt

# Cell 2 - install cloudflared
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
!chmod +x cloudflared

# Cell 3 - start app + tunnel
import subprocess, time, re, os
os.environ["GEMINI_API_KEY"] = "YOUR_KEY"   # optional
subprocess.Popen(["streamlit", "run", "app.py", "--server.port", "8501", "--server.headless", "true"])
time.sleep(6)
tunnel = subprocess.Popen(["./cloudflared", "tunnel", "--url", "http://localhost:8501"], stderr=subprocess.PIPE, text=True)
for line in tunnel.stderr:
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
    if m:
        print("Open:", m.group(0)); break
```
The URL is temporary and changes every run. Colab storage is wiped when the runtime resets: to keep the library, set `SOURCEMIND_DB=/content/drive/MyDrive/sourcemind.db` after mounting Drive, or use **Library backup** and commit the JSON to GitHub.

## GitHub
```bash
git init && git add app.py requirements.txt README.md
git commit -m "SourceMind AI" && git branch -M main
git remote add origin https://github.com/YOUR_USER/sourcemind-ai.git && git push -u origin main
```
Never commit your API key.

## Limitations
Scanned PDFs have no extractable text (no OCR). PDF export handles Latin characters only. Studio tools read up to ~60,000 characters spread across sources.
