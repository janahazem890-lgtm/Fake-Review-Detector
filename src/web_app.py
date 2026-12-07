"""Public web UI + extension download wrapper around the untouched src.app FastAPI backend."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
import joblib

from src import app as base_app
from src.app import (
    BatchPredictRequest,
    PredictRequest,
    predict,
    predict_batch,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
EXT_ZIP = ROOT_DIR / "dist" / "fake-review-detector-extension.zip"
ARABIC_V2_PATH = ROOT_DIR / "models" / "arabic_svm_v2.joblib"


@asynccontextmanager
async def web_lifespan(_app: FastAPI):
    base_app.load_models()
    if ARABIC_V2_PATH.exists():
        base_app.models["arabic"] = joblib.load(ARABIC_V2_PATH)
    yield


web_app = FastAPI(
    title="Fake Review Detector",
    description="Public Web App + Chrome Extension API (English & Arabic SVM).",
    version="2.2.0",
    lifespan=web_lifespan,
)

web_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Fake Review Detector — English &amp; Arabic</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
      background: radial-gradient(circle at top, #1e293b 0%, var(--bg) 65%);
      color: var(--text);
      display: flex;
      justify-content: center;
      padding: 28px 16px;
    }
    .container {
      width: 100%;
      max-width: 760px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
      margin-bottom: 18px;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
    }
    h1 { margin: 0 0 6px; font-size: 24px; }
    .subtitle { color: var(--muted); font-size: 14px; margin: 0 0 14px; }
    .notice {
      background: rgba(245, 158, 11, 0.14);
      border: 1px solid rgba(245, 158, 11, 0.5);
      color: #fde68a;
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 13px;
      margin-bottom: 16px;
    }
    textarea {
      width: 100%;
      min-height: 120px;
      padding: 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #0f172a;
      color: var(--text);
      font-size: 15px;
      font-family: inherit;
      resize: vertical;
    }
    .controls {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 12px;
      align-items: center;
    }
    select, button, a.btn {
      padding: 10px 16px;
      border-radius: 8px;
      font-size: 14px;
      font-weight: 600;
      border: 1px solid var(--border);
      cursor: pointer;
      text-decoration: none;
    }
    select {
      background: #0f172a;
      color: var(--text);
    }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: white;
      flex: 1;
      min-width: 180px;
    }
    button.primary:hover { background: var(--accent-hover); }
    a.btn {
      background: #10b981;
      border-color: #10b981;
      color: #052e16;
      display: inline-block;
    }
    .result {
      margin-top: 16px;
      padding: 14px;
      border-radius: 10px;
      display: none;
      border: 1px solid var(--border);
    }
    .badge-high { background: rgba(239, 68, 68, 0.15); border-color: #ef4444; color: #fecaca; }
    .badge-med { background: rgba(245, 158, 11, 0.15); border-color: #f59e0b; color: #fde68a; }
    .badge-low { background: rgba(16, 185, 129, 0.15); border-color: #10b981; color: #a7f3d0; }
    .chips { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
    .chip {
      background: rgba(148, 163, 184, 0.16);
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 12px;
    }
    ol { padding-left: 20px; color: var(--muted); font-size: 14px; line-height: 1.65; margin: 8px 0 0; }
    .examples { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
    .ex-btn {
      background: #0f172a;
      color: var(--muted);
      font-size: 12px;
      padding: 6px 10px;
      font-weight: 500;
    }
    .ex-btn:hover { color: var(--text); border-color: var(--accent); }
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <h1>Fake Review Detector (English &amp; Arabic)</h1>
      <p class="subtitle">SVM text classifier &bull; Works directly online with no setup required.</p>
      <div class="notice">
        <strong>Estimate only:</strong> Scores are probabilistic estimates from an ML model, not a final verdict.
      </div>

      <textarea id="reviewInput" dir="auto" placeholder="Paste or type any English or Arabic review here... / اكتب أو الصق أي تقييم بالعربي أو الإنجليزي هنا..."></textarea>

      <div class="examples">
        <button class="ex-btn" type="button" onclick="setExample('Great quality, arrived on time and works exactly as described.')">EN Genuine Example</button>
        <button class="ex-btn" type="button" onclick="setExample('Perfect product! Love it, love it, everyone should buy this amazing item!')">EN Promo Example</button>
        <button class="ex-btn" type="button" onclick="setExample('وصل المنتج مكسور وخامته رديئة جدا ولا أنصح بشرائه')">AR Negative Example</button>
        <button class="ex-btn" type="button" onclick="setExample('المنتج ممتاز ورائع جدا وانصح الجميع بشرائه فورا')">AR Promo Example</button>
      </div>

      <div class="controls">
        <select id="langSelect" aria-label="Language">
          <option value="auto">Auto-detect language</option>
          <option value="english">English</option>
          <option value="arabic">Arabic (العربية)</option>
        </select>
        <button id="checkBtn" class="primary" type="button">Estimate Fake Probability</button>
      </div>

      <div id="resultBox" class="result"></div>
    </div>

    <div class="card">
      <h2 style="margin: 0 0 6px; font-size: 18px;">Use as a Chrome Extension (Amazon, Noon, Jumia, Vezeeta Egypt)</h2>
      <p class="subtitle" style="margin-bottom: 12px;">
        The Chrome extension connects to this live cloud server automatically — no Python or model files needed on your device.
      </p>
      <a class="btn" href="/extension.zip">Download Chrome Extension (.zip)</a>
      <ol>
        <li>Unzip the downloaded file.</li>
        <li>Open <code>chrome://extensions</code> in Chrome and enable <strong>Developer mode</strong>.</li>
        <li>Click <strong>Load unpacked</strong> and select the unzipped folder.</li>
        <li>Browse Amazon, Noon, Jumia, or Vezeeta Egypt — or highlight any review on any website and right-click &rarr; <strong>Check fake review estimate</strong>.</li>
      </ol>
    </div>
  </div>

  <script>
    function setExample(text) {
      document.getElementById("reviewInput").value = text;
    }

    async function checkReview() {
      const text = document.getElementById("reviewInput").value.trim();
      const lang = document.getElementById("langSelect").value;
      const box = document.getElementById("resultBox");
      if (!text) {
        box.style.display = "block";
        box.className = "result badge-med";
        box.textContent = "Please enter a review first.";
        return;
      }
      box.style.display = "block";
      box.className = "result";
      box.textContent = "Analyzing review...";

      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ review: text, language: lang })
        });
        if (!res.ok) throw new Error("HTTP " + res.status);
        const data = await res.json();
        const pct = Math.round(Number(data.fake_probability) * 100);
        let cls = "badge-low", level = "Low";
        if (pct >= 70) { cls = "badge-high"; level = "High"; }
        else if (pct >= 40) { cls = "badge-med"; level = "Medium"; }

        box.className = "result " + cls;
        box.innerHTML = "";

        const header = document.createElement("div");
        header.style.fontSize = "16px";
        header.innerHTML = `<strong>Fake-review estimate: ${pct}% (${level} &mdash; ${data.label})</strong> <span style="opacity:.85;font-size:13px;">[${data.language}]</span>`;
        box.appendChild(header);

        if (Array.isArray(data.top_words) && data.top_words.length > 0) {
          const chips = document.createElement("div");
          chips.className = "chips";
          const lbl = document.createElement("span");
          lbl.style.fontSize = "12px";
          lbl.textContent = "Top signals:";
          chips.appendChild(lbl);
          for (const w of data.top_words) {
            const c = document.createElement("span");
            c.className = "chip";
            c.textContent = w;
            chips.appendChild(c);
          }
          box.appendChild(chips);
        }

        const note = document.createElement("div");
        note.style.cssText = "font-size:12px;margin-top:8px;opacity:0.9;";
        note.textContent = data.disclaimer || "Estimate only — not a final verdict.";
        box.appendChild(note);
      } catch (err) {
        box.className = "result badge-high";
        box.textContent = "Request failed: " + err.message;
      }
    }

    document.getElementById("checkBtn").addEventListener("click", checkReview);
  </script>
</body>
</html>
"""


@web_app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=HTML_PAGE)


@web_app.get("/extension.zip")
def download_extension_zip():
    if EXT_ZIP.exists():
        return FileResponse(
            path=EXT_ZIP,
            media_type="application/zip",
            filename="fake-review-detector-extension.zip",
        )
    return {"error": "Extension package not found"}


@web_app.get("/health")
def web_health() -> dict:
    base_app.load_models()
    if ARABIC_V2_PATH.exists() and "arabic" in base_app.models:
        base_app.models["arabic"] = base_app.models.get("arabic")
    return {
        "status": "ok",
        "algorithm": "SVM (TF-IDF word + char)",
        "arabic_model": "arabic_svm_v2" if ARABIC_V2_PATH.exists() else "arabic_svm",
        "languages": sorted(base_app.models.keys()),
    }


web_app.add_api_route("/predict", predict, methods=["POST"])
web_app.add_api_route("/predict_batch", predict_batch, methods=["POST"])

app = web_app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.web_app:app", host="127.0.0.1", port=5000, reload=False)
