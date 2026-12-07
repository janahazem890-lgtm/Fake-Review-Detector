const API_BASE = "https://machine-learning-project-production-01953412.up.railway.app";
const CONTEXT_MENU_ID = "frd-check-selection";

async function predictReview(text) {
  const isArabic = /[\u0600-\u06FF]/.test(text);
  const resp = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      language: isArabic ? "arabic" : "english",
      review: text
    })
  });
  if (!resp.ok) {
    throw new Error(`Server returned HTTP ${resp.status}`);
  }
  return await resp.json();
}

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: CONTEXT_MENU_ID,
      title: "Check fake review estimate",
      contexts: ["selection"]
    });
  });
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type === "PREDICT_REVIEW") {
    predictReview(message.text)
      .then((data) => sendResponse({ ok: true, data }))
      .catch((err) => sendResponse({ ok: false, error: err.message }));
    return true;
  }
  return false;
});

function showFloatingResultInPage(result, errorMsg) {
  document.getElementById("frd-floating-toast")?.remove();

  const toast = document.createElement("div");
  toast.id = "frd-floating-toast";
  toast.style.cssText = [
    "position:fixed",
    "bottom:20px",
    "right:20px",
    "z-index:2147483647",
    "max-width:340px",
    "background:#111827",
    "color:#f9fafb",
    "border:1px solid #374151",
    "border-radius:10px",
    "padding:12px 14px",
    "font-family:system-ui,-apple-system,sans-serif",
    "font-size:13px",
    "line-height:1.45",
    "box-shadow:0 10px 25px rgba(0,0,0,0.35)"
  ].join(";");

  const closeBtn = document.createElement("button");
  closeBtn.textContent = "×";
  closeBtn.style.cssText =
    "float:right;background:transparent;border:none;color:#9ca3af;font-size:16px;cursor:pointer;margin-left:8px;";
  closeBtn.onclick = () => toast.remove();
  toast.appendChild(closeBtn);

  const title = document.createElement("div");
  title.style.fontWeight = "700";

  if (errorMsg) {
    title.textContent = "Fake Review Detector";
    const errEl = document.createElement("div");
    errEl.style.color = "#fca5a5";
    errEl.textContent = `Could not reach local server: ${errorMsg}`;
    toast.append(title, errEl);
  } else {
    const prob = Number(result.fake_probability ?? (result.prediction === 1 ? 0.8 : 0.2));
    const pct = Math.round(prob * 100);
    const level = pct >= 70 ? "High" : pct >= 40 ? "Medium" : "Low";
    const color = pct >= 70 ? "#f87171" : pct >= 40 ? "#fbbf24" : "#34d399";
    title.style.color = color;
    title.textContent = `Fake-review estimate: ${pct}% (${level} — ${result.label || ""})`;

    const wordsEl = document.createElement("div");
    wordsEl.style.cssText = "font-size:12px;color:#d1d5db;margin-top:4px;";
    const words =
      Array.isArray(result.top_words) && result.top_words.length > 0
        ? result.top_words.slice(0, 5).join(", ")
        : "none";
    wordsEl.textContent = `Top signals (${result.language}): ${words}`;

    const noteEl = document.createElement("div");
    noteEl.style.cssText = "font-size:11px;color:#fcd34d;margin-top:6px;";
    noteEl.textContent = result.disclaimer || "Estimate only — not a final verdict.";

    toast.append(title, wordsEl, noteEl);
  }

  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 12000);
}

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== CONTEXT_MENU_ID || !info.selectionText || !tab?.id) {
    return;
  }
  const text = info.selectionText.trim();
  if (!text) {
    return;
  }

  try {
    const data = await predictReview(text);
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: showFloatingResultInPage,
      args: [data, null]
    });
  } catch (err) {
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: showFloatingResultInPage,
      args: [null, err.message]
    });
  }
});
