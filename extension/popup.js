const API_BASE = "https://machine-learning-project-production-01953412.up.railway.app";

async function checkServerHealth() {
  const statusEl = document.getElementById("server-status");
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    statusEl.textContent = `Cloud server connected (${data.algorithm || "SVM"})`;
    statusEl.style.background = "#def7ec";
    statusEl.style.color = "#03543f";
  } catch (_err) {
    statusEl.textContent = "Railway server unreachable. Check internet connection.";
    statusEl.style.background = "#fde8e8";
    statusEl.style.color = "#9b1c1c";
  }
}

function renderResult(data) {
  const resultBox = document.getElementById("result-box");
  resultBox.style.display = "block";
  const prob = Number(data.fake_probability ?? (data.prediction === 1 ? 0.8 : 0.2));
  const pct = Math.round(prob * 100);
  const words =
    Array.isArray(data.top_words) && data.top_words.length > 0
      ? data.top_words.join(", ")
      : "none";

  resultBox.replaceChildren();
  const line1 = document.createElement("div");
  line1.innerHTML = `<strong>Estimated fake probability: ${pct}%</strong> (${data.label}, ${data.language})`;
  const line2 = document.createElement("div");
  line2.textContent = `Top signals: ${words}`;
  const line3 = document.createElement("div");
  line3.style.color = "#92400e";
  line3.style.marginTop = "4px";
  line3.textContent = data.disclaimer || "Estimate only — not a final verdict.";
  resultBox.append(line1, line2, line3);
}

async function scoreText(input) {
  const resultBox = document.getElementById("result-box");
  if (!input) {
    resultBox.style.display = "block";
    resultBox.textContent = "Please highlight text on a page or enter a review first.";
    return;
  }

  resultBox.style.display = "block";
  resultBox.textContent = "Scoring...";

  try {
    const isArabic = /[\u0600-\u06FF]/.test(input);
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        language: isArabic ? "arabic" : "english",
        review: input
      })
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    renderResult(data);
  } catch (err) {
    resultBox.textContent = `Failed to reach local server: ${err.message}`;
  }
}

async function autoFillFromSelection() {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) return;
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => (window.getSelection ? window.getSelection().toString().trim() : "")
    });
    const selected = results?.[0]?.result || "";
    if (selected) {
      document.getElementById("review-input").value = selected;
      await scoreText(selected);
    }
  } catch (_err) {
    // Restricted browser pages cannot be scripted.
  }
}

async function scanActivePage() {
  const resultBox = document.getElementById("result-box");
  resultBox.style.display = "block";
  resultBox.textContent = "Scanning reviews on page...";
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) {
      resultBox.textContent = "No active tab found.";
      return;
    }
    chrome.tabs.sendMessage(tab.id, { type: "SCAN_PAGE_REVIEWS" }, async (resp) => {
      if (chrome.runtime.lastError || !resp) {
        try {
          await chrome.scripting.executeScript({
            target: { tabId: tab.id },
            files: ["content.js"]
          });
          chrome.tabs.sendMessage(tab.id, { type: "SCAN_PAGE_REVIEWS" }, (resp2) => {
            if (chrome.runtime.lastError || !resp2) {
              resultBox.textContent =
                "No review blocks detected automatically. Highlight any review and right-click -> Check fake review estimate.";
              return;
            }
            resultBox.textContent =
              resp2.scored > 0
                ? `Scored ${resp2.scored} review(s) inline on the page.`
                : "No new review blocks found. Highlight any review and right-click -> Check fake review estimate.";
          });
        } catch (_injectErr) {
          resultBox.textContent =
            "Cannot scan this page automatically. Highlight any review and right-click -> Check fake review estimate.";
        }
        return;
      }
      resultBox.textContent =
        resp.scored > 0
          ? `Scored ${resp.scored} review(s) inline on the page.`
          : "No new review blocks found on this page. Highlight any review and right-click -> Check fake review estimate.";
    });
  } catch (err) {
    resultBox.textContent = `Scan failed: ${err.message}`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  checkServerHealth();
  autoFillFromSelection();
  document.getElementById("check-btn").addEventListener("click", () => {
    const input = document.getElementById("review-input").value.trim();
    scoreText(input);
  });
  document.getElementById("scan-page-btn").addEventListener("click", scanActivePage);
});
