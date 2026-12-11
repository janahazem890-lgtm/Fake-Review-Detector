(() => {
  if (window.__frdContentLoaded) return;
  window.__frdContentLoaded = true;

  const MAX_REVIEWS_PER_SCAN = 50;

  const AMAZON_REVIEW_SELECTOR = [
    '[data-hook="review"]',
    '[id^="customer_review-"]',
    '[data-cel-widget^="customer_review"]'
  ].join(",");

  const AMAZON_BODY_SELECTOR = [
    '[data-hook="review-body"]',
    '[data-hook="review-collapsed"]',
    ".review-text-content",
    ".review-text"
  ].join(",");

  const REVIEW_CARD_SELECTOR = [
    '[data-qa*="review-item" i]',
    '[data-qa*="review_item" i]',
    '[data-qa*="reviewCard" i]',
    '[data-qa*="review-card" i]',
    '[data-testid*="review-card" i]',
    '[data-testid*="review-item" i]',
    '[class*="ReviewCard" i]',
    '[class*="reviewCard" i]',
    '[class*="reviewItem" i]',
    '[class*="review-item" i]',
    '[class*="review_item" i]',
    'article[class*="review" i]'
  ].join(",");

  const NOISE_TEXT_RE =
    /^(helpful|report|verified purchase|verified buyer|yes|no|see more|read more|show more|all reviews|customer reviews|product reviews|ratings?\s*&?\s*reviews?|write a review|sort by|filter|most helpful|most recent|\d+(\.\d+)?\s*(out of|\/)\s*5|\d+\s*stars?|مفيد|إبلاغ|شراء مؤكد|تقييمات المنتج|آراء العملاء|مراجعات)$/i;

  function getBadgeStyle(prob) {
    if (prob >= 0.7) {
      return { bg: "#fde8e8", border: "#e02424", text: "#9b1c1c", level: "High" };
    }
    if (prob >= 0.4) {
      return { bg: "#fef3c7", border: "#d97706", text: "#92400e", level: "Medium" };
    }
    return { bg: "#def7ec", border: "#059669", text: "#03543f", level: "Low" };
  }

  function renderBadge(anchor, result, place = "prepend") {
    const host = place === "before" ? anchor.parentElement : anchor;
    if (!host || host.querySelector(":scope > .frd-estimate-badge")) return;
    if (anchor.previousElementSibling?.classList?.contains("frd-estimate-badge")) return;

    const prob = Number(
      result.fake_probability ?? (result.prediction === 1 ? 0.8 : 0.2)
    );
    const pct = Math.round(prob * 100);
    const style = getBadgeStyle(prob);
    const words =
      Array.isArray(result.top_words) && result.top_words.length > 0
        ? `Top signals: ${result.top_words.slice(0, 4).join(", ")}`
        : "No strong keyword signals";

    const badge = document.createElement("div");
    badge.className = "frd-estimate-badge";
    badge.style.cssText = [
      `background:${style.bg}`,
      `border:1px solid ${style.border}`,
      `color:${style.text}`,
      "border-radius:6px",
      "padding:6px 10px",
      "margin:8px 0",
      "font-size:12px",
      "line-height:1.4",
      "font-family:system-ui,-apple-system,sans-serif",
      "display:block",
      "width:100%",
      "max-width:100%",
      "box-sizing:border-box",
      "position:relative",
      "clear:both",
      "z-index:2",
      "white-space:normal",
      "overflow:visible"
    ].join(";");

    const title = document.createElement("strong");
    title.textContent = `Fake-review estimate: ${pct}% (${style.level}) `;

    const note = document.createElement("span");
    note.textContent = "— Estimate only, not a final verdict.";

    const details = document.createElement("div");
    details.style.cssText = "font-size:11px;opacity:0.9;margin-top:2px;";
    details.textContent = words;

    badge.append(title, note, details);
    if (place === "before") host.insertBefore(badge, anchor);
    else host.prepend(badge);
  }

  function isVezeeta() {
    return (
      location.hostname === "vezeeta.com" ||
      location.hostname.endsWith(".vezeeta.com")
    );
  }

  function findVezeetaTargets() {
    const targets = [];
    const seen = new Set();

    function add(container, body) {
      if (!container || !body || seen.has(container)) return;
      if (container.closest("nav, header, footer")) return;
      seen.add(container);
      targets.push({ container, body, place: "before" });
    }

    document.querySelectorAll('[itemprop="review"]').forEach((card) => {
      add(card, card.querySelector('[itemprop="reviewBody"]'));
    });

    document.querySelectorAll('[class*="ReviewCard"]').forEach((card) => {
      if (card.closest('[itemprop="review"]')) return;
      add(card, card.querySelector('[class*="ReviewDescription"]'));
    });

    return targets;
  }

  function requestPrediction(text) {
    return new Promise((resolve) => {
      chrome.runtime.sendMessage({ type: "PREDICT_REVIEW", text }, (response) => {
        if (chrome.runtime.lastError || !response || !response.ok) {
          resolve(null);
          return;
        }
        resolve(response.data);
      });
    });
  }

  function isReasonableReviewText(text, minChars = 8, minWords = 2) {
    if (!text) return false;
    const cleaned = text.replace(/\s+/g, " ").trim();
    if (cleaned.length < minChars || cleaned.length > 3500) return false;
    if (NOISE_TEXT_RE.test(cleaned)) return false;
    if (/^[\d\s.,/%★☆-]+$/.test(cleaned)) return false;
    return cleaned.split(/\s+/).length >= minWords;
  }

  function findSectionRootsByHeading() {
    const roots = [];
    const headings = document.querySelectorAll("h1, h2, h3, h4, [role='heading'], div, span");
    for (const el of headings) {
      if (el.children.length > 2) continue;
      const txt = (el.textContent || "").replace(/\s+/g, " ").trim();
      if (!txt || txt.length > 60) continue;
      if (/write a review|see all|view all|helpful|أضف تقييم|عرض الكل/i.test(txt)) continue;
      if (/(product\s+reviews?|customer\s+reviews?|ratings?\s*&\s*reviews?|reviews?\s*(\(\d+\))?|تقييمات|مراجعات|آراء\s*العملاء)/i.test(txt)) {
        let parent = el.parentElement;
        for (let depth = 0; depth < 6 && parent; depth++) {
          if (parent.tagName === "BODY" || parent.tagName === "MAIN") break;
          if ((parent.textContent || "").length > 250 && parent.children.length >= 2) {
            roots.push(parent);
          }
          parent = parent.parentElement;
        }
      }
    }
    return roots;
  }

  function extractLeafProseFromRoots(roots) {
    const candidates = [];
    const seen = new Set();

    for (const section of roots) {
      if (!section || section.closest("nav, header, footer")) continue;
      const blocks = section.querySelectorAll("p, div, span, li");
      for (const el of blocks) {
        if (seen.has(el)) continue;
        if (el.closest("button, a, nav, header, footer, script, style, svg")) continue;
        if (el.classList.contains("frd-estimate-badge") || el.closest(".frd-estimate-badge")) continue;

        const attrStr = `${el.className || ""} ${el.getAttribute("data-qa") || ""} ${el.id || ""}`;
        if (/rating|star|helpful|date|time|author|user|verified|badge|count|summary|histogram|progress|bar|button/i.test(attrStr)) {
          continue;
        }

        const hasBlockChildren = Array.from(el.children).some((child) =>
          ["DIV", "P", "UL", "LI", "SECTION", "ARTICLE", "BUTTON", "TABLE"].includes(child.tagName)
        );
        if (hasBlockChildren) continue;

        const text = (el.innerText || el.textContent || "").trim();
        if (!isReasonableReviewText(text, 10, 2)) continue;

        seen.add(el);
        candidates.push({ container: el, body: el });
      }
    }
    return candidates;
  }

  function findReviewTargets() {
    if (isVezeeta()) return findVezeetaTargets();

    // 2. Amazon exact markup
    const amazonNodes = Array.from(document.querySelectorAll(AMAZON_REVIEW_SELECTOR));
    if (amazonNodes.length) {
      return amazonNodes.map((node) => ({
        container: node,
        body: node.querySelector(AMAZON_BODY_SELECTOR) || node
      }));
    }

    // 3. Explicit review cards (Noon / Jumia / SPAs)
    const cards = Array.from(document.querySelectorAll(REVIEW_CARD_SELECTOR));
    if (cards.length) {
      return cards.map((card) => {
        const body =
          card.querySelector(
            '[data-qa*="review-desc" i], [data-qa*="comment" i], [class*="desc" i], [class*="comment" i], [class*="body" i], [class*="text" i], p'
          ) || card;
        return { container: card, body };
      });
    }

    // 4. Attribute + heading-based fallback (handles hashed Next.js/Noon classes)
    const attrRoots = Array.from(
      document.querySelectorAll('[data-qa*="review" i], [id*="review" i], [class*="review" i]')
    );
    const headingRoots = findSectionRootsByHeading();
    const allRoots = Array.from(new Set([...attrRoots, ...headingRoots]));

    return extractLeafProseFromRoots(allRoots);
  }

  async function scoreTarget(target) {
    const { container, body } = target;
    if (container.dataset.frdProcessed === "1") return 0;

    const text = (body.innerText || body.textContent || "").trim();
    if (!isReasonableReviewText(text, 8, 1)) return 0;

    container.dataset.frdProcessed = "1";
    const data = await requestPrediction(text);
    if (!data) {
      delete container.dataset.frdProcessed;
      return 0;
    }
    renderBadge(body, data, target.place || "prepend");
    return 1;
  }

  async function scanPageReviews() {
    const targets = findReviewTargets()
      .filter((t) => t.container.dataset.frdProcessed !== "1")
      .slice(0, MAX_REVIEWS_PER_SCAN);

    let scored = 0;
    for (const target of targets) {
      scored += await scoreTarget(target);
    }
    return scored;
  }

  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    if (message?.type === "SCAN_PAGE_REVIEWS") {
      scanPageReviews().then((scored) => sendResponse({ scored }));
      return true;
    }
    return false;
  });

  let debounceTimer;
  function scheduleScan() {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(scanPageReviews, 700);
  }

  const observer = new MutationObserver(scheduleScan);
  window.addEventListener("scroll", scheduleScan, { passive: true });

  scanPageReviews();
  if (document.body) {
    observer.observe(document.body, { childList: true, subtree: true });
  }
})();
