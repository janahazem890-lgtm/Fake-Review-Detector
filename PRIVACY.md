# Privacy Policy — Fake Review Detector (Estimate)

**Fake Review Detector (Estimate)** does not collect, store, sell, or track personal user data, browsing history, or user accounts.

- **Data processed:** Only the review text you scan on supported shopping/service pages (or manually submit via the right-click menu or popup) is sent to the prediction API (`https://machine-learning-project-production-01953412.up.railway.app/predict`) strictly to return a real-time probabilistic fake-review estimate.
- **No persistence:** Review text is processed in memory and not stored in any database.
- **Permissions:**
  - `activeTab` & `scripting`: reads selected text or visible review blocks only when triggered.
  - `contextMenus`: adds the right-click *"Check fake review estimate"* action.
