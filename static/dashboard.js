(function () {
  const LS_KEY = "apiKeyCheckerHistory_v1";
  const MAX_ITEMS = 200;

  const $ = (id) => document.getElementById(id);
  const keysInput = $("keys-input");
  const btnCheck = $("btn-check");
  const statusEl = $("status");
  const outputEl = $("output");
  const historyList = $("history-list");
  const btnClear = $("btn-clear-history");

  function loadHistory() {
    try {
      const raw = localStorage.getItem(LS_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveHistory(items) {
    localStorage.setItem(LS_KEY, JSON.stringify(items.slice(0, MAX_ITEMS)));
  }

  function uid() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 9);
  }

  function formatRunText(results) {
    const lines = [];
    for (const r of results) {
      lines.push("=".repeat(56));
      lines.push(`Key: ${r.key}`);
      lines.push(`Valid: ${r.valid ? "yes" : "no"}`);
      if (r.valid) {
        lines.push(`Vendor: ${r.company} (${r.provider_id})`);
        lines.push(`Model (request): ${r.model_requested}`);
        lines.push(`Model (response): ${r.model_reported || "(n/a)"}`);
        lines.push(`Reply: ${r.assistant_reply}`);
      } else if (r.error) {
        lines.push(`Error: ${r.error}`);
      }
      lines.push("");
      lines.push("--- Request (redacted headers) ---");
      lines.push(JSON.stringify(r.request, null, 2));
      lines.push("");
      lines.push("--- Response ---");
      lines.push(JSON.stringify(r.response, null, 2));
      lines.push("");
    }
    return lines.join("\n");
  }

  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text);
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
    return Promise.resolve();
  }

  function renderHistory() {
    const items = loadHistory();
    historyList.innerHTML = "";
    if (!items.length) {
      historyList.innerHTML =
        '<p class="status" style="margin:0">No checks yet.</p>';
      return;
    }
    for (const item of items) {
      const card = document.createElement("div");
      card.className = "history-card";
      card.dataset.id = item.id;

      const time = document.createElement("time");
      time.dateTime = item.at;
      time.textContent = new Date(item.at).toLocaleString();

      const keyRow = document.createElement("div");
      keyRow.className = "key-row";
      const keySpan = document.createElement("span");
      keySpan.className = "key-full";
      keySpan.textContent = item.summaryKey || item.key || "(empty)";
      keyRow.appendChild(keySpan);

      const meta = document.createElement("div");
      meta.className = "meta";
      const badge = document.createElement("span");
      badge.className = "badge " + (item.valid ? "ok" : "bad");
      badge.textContent = item.valid ? "Valid" : "Invalid";
      meta.appendChild(badge);
      if (item.company) {
        const v = document.createElement("span");
        v.className = "vendor";
        v.textContent = [item.company, item.model_reported || item.model_requested]
          .filter(Boolean)
          .join(" · ");
        meta.appendChild(v);
      }

      const actions = document.createElement("div");
      actions.className = "card-actions";
      const bKey = document.createElement("button");
      bKey.type = "button";
      bKey.className = "btn ghost small";
      bKey.textContent = "Copy key";
      bKey.addEventListener("click", () => copyText(item.key || "").then(() => flash(bKey)));

      const bView = document.createElement("button");
      bView.type = "button";
      bView.className = "btn ghost small";
      bView.textContent = "View";
      bView.addEventListener("click", () => {
        outputEl.textContent = item.outputText || "";
        outputEl.classList.remove("empty");
        statusEl.textContent = "Loaded from history";
        window.scrollTo({ top: 0, behavior: "smooth" });
      });

      const bOut = document.createElement("button");
      bOut.type = "button";
      bOut.className = "btn ghost small";
      bOut.textContent = "Copy output";
      bOut.addEventListener("click", () =>
        copyText(item.outputText || "").then(() => flash(bOut))
      );

      const bDel = document.createElement("button");
      bDel.type = "button";
      bDel.className = "btn ghost small";
      bDel.textContent = "Remove";
      bDel.addEventListener("click", () => {
        const next = loadHistory().filter((x) => x.id !== item.id);
        saveHistory(next);
        renderHistory();
      });

      actions.appendChild(bKey);
      actions.appendChild(bView);
      actions.appendChild(bOut);
      actions.appendChild(bDel);

      card.appendChild(time);
      card.appendChild(keyRow);
      card.appendChild(meta);
      card.appendChild(actions);
      historyList.appendChild(card);
    }
  }

  function flash(btn) {
    const t = btn.textContent;
    btn.textContent = "Copied";
    setTimeout(() => {
      btn.textContent = t;
    }, 1200);
  }

  async function runCheck() {
    const blob = keysInput.value;
    statusEl.textContent = "";
    outputEl.classList.add("empty");
    outputEl.textContent = "Checking…";

    btnCheck.disabled = true;
    try {
      const res = await fetch("/api/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ keys: blob, jobs: 4 }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        outputEl.textContent = data.error || res.statusText || "Request failed";
        outputEl.classList.remove("empty");
        statusEl.textContent = "Error";
        return;
      }
      const results = data.results || [];
      const text = formatRunText(results);
      outputEl.textContent = text;
      outputEl.classList.remove("empty");
      statusEl.textContent = `Done · ${results.length} key(s)`;

      const at = new Date().toISOString();
      let hist = loadHistory();
      for (const r of results) {
        hist.unshift({
          id: uid(),
          at,
          key: r.key,
          summaryKey: r.key,
          valid: !!r.valid,
          company: r.company || "",
          provider_id: r.provider_id || "",
          model_requested: r.model_requested || "",
          model_reported: r.model_reported || "",
          outputText: formatRunText([r]),
        });
      }
      saveHistory(hist);
      renderHistory();
    } catch (e) {
      outputEl.textContent = String(e.message || e);
      outputEl.classList.remove("empty");
      statusEl.textContent = "Network error";
    } finally {
      btnCheck.disabled = false;
    }
  }

  btnCheck.addEventListener("click", runCheck);
  btnClear.addEventListener("click", () => {
    if (confirm("Clear all history in this browser?")) {
      localStorage.removeItem(LS_KEY);
      renderHistory();
    }
  });

  renderHistory();
})();
