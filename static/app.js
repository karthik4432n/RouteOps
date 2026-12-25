const tabButtons = document.querySelectorAll(".tab-btn");
const tabPanels = document.querySelectorAll(".tab-panel");
const tabIndicator = document.getElementById("tab-indicator");
const modeBadge = document.getElementById("mode-badge");
const authBadge = document.getElementById("auth-badge");
const cacheModeBadge = document.getElementById("cache-mode-badge");

const heroSaved = document.getElementById("hero-saved");
const heroHitRate = document.getElementById("hero-hit-rate");
const heroLatency = document.getElementById("hero-latency");

const flowNodes = document.querySelectorAll(".flow-node");
const flowPulseDot = document.getElementById("flow-pulse-dot");
const flowCaption = document.getElementById("flow-caption");
const promptInput = document.getElementById("prompt-input");
const charCount = document.getElementById("char-count");
const routeForm = document.getElementById("route-form");
const sendBtn = document.getElementById("send-btn");
const routeError = document.getElementById("route-error");
const routeSkeleton = document.getElementById("route-skeleton");
const resultCard = document.getElementById("result-card");

const resCacheBadge = document.getElementById("res-cache-badge");
const resTierBadge = document.getElementById("res-tier-badge");
const resEscalatedBadge = document.getElementById("res-escalated-badge");
const resModel = document.getElementById("res-model");
const resLatency = document.getElementById("res-latency");
const resCost = document.getElementById("res-cost");
const resSaved = document.getElementById("res-saved");
const resAnswer = document.getElementById("res-answer");
const resReason = document.getElementById("res-reason");

const simMeter = document.getElementById("sim-meter");
const simPct = document.getElementById("sim-pct");
const simFill = document.getElementById("sim-fill");

const costBarRouteops = document.getElementById("cost-bar-routeops");
const costBarPremium = document.getElementById("cost-bar-premium");
const costLabelRouteops = document.getElementById("cost-label-routeops");
const costLabelPremium = document.getElementById("cost-label-premium");

const refreshLogsBtn = document.getElementById("refresh-logs-btn");
const resetDemoBtn = document.getElementById("reset-demo-btn");
const logsTbody = document.getElementById("logs-tbody");
const tierDistBar = document.getElementById("tier-dist-bar");

const runEvalsBtn = document.getElementById("run-evals-btn");
const evalsSkeleton = document.getElementById("evals-skeleton");
const evalsSummary = document.getElementById("evals-summary");
const evalRingFg = document.getElementById("eval-ring-fg");
const evalScore = document.getElementById("eval-score");
const evalCounts = document.getElementById("eval-counts");
const evalCategories = document.getElementById("eval-categories");
const evalsTbody = document.getElementById("evals-tbody");

const REDUCED_MOTION = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const TIER_ROLES = {
  cached: "cached",
  clarify: "clarify (local)",
  small: "small (fast/cheap)",
  medium: "medium (quality specialist)",
  large: "large (hard reasoning)",
};

let totalEvalCases = 0;
let authRequired = false;
let prevHero = { saved: 0, hitRate: 0, latency: 0 };

function getApiHeaders(extra = {}) {
  const headers = { ...extra };
  const key = sessionStorage.getItem("routeops_api_key");
  if (key) {
    headers["X-API-Key"] = key;
  }
  return headers;
}

function promptForApiKeyIfNeeded(force = false) {
  if (!authRequired && !force) return true;
  let key = sessionStorage.getItem("routeops_api_key");
  if (!key || force) {
    const entered = window.prompt("Enter ROUTEOPS_API_KEY (stored in sessionStorage only):");
    if (!entered || !entered.trim()) return false;
    sessionStorage.setItem("routeops_api_key", entered.trim());
  }
  return true;
}

async function apiFetch(url, options = {}) {
  if (authRequired) {
    promptForApiKeyIfNeeded(false);
  }
  const res = await fetch(url, {
    ...options,
    headers: getApiHeaders(options.headers || {}),
  });
  if (res.status === 401) {
    const ok = promptForApiKeyIfNeeded(true);
    if (ok) {
      return fetch(url, {
        ...options,
        headers: getApiHeaders(options.headers || {}),
      });
    }
  }
  return res;
}

function fmtUsd(val) {
  const num = Number(val || 0);
  if (num < 0) return `-$${Math.abs(num).toFixed(6)}`;
  return `$${num.toFixed(6)}`;
}

function fmtLocalTime(isoStr) {
  if (!isoStr) return "-";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return isoStr.slice(11, 19);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderInlineMarkdown(escapedLine) {
  return escapedLine
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

function renderSafeMarkdown(rawText) {
  const safe = escapeHtml(rawText || "");
  const codeBlocks = [];
  const withPlaceholders = safe.replace(/```[a-zA-Z0-9_-]*\n?([\s\S]*?)```/g, (_, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`);
    return `\n@@CODEBLOCK_${idx}@@\n`;
  });

  const lines = withPlaceholders.split(/\r?\n/);
  const out = [];
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { out.push("</ul>"); inUl = false; }
    if (inOl) { out.push("</ol>"); inOl = false; }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      closeLists();
      continue;
    }
    const cbMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
    if (cbMatch) {
      closeLists();
      out.push(codeBlocks[Number(cbMatch[1])]);
      continue;
    }
    if (/^#{1,3}\s+/.test(trimmed)) {
      closeLists();
      out.push(`<h4>${renderInlineMarkdown(trimmed.replace(/^#{1,3}\s+/, ""))}</h4>`);
      continue;
    }
    if (/^[-*]\s+/.test(trimmed)) {
      if (inOl) { out.push("</ol>"); inOl = false; }
      if (!inUl) { out.push("<ul>"); inUl = true; }
      out.push(`<li>${renderInlineMarkdown(trimmed.replace(/^[-*]\s+/, ""))}</li>`);
      continue;
    }
    if (/^\d+\.\s+/.test(trimmed)) {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (!inOl) { out.push("<ol>"); inOl = true; }
      out.push(`<li>${renderInlineMarkdown(trimmed.replace(/^\d+\.\s+/, ""))}</li>`);
      continue;
    }
    closeLists();
    out.push(`<p>${renderInlineMarkdown(trimmed)}</p>`);
  }
  closeLists();
  return out.join("");
}

function animateNumber(el, from, to, formatter) {
  if (REDUCED_MOTION || Math.abs(to - from) < 1e-9) {
    el.textContent = formatter(to);
    return;
  }
  const start = performance.now();
  const duration = 280;
  function tick(now) {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = formatter(from + (to - from) * eased);
    if (t < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

function positionTabIndicator(activeBtn) {
  if (!activeBtn || !tabIndicator) return;
  tabIndicator.style.width = `${activeBtn.offsetWidth}px`;
  tabIndicator.style.transform = `translateX(${activeBtn.offsetLeft}px)`;
}

function resetFlow() {
  flowNodes.forEach((node) => {
    node.classList.remove("active-green", "active-blue", "skipped");
  });
  flowPulseDot.className = "flow-pulse-dot";
  flowCaption.textContent = "";
  flowCaption.classList.add("hidden");
}

function startFlowPulse() {
  flowNodes.forEach((node) => node.classList.remove("active-green", "active-blue", "skipped"));
  flowPulseDot.className = "flow-pulse-dot running";
}

function highlightFlow(isCacheHit, tier) {
  const cachePath = new Set(["prompt", "cache", "log"]);
  const clarifyPath = new Set(["prompt", "router", "log"]);
  flowNodes.forEach((node) => {
    node.classList.remove("active-green", "active-blue", "skipped");
    const step = node.dataset.step;
    if (isCacheHit) {
      if (cachePath.has(step)) {
        node.classList.add("active-green");
      } else {
        node.classList.add("skipped");
      }
    } else if (tier === "clarify") {
      if (clarifyPath.has(step)) {
        node.classList.add("active-blue");
      } else {
        node.classList.add("skipped");
      }
    } else {
      node.classList.add("active-blue");
    }
  });

  flowPulseDot.className = `flow-pulse-dot ${isCacheHit ? "done-green" : "done-blue"}`;
  if (isCacheHit) {
    flowCaption.textContent = "Cache hit: no model call, $0";
  } else if (tier === "clarify") {
    flowCaption.textContent = "Vague prompt: asked for clarification locally, $0";
  } else {
    flowCaption.textContent = `Cache miss: routed to ${TIER_ROLES[tier] || tier}`;
  }
  flowCaption.classList.remove("hidden");
}

function updateHeroStats(stats) {
  const saved = Number(stats.money_saved || 0);
  const hitRate = Number(stats.cache_hit_rate || 0) * 100;
  const median = Number(
    stats.median_latency_ms !== undefined ? stats.median_latency_ms : stats.avg_latency_ms || 0
  );

  heroSaved.className = `hero-value ${saved < 0 ? "text-red" : "text-green"}`;
  animateNumber(heroSaved, prevHero.saved, saved, fmtUsd);
  animateNumber(heroHitRate, prevHero.hitRate, hitRate, (v) => `${v.toFixed(1)}%`);
  animateNumber(heroLatency, prevHero.latency, median, (v) => `${v.toFixed(1)} ms`);

  prevHero = { saved, hitRate, latency: median };
}

function updateCacheModeBadge(cacheMode, embeddingModel) {
  cacheModeBadge.textContent =
    cacheMode === "lexical_fallback"
      ? "Cache: Lexical Fallback"
      : `Cache: ${embeddingModel || "BAAI/bge-small-en-v1.5"}`;
  cacheModeBadge.className = "badge badge-calm";
}

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    tabButtons.forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", b === btn ? "true" : "false");
    });
    positionTabIndicator(btn);
    tabPanels.forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${target}`);
    });
    if (target === "logs") {
      loadLogsAndStats();
    }
  });
});

window.addEventListener("resize", () => {
  positionTabIndicator(document.querySelector(".tab-btn.active"));
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    promptInput.value = chip.dataset.prompt || "";
    charCount.textContent = `${promptInput.value.length} / 4000 chars`;
    promptInput.focus();
  });
});

promptInput.addEventListener("input", () => {
  charCount.textContent = `${promptInput.value.length} / 4000 chars`;
});

async function loadHealthAndHero() {
  positionTabIndicator(document.querySelector(".tab-btn.active"));
  try {
    const healthRes = await fetch("/health");
    const health = await healthRes.json();
    authRequired = Boolean(health.auth_required);
    if (authRequired) {
      authBadge.textContent = "Auth: Key Required";
      authBadge.className = "badge badge-blue";
    } else {
      authBadge.textContent = "Auth: Local Open";
      authBadge.className = "badge badge-calm";
    }
    if (health.mode === "mock") {
      modeBadge.textContent = "Mock Mode (Offline)";
      modeBadge.className = "badge badge-calm";
    } else {
      modeBadge.textContent = "Groq Live";
      modeBadge.className = "badge badge-blue";
    }
    updateCacheModeBadge(health.cache_mode, health.embedding_model);
    if (health.eval_cases_count) {
      totalEvalCases = Number(health.eval_cases_count);
      runEvalsBtn.textContent = `Run ${totalEvalCases} Evals`;
      const emptyCell = document.getElementById("evals-empty-cell");
      if (emptyCell) {
        emptyCell.textContent = `Click "Run ${totalEvalCases} Evals" to run the offline evaluation suite.`;
      }
    }
    if (!authRequired || sessionStorage.getItem("routeops_api_key")) {
      const statsRes = await apiFetch("/api/stats");
      if (statsRes.ok) {
        updateHeroStats(await statsRes.json());
      }
    }
  } catch {
    modeBadge.textContent = "Server Offline";
    modeBadge.className = "badge badge-fail";
  }
}

routeForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  routeError.classList.add("hidden");
  resultCard.classList.add("hidden");
  routeSkeleton.classList.remove("hidden");
  startFlowPulse();

  const prompt = promptInput.value.trim();
  if (!prompt) return;

  sendBtn.disabled = true;
  sendBtn.textContent = "Routing...";

  try {
    const res = await apiFetch("/api/route", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Request failed.");
    }

    highlightFlow(Boolean(data.cache_hit), data.tier);

    resCacheBadge.textContent = data.cache_hit
      ? `Cache Hit (${Number(data.similarity || 0).toFixed(2)})`
      : "Cache Miss";
    resCacheBadge.className = `badge ${data.cache_hit ? "badge-hit" : "badge-miss"}`;

    resTierBadge.textContent = `Tier: ${TIER_ROLES[data.tier] || data.tier}`;
    resTierBadge.className = "badge badge-calm";

    if (data.escalated) {
      resEscalatedBadge.textContent = `Escalated: ${data.escalated_from} -> ${data.tier} (${data.escalation_reason})`;
      resEscalatedBadge.classList.remove("hidden");
    } else {
      resEscalatedBadge.classList.add("hidden");
    }

    resAnswer.innerHTML = renderSafeMarkdown(data.answer);

    if (data.cache_hit && data.similarity != null) {
      const pct = Math.max(0, Math.min(100, Number(data.similarity) * 100));
      simPct.textContent = `${pct.toFixed(1)}%`;
      simFill.style.width = `${pct.toFixed(1)}%`;
      simMeter.classList.remove("hidden");
    } else {
      simMeter.classList.add("hidden");
    }

    const rCost = Number(data.cost || 0);
    const pCost = Number(data.premium_baseline_cost || 0);
    if (pCost <= 0) {
      costBarRouteops.style.width = "0%";
      costBarPremium.style.width = "0%";
    } else {
      costBarRouteops.style.width = `${Math.min(100, (rCost / pCost) * 100).toFixed(1)}%`;
      costBarPremium.style.width = "100%";
    }
    costLabelRouteops.textContent = fmtUsd(rCost);
    costLabelPremium.textContent = fmtUsd(pCost);

    resModel.textContent = data.max_output_tokens
      ? `${data.model} (cap ${data.max_output_tokens})`
      : data.model;
    resLatency.textContent = `${Number(data.latency_ms).toFixed(1)} ms`;
    resCost.textContent = fmtUsd(rCost);
    resSaved.textContent = fmtUsd(data.money_saved);
    resSaved.className = `metric-value ${Number(data.money_saved || 0) < 0 ? "text-red" : "text-green"}`;
    const scoreText = data.routing_score != null ? `Score ${data.routing_score}/100 • ` : "";
    const topFeature = Array.isArray(data.routing_features) && data.routing_features.length
      ? data.routing_features[0]
      : data.routing_reason || "";
    resReason.textContent = `${scoreText}${topFeature}`;
    updateCacheModeBadge(data.cache_mode, data.embedding_version);

    resultCard.classList.remove("hidden");

    const statsRes = await apiFetch("/api/stats");
    if (statsRes.ok) {
      updateHeroStats(await statsRes.json());
    }
  } catch (err) {
    resetFlow();
    routeError.textContent = err.message;
    routeError.classList.remove("hidden");
  } finally {
    routeSkeleton.classList.add("hidden");
    sendBtn.disabled = false;
    sendBtn.textContent = "Send Prompt";
  }
});

async function loadLogsAndStats() {
  try {
    const [statsRes, logsRes] = await Promise.all([
      apiFetch("/api/stats"),
      apiFetch("/api/logs?limit=50"),
    ]);
    const stats = await statsRes.json();
    const logsData = await logsRes.json();

    updateHeroStats(stats);

    document.getElementById("stat-total").textContent = stats.total_requests;
    document.getElementById("stat-cost").textContent = fmtUsd(stats.total_cost);
    document.getElementById("stat-avg-latency").textContent = `Avg: ${Number(stats.avg_latency_ms || 0).toFixed(1)} ms`;

    const t = stats.requests_per_tier || {};
    const totalReq = Math.max(1, Number(stats.total_requests || 0));
    const segments = [
      { key: "cached", cls: "tier-seg-cached", count: t.cached || 0 },
      { key: "small", cls: "tier-seg-small", count: t.small || 0 },
      { key: "medium", cls: "tier-seg-medium", count: t.medium || 0 },
      { key: "large", cls: "tier-seg-large", count: t.large || 0 },
    ];
    tierDistBar.innerHTML = segments
      .filter((s) => s.count > 0)
      .map((s) => `<span class="${s.cls}" style="width: ${(s.count / totalReq) * 100}%"></span>`)
      .join("");

    document.getElementById("stat-tiers").innerHTML = `
      <span class="tier-chip">Cached: ${t.cached || 0}</span>
      <span class="tier-chip">Small: ${t.small || 0}</span>
      <span class="tier-chip">Medium: ${t.medium || 0}</span>
      <span class="tier-chip">Large: ${t.large || 0}</span>
    `;

    const rows = logsData.logs || [];
    if (!rows.length) {
      logsTbody.innerHTML = '<tr><td colspan="10" class="empty-cell">No requests logged yet. Send a prompt in the Try it tab to see live logs.</td></tr>';
      return;
    }

    const maxSaved = Math.max(...rows.map((r) => Math.max(0, Number(r.money_saved || 0))), 1e-9);

    logsTbody.innerHTML = rows
      .map((r) => {
        const localTime = fmtLocalTime(r.created_at);
        const shortReqId = r.request_id ? r.request_id.slice(0, 8) : "-";
        const shortPrompt = r.prompt.length > 64 ? `${r.prompt.slice(0, 64)}...` : r.prompt;
        const cacheTag = r.cache_hit
          ? `<span class="badge badge-hit">HIT</span>`
          : `<span class="badge badge-miss">MISS</span>`;
        const statusTag = r.status === "ok"
          ? `<span class="text-green">ok</span>`
          : `<span class="badge badge-fail">${escapeHtml(r.status)}</span>`;

        const savedVal = Number(r.money_saved || 0);
        const barPct = savedVal > 0 ? Math.max(6, Math.round((savedVal / maxSaved) * 100)) : 0;

        return `
          <tr>
            <td class="mono col-nowrap" title="${escapeHtml(r.created_at)}">${escapeHtml(localTime)}</td>
            <td class="mono col-nowrap muted" title="${escapeHtml(r.request_id || "")}">${escapeHtml(shortReqId)}</td>
            <td class="col-prompt" title="${escapeHtml(r.prompt)}">${escapeHtml(shortPrompt)}</td>
            <td class="col-nowrap">${escapeHtml(r.tier)}</td>
            <td class="mono col-nowrap">${escapeHtml(r.model)}</td>
            <td class="col-nowrap">${cacheTag}</td>
            <td class="col-nowrap">${Number(r.latency_ms).toFixed(1)} ms</td>
            <td class="col-nowrap">${fmtUsd(r.estimated_cost)}</td>
            <td class="col-nowrap">
              <div class="saved-cell">
                <span class="${savedVal < 0 ? "text-red" : "text-green"}">${fmtUsd(savedVal)}</span>
                <div class="mini-bar-track"><div class="mini-bar-fill" style="width: ${barPct}%"></div></div>
              </div>
            </td>
            <td class="col-nowrap">${statusTag}</td>
          </tr>
        `;
      })
      .join("");
  } catch (err) {
    logsTbody.innerHTML = `<tr><td colspan="10" class="empty-cell">Failed to load logs: ${escapeHtml(err.message)}</td></tr>`;
  }
}

refreshLogsBtn.addEventListener("click", loadLogsAndStats);

resetDemoBtn.addEventListener("click", async () => {
  const ok = window.confirm(
    "Clear all logged requests and cached answers? (.env will not be touched)"
  );
  if (!ok) return;
  resetDemoBtn.disabled = true;
  try {
    const res = await apiFetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirm: true }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Reset failed.");
    }
    resultCard.classList.add("hidden");
    resetFlow();
    await loadLogsAndStats();
  } catch (err) {
    alert(err.message);
  } finally {
    resetDemoBtn.disabled = false;
  }
});

runEvalsBtn.addEventListener("click", async () => {
  runEvalsBtn.disabled = true;
  runEvalsBtn.textContent = "Running...";
  evalsSkeleton.classList.remove("hidden");
  evalsSummary.classList.add("hidden");

  try {
    const res = await apiFetch("/api/evals/run", { method: "POST" });
    const data = await res.json();

    const pct = Number(data.score_percent || 0);
    totalEvalCases = Number(data.total_cases || totalEvalCases);
    const circumference = 201.06;
    evalRingFg.style.strokeDashoffset = String(circumference * (1 - pct / 100));
    evalScore.textContent = `${pct}%`;
    evalCounts.textContent = `${data.passed} of ${data.total_cases} passed (mock mode)`;

    const cats = data.by_category || {};
    evalCategories.innerHTML = Object.entries(cats)
      .map(([name, c]) => {
        const catPct = c.total > 0 ? Math.round((c.passed / c.total) * 100) : 0;
        const partialCls = c.passed < c.total ? "partial" : "";
        return `
          <div class="cat-bar-item">
            <div class="cat-bar-head">
              <span>${escapeHtml(name)}</span>
              <span>${c.passed}/${c.total}</span>
            </div>
            <div class="cat-bar-track">
              <div class="cat-bar-fill ${partialCls}" style="width: ${catPct}%"></div>
            </div>
          </div>
        `;
      })
      .join("");
    evalsSummary.classList.remove("hidden");

    evalsTbody.innerHTML = (data.results || [])
      .map((item) => {
        const badge = item.passed
          ? `<span class="badge badge-hit">PASS</span>`
          : `<span class="badge badge-fail">FAIL</span>`;
        return `
          <tr>
            <td class="mono col-nowrap">${escapeHtml(item.id)}</td>
            <td class="col-nowrap">${escapeHtml(item.category)}</td>
            <td>${escapeHtml(item.name)}</td>
            <td class="col-nowrap">${badge}</td>
            <td class="muted">${escapeHtml(item.reason)}</td>
          </tr>
        `;
      })
      .join("");
  } catch (err) {
    evalsTbody.innerHTML = `<tr><td colspan="5" class="empty-cell">Eval run failed: ${escapeHtml(err.message)}</td></tr>`;
  } finally {
    evalsSkeleton.classList.add("hidden");
    runEvalsBtn.disabled = false;
    runEvalsBtn.textContent = totalEvalCases ? `Run ${totalEvalCases} Evals` : "Run Evals";
  }
});

loadHealthAndHero();
