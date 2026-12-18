(function () {
  "use strict";

  const FEATURE_NAMES = [
    "NAICS Code",
    "Job Title",
    "Noise-generating activities",
    "Noise type (C/IMP/I)",
  ];

  const state = {
    data: null,
    activeTab: "overview",
    selectedPresetIndex: 0,
  };

  /* -------------------- DOM & Formatting Helpers -------------------- */

  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtNum(val, decimals = 2) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "—";
    return n.toFixed(decimals);
  }

  function fmtInt(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "—";
    return Math.round(n).toLocaleString("en-US");
  }

  function fmtPct(val, decimals = 1) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "—";
    return `${(n * 100).toFixed(decimals)}%`;
  }

  function fmtPValue(p) {
    const n = Number(p);
    if (!Number.isFinite(n)) return "—";
    if (n === 0 || n < 1e-300) return "< 1e-300";
    if (n < 0.001) return n.toExponential(2);
    return n.toFixed(4);
  }

  function classifyTier(dba) {
    if (dba < 85.0) return { label: "Safe (<85 dBA)", short: "Safe", cls: "safe", color: "#15803d" };
    if (dba < 90.0) return { label: "Warning (85–89.9 dBA)", short: "Warning", cls: "warning", color: "#d97706" };
    return { label: "Danger (≥90 dBA)", short: "Danger", cls: "danger", color: "#b91c1c" };
  }

  function normalizeNaics(val) {
    return String(val ?? "").trim().replace(/\.0+$/, "");
  }

  function normalizeJobTitle(val) {
    return String(val ?? "")
      .replace(/[^a-zA-Z\s]/g, "")
      .toLowerCase()
      .trim();
  }

  function normalizeActivity(val) {
    return String(val ?? "");
  }

  function lookupExact(table, rawVal) {
    const raw = String(rawVal ?? "");
    if (table && Object.prototype.hasOwnProperty.call(table, raw)) {
      return { matched: true, key: raw, value: table[raw] };
    }
    return { matched: false, key: raw, value: undefined };
  }

  function quantileSorted(sorted, q) {
    if (!sorted.length) return 0;
    const pos = (sorted.length - 1) * q;
    const base = Math.floor(pos);
    const rest = pos - base;
    if (sorted[base + 1] !== undefined) {
      return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
    }
    return sorted[base];
  }

  /* -------------------- SVG & Tooltip Helpers -------------------- */

  const SVG_NS = "http://www.w3.org/2000/svg";

  function svgEl(tag, attrs = {}, textContent = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) {
        el.setAttribute(k, String(v));
      }
    }
    if (textContent !== null) {
      el.textContent = String(textContent);
    }
    return el;
  }

  function createSvgRoot(width, height, ariaLabel) {
    return svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": ariaLabel,
    });
  }

  function bindTooltip(target, htmlBuilder) {
    const tooltip = $("svg-tooltip");
    if (!tooltip) return;

    target.style.cursor = "pointer";
    target.addEventListener("mouseenter", (evt) => {
      tooltip.innerHTML = htmlBuilder();
      tooltip.hidden = false;
      positionTooltip(evt, tooltip);
    });
    target.addEventListener("mousemove", (evt) => {
      positionTooltip(evt, tooltip);
    });
    target.addEventListener("mouseleave", () => {
      tooltip.hidden = true;
    });
  }

  function positionTooltip(evt, tooltip) {
    const pad = 14;
    const rect = tooltip.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + rect.width > window.innerWidth - 10) {
      x = Math.max(10, evt.clientX - rect.width - pad);
    }
    if (y + rect.height > window.innerHeight - 10) {
      y = Math.max(10, evt.clientY - rect.height - pad);
    }
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
  }

  /* -------------------- Tab & Banner Management -------------------- */

  function showStatus(msg, isError = false) {
    const banner = $("status-banner");
    if (!banner) return;
    banner.textContent = msg;
    banner.classList.toggle("error", isError);
    banner.hidden = false;
  }

  function hideStatus() {
    const banner = $("status-banner");
    if (banner) banner.hidden = true;
  }

  function switchTab(tabKey) {
    state.activeTab = tabKey;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const isActive = btn.dataset.tab === tabKey;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      const isActive = panel.id === `panel-${tabKey}`;
      panel.classList.toggle("active", isActive);
      panel.hidden = !isActive;
    });
  }

  /* -------------------- Tab 1: OHS Overview & Pipeline -------------------- */

  function renderOverview(data) {
    const funnel = data.pipeline_funnel;
    const stats = data.summary_stats;
    const tiers = stats.tier_counts;

    // 1. Pipeline Funnel
    const funnelSteps = [
      {
        step: "Stage 1 • Raw Workbooks",
        title: "Multi-Sheet HHE Files",
        metric: `${fmtInt(funnel.raw_personal)} Personal`,
        detail: `${fmtInt(funnel.raw_company)} companies • ${fmtInt(funnel.raw_area)} area records`,
      },
      {
        step: "Stage 2 • Deduplication",
        title: "Orphan & Duplicate Removal",
        metric: `${fmtInt(funnel.dedup_personal)} Personal`,
        detail: `${fmtInt(funnel.dedup_company)} unique HHEs • ${fmtInt(funnel.dedup_area)} area`,
      },
      {
        step: "Stage 3 • Relational Join",
        title: "Company + Personal Merge",
        metric: `${fmtInt(funnel.merged_rows)} × ${fmtInt(funnel.merged_cols)}`,
        detail: "Left join on HHE No. (replaces manual VLOOKUP)",
      },
      {
        step: "Stage 4 • Analytical Cohort",
        title: "Validated Modeling Dataset",
        metric: `${fmtInt(funnel.cleaned_rows)} Records`,
        detail: "Numeric dBA coerced • Job Title normalized • 0 manual steps",
      },
    ];

    $("pipeline-funnel-container").innerHTML = funnelSteps
      .map(
        (s) => `
      <div class="funnel-step">
        <div class="funnel-step-num">${escapeHtml(s.step)}</div>
        <div class="funnel-step-title">${escapeHtml(s.title)}</div>
        <div class="funnel-step-metric">${escapeHtml(s.metric)}</div>
        <div class="funnel-step-detail">${escapeHtml(s.detail)}</div>
      </div>`
      )
      .join("");

    // 2. KPI Strip
    const notSafePct = stats.count > 0 ? stats.not_safe_count / stats.count : 0;
    const dangerPct = stats.count > 0 ? tiers.danger / stats.count : 0;
    const kpis = [
      {
        label: "Analytical Samples",
        value: fmtInt(stats.count),
        sub: `${fmtInt(funnel.dedup_company)} facilities nationwide`,
        accent: "accent-teal",
      },
      {
        label: "Mean Personal TWA",
        value: `${fmtNum(stats.mean, 2)} dBA`,
        sub: `Median ${fmtNum(stats.median, 2)} • SD ${fmtNum(stats.std, 2)}`,
        accent: "",
      },
      {
        label: "NIOSH REL Exceedance",
        value: fmtPct(notSafePct, 1),
        sub: `${fmtInt(stats.not_safe_count)} workers ≥ 85 dBA`,
        accent: "accent-warning",
      },
      {
        label: "OSHA PEL Danger",
        value: fmtPct(dangerPct, 1),
        sub: `${fmtInt(tiers.danger)} workers ≥ 90 dBA`,
        accent: "accent-danger",
      },
      {
        label: "Retained Extremes",
        value: fmtInt(stats.outlier_count),
        sub: `Outside IQR [${fmtNum(stats.iqr_lower, 1)}, ${fmtNum(stats.iqr_upper, 1)}]`,
        accent: "accent-safe",
      },
    ];

    $("overview-kpis").innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-card ${k.accent}">
        <div class="kpi-label">${escapeHtml(k.label)}</div>
        <div class="kpi-value">${escapeHtml(k.value)}</div>
        <div class="kpi-sub">${escapeHtml(k.sub)}</div>
      </div>`
      )
      .join("");

    $("hist-meta-tag").textContent = `n = ${fmtInt(stats.count)} • NIOSH REL 85 dBA`;

    // 3. Histogram SVG
    renderOverviewHistogram(stats);

    // 4. Boxplot Summary Strip
    $("overview-boxplot-strip").innerHTML = [
      `Min: <strong>${fmtNum(stats.min, 1)}</strong>`,
      `Q1: <strong>${fmtNum(stats.q1, 1)}</strong>`,
      `Median: <strong>${fmtNum(stats.median, 1)}</strong>`,
      `Mean: <strong>${fmtNum(stats.mean, 2)}</strong>`,
      `Q3: <strong>${fmtNum(stats.q3, 1)}</strong>`,
      `Max: <strong>${fmtNum(stats.max, 1)}</strong>`,
      `Skew: <strong>${fmtNum(stats.skew, 3)}</strong>`,
    ].join(" ");

    // 5. Compliance Tier Breakdown
    const safePct = stats.count > 0 ? (tiers.safe / stats.count) * 100 : 0;
    const warnPct = stats.count > 0 ? (tiers.warning / stats.count) * 100 : 0;
    const dangPct = stats.count > 0 ? (tiers.danger / stats.count) * 100 : 0;

    $("compliance-tier-container").innerHTML = `
      <div class="tier-stacked-bar" role="img" aria-label="Compliance tier distribution bar">
        <div class="tier-segment tier-seg-safe" style="width:${safePct.toFixed(2)}%" title="Safe: ${safePct.toFixed(1)}%">${safePct >= 10 ? safePct.toFixed(1) + "%" : ""}</div>
        <div class="tier-segment tier-seg-warning" style="width:${warnPct.toFixed(2)}%" title="Warning: ${warnPct.toFixed(1)}%">${warnPct >= 10 ? warnPct.toFixed(1) + "%" : ""}</div>
        <div class="tier-segment tier-seg-danger" style="width:${dangPct.toFixed(2)}%" title="Danger: ${dangPct.toFixed(1)}%">${dangPct >= 10 ? dangPct.toFixed(1) + "%" : ""}</div>
      </div>
      <div class="tier-row tier-safe clickable-tier" data-tier="Safe" role="button" tabindex="0" title="Click to drill into Safe (<85 dBA) records">
        <div>
          <div class="tier-row-title">Safe (&lt; 85.0 dBA)</div>
          <div class="tier-row-sub">Within NIOSH Recommended Exposure Limit &bull; Click to drill down</div>
        </div>
        <div class="tier-row-val">${fmtInt(tiers.safe)} (${safePct.toFixed(1)}%)</div>
      </div>
      <div class="tier-row tier-warning clickable-tier" data-tier="Warning" role="button" tabindex="0" title="Click to drill into Warning (85–89.9 dBA) records">
        <div>
          <div class="tier-row-title">Warning (85.0 &ndash; 89.9 dBA)</div>
          <div class="tier-row-sub">Exceeds NIOSH REL; hearing conservation required &bull; Click to drill down</div>
        </div>
        <div class="tier-row-val">${fmtInt(tiers.warning)} (${warnPct.toFixed(1)}%)</div>
      </div>
      <div class="tier-row tier-danger clickable-tier" data-tier="Danger" role="button" tabindex="0" title="Click to drill into Danger (>=90 dBA) records">
        <div>
          <div class="tier-row-title">Danger (&ge; 90.0 dBA)</div>
          <div class="tier-row-sub">Exceeds OSHA Permissible Exposure Limit (PEL) &bull; Click to drill down</div>
        </div>
        <div class="tier-row-val">${fmtInt(tiers.danger)} (${dangPct.toFixed(1)}%)</div>
      </div>
    `;

    document.querySelectorAll("#compliance-tier-container .clickable-tier").forEach((row) => {
      const handler = () => openTierDrilldown(row.dataset.tier);
      row.addEventListener("click", handler);
      row.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          handler();
        }
      });
    });

    const closeBtn = $("btn-close-tier-drilldown");
    if (closeBtn) {
      closeBtn.addEventListener("click", () => {
        $("tier-drilldown-panel").hidden = true;
        document.querySelectorAll("#compliance-tier-container .clickable-tier").forEach((r) => r.classList.remove("active-drill"));
      });
    }

    $("outlier-callout").innerHTML = `
      <strong>Domain Retention Policy:</strong> ${fmtInt(stats.outlier_count)} measurements fall outside
      the 1.5&times; IQR fence (<code>${fmtNum(stats.iqr_lower, 2)}</code> to <code>${fmtNum(stats.iqr_upper, 2)} dBA</code>).
      These are genuine occupational extremes (e.g., flight attendants at 56.8&ndash;64.1 dBA; firearms instructors
      and electronics demanufacturing up to 116.7 dBA) and are intentionally retained for hazard fidelity.
    `;
  }

  function openTierDrilldown(tierName) {
    if (!state.data) return;
    const records = (state.data.records || []).filter((r) => classifyTier(r.dba).short === tierName);
    const panel = $("tier-drilldown-panel");
    const body = $("tier-drilldown-body");
    const title = $("tier-drilldown-title");
    if (!panel || !body || !title) return;

    document.querySelectorAll("#compliance-tier-container .clickable-tier").forEach((r) => {
      r.classList.toggle("active-drill", r.dataset.tier === tierName);
    });

    const meanDba = records.length ? records.reduce((a, r) => a + r.dba, 0) / records.length : 0;
    const sectorCounts = new Map();
    const jobCounts = new Map();
    records.forEach((r) => {
      sectorCounts.set(r.nora_sector, (sectorCounts.get(r.nora_sector) || 0) + 1);
      jobCounts.set(r.job_title, (jobCounts.get(r.job_title) || 0) + 1);
    });

    const topSectors = Array.from(sectorCounts.entries()).sort((a, b) => b[1] - a[1]).slice(0, 5);
    const topJobs = Array.from(jobCounts.entries()).sort((a, b) => b[1] - a[1]).slice(0, 5);

    title.textContent = `Tier Drill-Down: ${tierName} (${fmtInt(records.length)} workers, mean ${fmtNum(meanDba, 1)} dBA)`;
    body.innerHTML = `
      <div class="tier-drill-grid">
        <div>
          <strong>Top NORA Sectors in ${escapeHtml(tierName)} Tier</strong>
          <ul class="tier-drill-list">
            ${topSectors.map(([sec, cnt]) => `<li>${escapeHtml(sec)}: <strong>${fmtInt(cnt)}</strong> (${((cnt / Math.max(1, records.length)) * 100).toFixed(1)}%)</li>`).join("")}
          </ul>
        </div>
        <div>
          <strong>Most Frequent Job Titles in ${escapeHtml(tierName)} Tier</strong>
          <ul class="tier-drill-list">
            ${topJobs.map(([job, cnt]) => `<li><code>${escapeHtml(job)}</code>: <strong>${fmtInt(cnt)}</strong> samples</li>`).join("")}
          </ul>
        </div>
      </div>
    `;
    panel.hidden = false;

    const toExpBtn = $("btn-tier-to-explorer");
    if (toExpBtn) {
      toExpBtn.onclick = () => {
        $("filter-tier").value = tierName;
        switchTab("explorer");
        updateExplorer();
      };
    }
  }

  function renderOverviewHistogram(stats) {
    const container = $("overview-histogram");
    container.innerHTML = "";
    const bins = stats.histogram_bins || [];
    if (!bins.length) {
      container.textContent = "No histogram data available.";
      return;
    }

    const W = 680;
    const H = 310;
    const margin = { top: 28, right: 20, bottom: 44, left: 48 };
    const plotW = W - margin.left - margin.right;
    const plotH = H - margin.top - margin.bottom;

    const minX = Math.min(...bins.map((b) => b.bin_start), 50);
    const maxX = Math.max(...bins.map((b) => b.bin_end), 118);
    const maxCount = Math.max(...bins.map((b) => b.count), 1);

    const xScale = (val) => margin.left + ((val - minX) / (maxX - minX)) * plotW;
    const yScale = (val) => margin.top + plotH - (val / (maxCount * 1.12)) * plotH;

    const svg = createSvgRoot(W, H, "NIOSH REL personal noise exposure histogram");

    // Y gridlines
    const yTicks = 5;
    for (let i = 0; i <= yTicks; i++) {
      const val = Math.round((maxCount * 1.12 * i) / yTicks);
      const y = yScale(val);
      svg.appendChild(svgEl("line", { x1: margin.left, y1: y, x2: W - margin.right, y2: y, stroke: "#e2e8f0", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: margin.left - 8, y: y + 4, "text-anchor": "end", fill: "#64748b", "font-size": 11 }, val));
    }

    // Bars
    bins.forEach((b) => {
      const mid = (b.bin_start + b.bin_end) / 2;
      const tier = classifyTier(mid);
      const x1 = xScale(b.bin_start);
      const x2 = xScale(b.bin_end);
      const bw = Math.max(2, x2 - x1 - 1.5);
      const y = yScale(b.count);
      const bh = margin.top + plotH - y;

      const rect = svgEl("rect", {
        x: x1 + 0.75,
        y,
        width: bw,
        height: Math.max(0, bh),
        fill: tier.color,
        opacity: 0.86,
        rx: 2,
      });

      rect.addEventListener("mouseenter", () => rect.setAttribute("opacity", "1"));
      rect.addEventListener("mouseleave", () => rect.setAttribute("opacity", "0.86"));
      bindTooltip(rect, () => {
        const share = stats.count > 0 ? ((b.count / stats.count) * 100).toFixed(1) : "0.0";
        return `
          <strong>${fmtNum(b.bin_start, 1)} &ndash; ${fmtNum(b.bin_end, 1)} dBA</strong><br>
          Count: <strong>${fmtInt(b.count)}</strong> (${share}%)<br>
          Tier: ${escapeHtml(tier.label)}
        `;
      });
      svg.appendChild(rect);
    });

    // X axis ticks
    for (let v = Math.ceil(minX / 10) * 10; v <= maxX; v += 10) {
      const x = xScale(v);
      svg.appendChild(svgEl("line", { x1: x, y1: margin.top + plotH, x2: x, y2: margin.top + plotH + 5, stroke: "#64748b" }));
      svg.appendChild(svgEl("text", { x, y: margin.top + plotH + 19, "text-anchor": "middle", fill: "#475569", "font-size": 11 }, v));
    }

    // Axes lines
    svg.appendChild(svgEl("line", { x1: margin.left, y1: margin.top + plotH, x2: W - margin.right, y2: margin.top + plotH, stroke: "#334155", "stroke-width": 1.2 }));
    svg.appendChild(svgEl("line", { x1: margin.left, y1: margin.top, x2: margin.left, y2: margin.top + plotH, stroke: "#334155", "stroke-width": 1.2 }));

    // Axis Labels
    svg.appendChild(svgEl("text", { x: margin.left + plotW / 2, y: H - 6, "text-anchor": "middle", fill: "#334155", "font-size": 12, "font-weight": 600 }, "Personal Noise Exposure — NIOSH REL (dBA TWA)"));
    svg.appendChild(svgEl("text", { x: 14, y: margin.top + plotH / 2, transform: `rotate(-90 14 ${margin.top + plotH / 2})`, "text-anchor": "middle", fill: "#334155", "font-size": 12, "font-weight": 600 }, "Workers"));

    // Threshold Lines (NIOSH 85, OSHA 90)
    [
      { val: 85, label: "NIOSH REL (85)", color: "#d97706", dy: 14 },
      { val: 90, label: "OSHA PEL (90)", color: "#b91c1c", dy: 27 },
    ].forEach((t) => {
      const tx = xScale(t.val);
      svg.appendChild(
        svgEl("line", {
          x1: tx,
          y1: margin.top,
          x2: tx,
          y2: margin.top + plotH,
          stroke: t.color,
          "stroke-width": 2,
          "stroke-dasharray": "5 4",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: tx + 4,
            y: margin.top + t.dy,
            fill: t.color,
            "font-size": 11,
            "font-weight": 700,
          },
          t.label
        )
      );
    });

    container.appendChild(svg);
  }

  /* -------------------- Tab 2: Exposure Risk Explorer -------------------- */

  function initExplorer(data) {
    const vocab = data.vocabularies;

    const noraSel = $("filter-nora");
    (vocab.nora_sectors || []).forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = s;
      noraSel.appendChild(opt);
    });

    const naicsSel = $("filter-naics");
    (vocab.naics_codes || []).forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      naicsSel.appendChild(opt);
    });

    const ntSel = $("filter-noise-type");
    (vocab.noise_types || []).forEach((nt) => {
      const opt = document.createElement("option");
      opt.value = nt;
      opt.textContent = nt;
      ntSel.appendChild(opt);
    });

    ["filter-nora", "filter-naics", "filter-noise-type", "filter-tier"].forEach((id) => {
      const el = $(id);
      if (el) el.addEventListener("change", updateExplorer);
    });
    $("filter-search").addEventListener("input", updateExplorer);
    $("btn-reset-filters").addEventListener("click", () => {
      $("filter-nora").value = "";
      $("filter-naics").value = "";
      $("filter-noise-type").value = "";
      if ($("filter-tier")) $("filter-tier").value = "";
      $("filter-search").value = "";
      if ($("role-drilldown-card")) $("role-drilldown-card").hidden = true;
      updateExplorer();
    });

    updateExplorer();
  }

  function updateExplorer() {
    if (!state.data) return;
    const records = state.data.records || [];
    const nora = $("filter-nora").value;
    const naics = $("filter-naics").value;
    const noiseType = $("filter-noise-type").value;
    const tierFilter = $("filter-tier") ? $("filter-tier").value : "";
    const q = $("filter-search").value.trim().toLowerCase();

    const filtered = records.filter((r) => {
      if (nora && r.nora_sector !== nora) return false;
      if (naics && normalizeNaics(r.naics_code) !== naics) return false;
      if (noiseType && r.noise_type !== noiseType) return false;
      if (tierFilter && classifyTier(r.dba).short !== tierFilter) return false;
      if (q) {
        const hay = `${r.job_title} ${r.activity} ${r.naics_code}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    renderExplorerBreadcrumbs({ nora, naics, noiseType, tierFilter, q });
    renderExplorerKPIs(filtered);
    renderHorizontalRiskChart($("explorer-sector-chart"), filtered, "nora_sector", "NORA sector exceedance rate", (key) => {
      $("filter-nora").value = $("filter-nora").value === key ? "" : key;
      updateExplorer();
    });
    renderHorizontalRiskChart($("explorer-noise-type-chart"), filtered, "noise_type", "Noise type exceedance rate", (key) => {
      $("filter-noise-type").value = $("filter-noise-type").value === key ? "" : key;
      updateExplorer();
    });
    renderExplorerTable(filtered);
  }

  function renderExplorerBreadcrumbs(filters) {
    const bar = $("explorer-drilldown-bar");
    if (!bar) return;
    const chips = [];
    if (filters.nora) chips.push({ label: `Sector: ${filters.nora}`, clear: () => { $("filter-nora").value = ""; } });
    if (filters.naics) chips.push({ label: `NAICS: ${filters.naics}`, clear: () => { $("filter-naics").value = ""; } });
    if (filters.noiseType) chips.push({ label: `Noise Type: ${filters.noiseType}`, clear: () => { $("filter-noise-type").value = ""; } });
    if (filters.tierFilter) chips.push({ label: `Tier: ${filters.tierFilter}`, clear: () => { $("filter-tier").value = ""; } });
    if (filters.q) chips.push({ label: `Search: "${filters.q}"`, clear: () => { $("filter-search").value = ""; } });

    if (!chips.length) {
      bar.hidden = true;
      bar.innerHTML = "";
      return;
    }

    bar.hidden = false;
    bar.innerHTML = `<strong>Active Drill-Down:</strong> ` + chips.map((c, idx) =>
      `<span class="crumb-chip">${escapeHtml(c.label)} <button type="button" data-crumb-idx="${idx}" aria-label="Remove filter">&times;</button></span>`
    ).join("");

    bar.querySelectorAll("button[data-crumb-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        chips[Number(btn.dataset.crumbIdx)].clear();
        updateExplorer();
      });
    });
  }

  function renderExplorerKPIs(rows) {
    const n = rows.length;
    const meanDba = n ? rows.reduce((a, r) => a + r.dba, 0) / n : 0;
    const notSafeCount = rows.filter((r) => r.dba >= 85).length;
    const dangerCount = rows.filter((r) => r.dba >= 90).length;

    const cards = [
      { label: "Filtered Samples", value: fmtInt(n), sub: "Personal TWA measurements", accent: "accent-teal" },
      { label: "Filtered Mean TWA", value: n ? `${fmtNum(meanDba, 2)} dBA` : "—", sub: n ? "Arithmetic mean exposure" : "No matching records", accent: "" },
      { label: "NIOSH REL Exceedance", value: n ? fmtPct(notSafeCount / n, 1) : "—", sub: `${fmtInt(notSafeCount)} samples ≥ 85 dBA`, accent: "accent-warning" },
      { label: "OSHA PEL Danger", value: n ? fmtPct(dangerCount / n, 1) : "—", sub: `${fmtInt(dangerCount)} samples ≥ 90 dBA`, accent: "accent-danger" },
    ];

    $("explorer-kpis").innerHTML = cards
      .map(
        (c) => `
      <div class="kpi-card ${c.accent}">
        <div class="kpi-label">${escapeHtml(c.label)}</div>
        <div class="kpi-value">${escapeHtml(c.value)}</div>
        <div class="kpi-sub">${escapeHtml(c.sub)}</div>
      </div>`
      )
      .join("");
  }

  function renderHorizontalRiskChart(container, rows, groupKey, ariaLabel, onBarClick = null) {
    container.innerHTML = "";
    if (!rows.length) {
      container.innerHTML = `<p class="card-subtext">No records match the current filter criteria.</p>`;
      return;
    }

    const groups = new Map();
    rows.forEach((r) => {
      const k = r[groupKey] || "Unknown";
      if (!groups.has(k)) groups.set(k, { key: k, count: 0, exceed: 0, sumDba: 0 });
      const g = groups.get(k);
      g.count += 1;
      g.sumDba += r.dba;
      if (r.dba >= 85) g.exceed += 1;
    });

    const list = Array.from(groups.values())
      .map((g) => ({
        ...g,
        exceedPct: (g.exceed / g.count) * 100,
        meanDba: g.sumDba / g.count,
      }))
      .sort((a, b) => b.exceedPct - a.exceedPct || b.count - a.count);

    const rowH = 30;
    const margin = { top: 14, right: 86, bottom: 28, left: 190 };
    const W = 580;
    const H = Math.max(150, margin.top + margin.bottom + list.length * rowH);
    const plotW = W - margin.left - margin.right;

    const svg = createSvgRoot(W, H, ariaLabel);
    const xScale = (pct) => margin.left + (pct / 100) * plotW;

    [0, 25, 50, 75, 100].forEach((tick) => {
      const x = xScale(tick);
      svg.appendChild(svgEl("line", { x1: x, y1: margin.top, x2: x, y2: H - margin.bottom, stroke: "#e2e8f0", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x, y: H - 8, "text-anchor": "middle", fill: "#64748b", "font-size": 10.5 }, `${tick}%`));
    });

    list.forEach((item, idx) => {
      const y = margin.top + idx * rowH + 5;
      const barH = 18;
      const barW = Math.max(2, (item.exceedPct / 100) * plotW);
      const fill = item.exceedPct >= 70 ? "#b91c1c" : item.exceedPct >= 45 ? "#d97706" : "#0d7377";

      const labelShort = item.key.length > 26 ? `${item.key.slice(0, 24)}…` : item.key;
      svg.appendChild(
        svgEl("text", { x: margin.left - 8, y: y + 13, "text-anchor": "end", fill: "#1e293b", "font-size": 11.5, "font-weight": 600 }, labelShort)
      );

      const rect = svgEl("rect", { x: margin.left, y, width: barW, height: barH, fill, rx: 3, opacity: 0.9 });
      bindTooltip(rect, () => `
        <strong>${escapeHtml(item.key)}</strong><br>
        &ge;85 dBA Exceedance: <strong>${item.exceedPct.toFixed(1)}%</strong> (${fmtInt(item.exceed)}/${fmtInt(item.count)})<br>
        Mean Exposure: <strong>${fmtNum(item.meanDba, 2)} dBA</strong>${onBarClick ? "<br><em>Click bar to cross-filter</em>" : ""}
      `);
      if (onBarClick) {
        rect.addEventListener("click", () => onBarClick(item.key));
      }
      svg.appendChild(rect);

      svg.appendChild(
        svgEl(
          "text",
          { x: margin.left + barW + 6, y: y + 13, fill: "#334155", "font-size": 11, "font-weight": 600 },
          `${item.exceedPct.toFixed(1)}% (n=${item.count})`
        )
      );
    });

    container.appendChild(svg);
  }

  function renderExplorerTable(rows) {
    const tbody = $("explorer-table-body");
    if (!rows.length) {
      $("explorer-table-count").textContent = "0 groups";
      tbody.innerHTML = `<tr><td colspan="8">No matching records for the selected filters.</td></tr>`;
      return;
    }

    const grouped = new Map();
    rows.forEach((r) => {
      const key = `${r.job_title}|||${r.activity}|||${r.naics_code}`;
      if (!grouped.has(key)) {
        grouped.set(key, {
          job_title: r.job_title,
          activity: r.activity,
          naics_code: r.naics_code,
          count: 0,
          sum: 0,
          max: -Infinity,
          exceed: 0,
        });
      }
      const g = grouped.get(key);
      g.count += 1;
      g.sum += r.dba;
      if (r.dba > g.max) g.max = r.dba;
      if (r.dba >= 85) g.exceed += 1;
    });

    const summary = Array.from(grouped.values())
      .map((g) => ({
        ...g,
        mean: g.sum / g.count,
        exceedPct: (g.exceed / g.count) * 100,
      }))
      .sort((a, b) => b.exceedPct - a.exceedPct || b.mean - a.mean || b.count - a.count);

    $("explorer-table-count").textContent = `${fmtInt(summary.length)} job/activity groups (${fmtInt(rows.length)} samples)`;

    const topRows = summary.slice(0, 60);
    tbody.innerHTML = topRows
      .map((g, idx) => {
        const tier = classifyTier(g.mean);
        return `
        <tr class="clickable-row" data-row-idx="${idx}" title="Click to drill into this job/activity group">
          <td><strong>${escapeHtml(g.job_title)}</strong></td>
          <td>${escapeHtml(g.activity)}</td>
          <td><code>${escapeHtml(g.naics_code)}</code></td>
          <td class="num">${fmtInt(g.count)}</td>
          <td class="num">${fmtNum(g.mean, 1)}</td>
          <td class="num">${fmtNum(g.max, 1)}</td>
          <td class="num">${g.exceedPct.toFixed(1)}%</td>
          <td><span class="tier-badge ${tier.cls}">${escapeHtml(tier.short)}</span></td>
        </tr>`;
      })
      .join("");

    tbody.querySelectorAll("tr.clickable-row").forEach((tr) => {
      tr.addEventListener("click", () => {
        tbody.querySelectorAll("tr.clickable-row").forEach((r) => r.classList.remove("selected-row"));
        tr.classList.add("selected-row");
        const g = topRows[Number(tr.dataset.rowIdx)];
        if (!g) return;
        const matching = rows.filter((r) => r.job_title === g.job_title && r.activity === g.activity && r.naics_code === g.naics_code);
        const minDba = Math.min(...matching.map((r) => r.dba));
        const sectors = Array.from(new Set(matching.map((r) => r.nora_sector))).join(", ");
        const dominantNt = matching[0]?.noise_type || "C";
        const box = $("role-drilldown-card");
        if (!box) return;
        box.hidden = false;
        box.innerHTML = `
          <div class="role-drilldown-header">
            <div>
              <strong>Role Drill-Down: ${escapeHtml(g.job_title)}</strong> &mdash; ${escapeHtml(g.activity)}
              <div style="font-size:0.82rem;color:var(--slate-600);">NAICS <code>${escapeHtml(g.naics_code)}</code> &bull; Sector: ${escapeHtml(sectors)}</div>
            </div>
            <button type="button" id="btn-send-to-predictor" class="btn btn-primary btn-sm">Run in Predictive Estimator &rarr;</button>
          </div>
          <div class="role-drilldown-stats">
            <div class="result-stat-box"><span>Samples</span><strong>${fmtInt(g.count)}</strong></div>
            <div class="result-stat-box"><span>Min / Max dBA</span><strong>${fmtNum(minDba, 1)} / ${fmtNum(g.max, 1)}</strong></div>
            <div class="result-stat-box"><span>Mean dBA</span><strong>${fmtNum(g.mean, 1)} dBA</strong></div>
            <div class="result-stat-box"><span>&ge;85 dBA Rate</span><strong>${g.exceedPct.toFixed(1)}%</strong></div>
          </div>
        `;
        $("btn-send-to-predictor").onclick = () => {
          $("pred-naics").value = normalizeNaics(g.naics_code);
          $("pred-job").value = g.job_title;
          $("pred-activity").value = g.activity;
          if ($("pred-noise-type")) $("pred-noise-type").value = dominantNt;
          switchTab("predictor");
          runPredictionAndRender();
        };
      });
    });
  }

  /* -------------------- Tab 3: Predictive Noise Estimator & Decision Path -------------------- */

  function initPredictor(data) {
    const vocab = data.vocabularies;

    $("datalist-naics").innerHTML = (vocab.naics_codes || [])
      .map((v) => `<option value="${escapeHtml(v)}"></option>`)
      .join("");
    $("datalist-jobs").innerHTML = (vocab.job_titles || [])
      .map((v) => `<option value="${escapeHtml(v)}"></option>`)
      .join("");
    $("datalist-activities").innerHTML = (vocab.activities || [])
      .map((v) => `<option value="${escapeHtml(v)}"></option>`)
      .join("");

    const ntSelect = $("pred-noise-type");
    ntSelect.innerHTML = (vocab.noise_types || [])
      .map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`)
      .join("");

    const presets = vocab.presets || [];
    const presetContainer = $("preset-buttons");
    presetContainer.innerHTML = presets
      .map(
        (p, idx) =>
          `<button type="button" class="btn btn-preset ${idx === 0 ? "active" : ""}" data-preset-idx="${idx}">${escapeHtml(p.label)}</button>`
      )
      .join("");

    presetContainer.querySelectorAll(".btn-preset").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.presetIdx);
        applyPreset(idx);
      });
    });

    $("predictor-form").addEventListener("submit", (evt) => {
      evt.preventDefault();
      runPredictionAndRender();
    });

    $("pred-model").addEventListener("change", runPredictionAndRender);

    if (presets.length) {
      applyPreset(0);
    } else {
      runPredictionAndRender();
    }
  }

  function applyPreset(idx) {
    const presets = (state.data?.vocabularies?.presets) || [];
    const p = presets[idx];
    if (!p) return;

    state.selectedPresetIndex = idx;
    document.querySelectorAll("#preset-buttons .btn-preset").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.presetIdx) === idx);
    });

    $("pred-naics").value = normalizeNaics(p.naics_code);
    $("pred-job").value = p.job_title;
    $("pred-activity").value = p.activity;
    $("pred-noise-type").value = p.noise_type;
    runPredictionAndRender();
  }

  function encodeForBaseline(rawInputs, baselineEnc) {
    const unseen = baselineEnc.unseen_value ?? -1;
    const mapFeature = (col, val) => {
      const table = baselineEnc[col] || {};
      const hit = lookupExact(table, val);
      return {
        col,
        raw: hit.key,
        encoded: hit.matched ? hit.value : unseen,
        matched: hit.matched,
        method: "LabelEncoder",
      };
    };

    return [
      mapFeature("NAICS Code", rawInputs.naics),
      mapFeature("Job Title", rawInputs.job),
      mapFeature("Noise-generating activities", rawInputs.activity),
      mapFeature("Noise type (C/IMP/I)", rawInputs.noiseType),
    ];
  }

  function encodeForTargetLabel(rawInputs, targetEnc) {
    const unseen = targetEnc.unseen_value ?? -1;
    const globalMean = Number(targetEnc.global_mean_dba ?? 88.0);
    const labelMaps = targetEnc.label_maps || {};
    const targetMeans = targetEnc.target_means || {};

    const naicsHit = lookupExact(labelMaps["NAICS Code"] || {}, rawInputs.naics);
    const jobHit = lookupExact(targetMeans["Job Title"] || {}, rawInputs.job);
    const actHit = lookupExact(targetMeans["Noise-generating activities"] || {}, rawInputs.activity);
    const ntHit = lookupExact(labelMaps["Noise type (C/IMP/I)"] || {}, rawInputs.noiseType);

    return [
      {
        col: "NAICS Code",
        raw: naicsHit.key,
        encoded: naicsHit.matched ? naicsHit.value : unseen,
        matched: naicsHit.matched,
        method: "LabelMap",
      },
      {
        col: "Job Title",
        raw: jobHit.key,
        encoded: jobHit.matched ? jobHit.value : globalMean,
        matched: jobHit.matched,
        method: "TargetMean",
      },
      {
        col: "Noise-generating activities",
        raw: actHit.key,
        encoded: actHit.matched ? actHit.value : globalMean,
        matched: actHit.matched,
        method: "TargetMean",
      },
      {
        col: "Noise type (C/IMP/I)",
        raw: ntHit.key,
        encoded: ntHit.matched ? ntHit.value : unseen,
        matched: ntHit.matched,
        method: "LabelMap",
      },
    ];
  }

  function traverseTree(root, xVec) {
    const path = [];
    let node = root;
    let guard = 0;

    while (node && guard < 64) {
      guard += 1;
      const isLeaf = Boolean(node.is_leaf) || (!node.left && !node.right);
      if (isLeaf) {
        path.push({ node, isLeaf: true, direction: null, inputValue: null });
        break;
      }

      const fIdx = node.feature_index;
      const inputVal = Number(xVec[fIdx]);
      const thresh = Number(node.threshold);
      const goLeft = inputVal <= thresh;
      path.push({
        node,
        isLeaf: false,
        direction: goLeft ? "left" : "right",
        inputValue: inputVal,
      });
      node = goLeft ? node.left : node.right;
    }

    return path;
  }

  function runPredictionAndRender() {
    if (!state.data?.inference_bundle) return;
    const bundle = state.data.inference_bundle;
    const encoders = bundle.encoders;
    const trees = bundle.trees;

    const rawInputs = {
      naics: normalizeNaics($("pred-naics").value),
      job: normalizeJobTitle($("pred-job").value),
      activity: normalizeActivity($("pred-activity").value),
      noiseType: normalizeActivity($("pred-noise-type").value),
    };

    const selectedModel = $("pred-model").value;

    // 1. Companion or selected classifier inference
    const clsKey = selectedModel === "regression_forest" ? "enhanced_depth5" : selectedModel;
    const clsEncodedItems =
      clsKey === "baseline_depth7"
        ? encodeForBaseline(rawInputs, encoders.baseline_label)
        : encodeForTargetLabel(rawInputs, encoders.target_label);
    const clsVec = clsEncodedItems.map((e) => e.encoded);
    const clsPath = traverseTree(trees[clsKey], clsVec);
    const clsLeaf = clsPath[clsPath.length - 1]?.node;

    // 2. Continuous RF inference (50 trees) + companion single regression tree
    const regEncodedItems = encodeForTargetLabel(rawInputs, encoders.target_label);
    const regVec = regEncodedItems.map((e) => e.encoded);
    const forest = trees.regression_forest || [];

    const treePredictions = [];
    const splitFeatureCounts = new Map(FEATURE_NAMES.map((f) => [f, 0]));

    forest.forEach((treeRoot) => {
      const tPath = traverseTree(treeRoot, regVec);
      tPath.forEach((step) => {
        if (!step.isLeaf && step.node.feature_name) {
          splitFeatureCounts.set(
            step.node.feature_name,
            (splitFeatureCounts.get(step.node.feature_name) || 0) + 1
          );
        }
      });
      const leaf = tPath[tPath.length - 1]?.node;
      if (leaf && Number.isFinite(Number(leaf.value_dba))) {
        treePredictions.push(Number(leaf.value_dba));
      }
    });

    const sortedPreds = [...treePredictions].sort((a, b) => a - b);
    const rfMean = sortedPreds.length
      ? sortedPreds.reduce((a, b) => a + b, 0) / sortedPreds.length
      : 0;
    const rfStd = sortedPreds.length
      ? Math.sqrt(sortedPreds.reduce((a, v) => a + (v - rfMean) ** 2, 0) / sortedPreds.length)
      : 0;
    const rfStats = {
      nTrees: sortedPreds.length,
      min: sortedPreds[0] ?? 0,
      q1: quantileSorted(sortedPreds, 0.25),
      median: quantileSorted(sortedPreds, 0.5),
      mean: rfMean,
      q3: quantileSorted(sortedPreds, 0.75),
      max: sortedPreds[sortedPreds.length - 1] ?? 0,
      std: rfStd,
      iqr: quantileSorted(sortedPreds, 0.75) - quantileSorted(sortedPreds, 0.25),
    };

    renderClassificationResult(clsKey, clsLeaf, selectedModel === "regression_forest");
    renderRegressionResult(rfStats);

    if (selectedModel === "regression_forest") {
      const regTreePath = traverseTree(trees.regression_tree_depth6, regVec);
      renderDecisionPath("regression_tree_depth6", regEncodedItems, regTreePath, "regressor", rfStats, splitFeatureCounts);
    } else {
      renderDecisionPath(clsKey, clsEncodedItems, clsPath, "classifier", null, null);
    }
  }

  function renderClassificationResult(clsKey, leaf, isCompanion) {
    $("cls-model-tag").textContent = isCompanion ? `${clsKey} (companion)` : clsKey;
    if (!leaf) {
      $("classification-output").textContent = "Unable to evaluate classifier tree.";
      return;
    }

    const probNotSafe = Number(leaf.prob_not_safe ?? 0);
    const probSafe = 1 - probNotSafe;
    const isNotSafe = leaf.prediction === "Not Safe" || probNotSafe >= 0.5;
    const badgeCls = isNotSafe ? "danger" : "safe";
    const badgeText = isNotSafe ? "Not Safe (≥85 dBA)" : "Safe (<85 dBA)";
    const raw = leaf.raw_counts || [0, 0];
    const weighted = leaf.weighted_counts || [0, 0];

    $("classification-output").innerHTML = `
      <div class="result-headline">
        <span class="tier-badge ${badgeCls}">${escapeHtml(badgeText)}</span>
        <span class="result-big-value">${fmtPct(isNotSafe ? probNotSafe : probSafe, 1)}</span>
      </div>
      <div class="field-hint">
        Weighted leaf confidence (${isCompanion ? "companion classifier alongside RF" : "active classifier"}).
      </div>
      <div class="result-subgrid">
        <div class="result-stat-box">
          <span>P(Not Safe &ge;85)</span>
          <strong>${fmtPct(probNotSafe, 1)}</strong>
        </div>
        <div class="result-stat-box">
          <span>P(Safe &lt;85)</span>
          <strong>${fmtPct(probSafe, 1)}</strong>
        </div>
        <div class="result-stat-box">
          <span>Raw Leaf Support</span>
          <strong>${fmtInt(raw[0])} Safe / ${fmtInt(raw[1])} Not Safe</strong>
        </div>
        <div class="result-stat-box">
          <span>Weighted Support</span>
          <strong>${fmtNum(weighted[0], 1)} / ${fmtNum(weighted[1], 1)}</strong>
        </div>
      </div>
    `;
  }

  function renderRegressionResult(rf) {
    const tier = classifyTier(rf.mean);
    const out = $("regression-output");
    out.innerHTML = `
      <div class="result-headline">
        <span class="result-big-value">${fmtNum(rf.mean, 1)} dBA</span>
        <span class="tier-badge ${tier.cls}">${escapeHtml(tier.label)}</span>
      </div>
      <div class="field-hint">
        Ensemble mean across ${fmtInt(rf.nTrees)} bootstrap CART trees &bull; SD &plusmn;${fmtNum(rf.std, 2)} dBA (IQR ${fmtNum(rf.iqr, 2)})
      </div>
      <div id="rf-range-svg" class="chart-container" style="margin-top:10px;"></div>
      <div class="result-subgrid">
        <div class="result-stat-box">
          <span>RF Median / IQR</span>
          <strong>${fmtNum(rf.median, 1)} dBA [${fmtNum(rf.q1, 1)}&ndash;${fmtNum(rf.q3, 1)}]</strong>
        </div>
        <div class="result-stat-box">
          <span>RF Tree Min / Max</span>
          <strong>${fmtNum(rf.min, 1)} &ndash; ${fmtNum(rf.max, 1)} dBA</strong>
        </div>
      </div>
    `;

    // Compact SVG Gauge
    const W = 380;
    const H = 64;
    const padL = 18;
    const padR = 18;
    const minDba = 55;
    const maxDba = 115;
    const xScale = (v) => padL + ((Math.max(minDba, Math.min(maxDba, v)) - minDba) / (maxDba - minDba)) * (W - padL - padR);

    const svg = createSvgRoot(W, H, "Predicted dBA range relative to NIOSH REL and OSHA PEL");
    // Background compliance bands
    svg.appendChild(svgEl("rect", { x: xScale(55), y: 20, width: xScale(85) - xScale(55), height: 12, fill: "#dcfce7", rx: 2 }));
    svg.appendChild(svgEl("rect", { x: xScale(85), y: 20, width: xScale(90) - xScale(85), height: 12, fill: "#fef3c7" }));
    svg.appendChild(svgEl("rect", { x: xScale(90), y: 20, width: xScale(115) - xScale(90), height: 12, fill: "#fee2e2", rx: 2 }));

    // Min-Max whisker
    svg.appendChild(svgEl("line", { x1: xScale(rf.min), y1: 26, x2: xScale(rf.max), y2: 26, stroke: "#475569", "stroke-width": 2 }));
    // IQR box
    svg.appendChild(svgEl("rect", { x: xScale(rf.q1), y: 21, width: Math.max(3, xScale(rf.q3) - xScale(rf.q1)), height: 10, fill: "#0d7377", opacity: 0.75, rx: 2 }));
    // Mean marker
    svg.appendChild(svgEl("circle", { cx: xScale(rf.mean), cy: 26, r: 5.5, fill: "#0f2942", stroke: "#ffffff", "stroke-width": 1.5 }));

    // Threshold ticks
    [
      { val: 85, label: "85 REL", color: "#b45309" },
      { val: 90, label: "90 PEL", color: "#b91c1c" },
    ].forEach((t) => {
      const x = xScale(t.val);
      svg.appendChild(svgEl("line", { x1: x, y1: 14, x2: x, y2: 38, stroke: t.color, "stroke-width": 1.5, "stroke-dasharray": "3 2" }));
      svg.appendChild(svgEl("text", { x, y: 52, "text-anchor": "middle", fill: t.color, "font-size": 10, "font-weight": 700 }, t.label));
    });

    $("rf-range-svg").appendChild(svg);
  }

  function renderDecisionPath(modelName, encodedItems, path, mode, rfStats, splitFeatureCounts) {
    $("path-model-tag").textContent =
      mode === "regressor"
        ? `Companion Single Tree (${modelName}) + 50-Tree RF Spread`
        : `${modelName} (${path.length} nodes)`;

    $("encoded-vector-strip").innerHTML = encodedItems
      .map((item) => {
        const valText = item.method === "TargetMean" ? fmtNum(item.encoded, 2) : fmtInt(item.encoded);
        const statusText = item.matched ? "matched" : item.method === "TargetMean" ? "global mean fallback" : "unseen (-1)";
        return `
        <div class="encoded-chip">
          <strong>${escapeHtml(item.col)}:</strong>
          <code>${escapeHtml(valText)}</code>
          <span>(${escapeHtml(statusText)})</span>
        </div>`;
      })
      .join("");

    const pathHtml = path
      .map((step, idx) => {
        const n = step.node;
        if (step.isLeaf) {
          if (mode === "regressor") {
            const tier = classifyTier(n.value_dba);
            return `
            <div class="path-step path-leaf">
              <div class="path-step-head">
                <span>Step ${idx + 1}: Leaf Prediction (Node #${fmtInt(n.id)})</span>
                <span class="tier-badge ${tier.cls}">${fmtNum(n.value_dba, 2)} dBA (${escapeHtml(tier.short)})</span>
              </div>
              <div class="path-meta">
                Training leaf support: <strong>${fmtInt(n.samples)}</strong> samples &bull; Companion CART Depth 6 predicted TWA.
              </div>
            </div>`;
          }

          const raw = n.raw_counts || [0, 0];
          const w = n.weighted_counts || [0, 0];
          const isNotSafe = n.prediction === "Not Safe" || n.prob_not_safe >= 0.5;
          return `
          <div class="path-step path-leaf">
            <div class="path-step-head">
              <span>Step ${idx + 1}: Leaf Decision (Node #${fmtInt(n.id)})</span>
              <span class="tier-badge ${isNotSafe ? "danger" : "safe"}">${escapeHtml(n.prediction)} (${fmtPct(n.prob_not_safe, 1)} Not Safe)</span>
            </div>
            <div class="path-meta">
              Raw leaf counts: <strong>${fmtInt(raw[0])} Safe</strong>, <strong>${fmtInt(raw[1])} Not Safe</strong> &bull;
              Balanced weighted counts: <strong>${fmtNum(w[0], 1)}</strong> vs <strong>${fmtNum(w[1], 1)}</strong>.
            </div>
          </div>`;
        }

        const op = step.direction === "left" ? "<=" : ">";
        const branchLabel = step.direction === "left" ? "Left Branch (True)" : "Right Branch (False)";
        const supportMeta =
          mode === "regressor"
            ? `Node samples: <strong>${fmtInt(n.samples)}</strong> &bull; Node mean: <strong>${fmtNum(n.value_dba, 2)} dBA</strong>`
            : `Raw counts: <strong>${fmtInt((n.raw_counts || [0, 0])[0])} Safe / ${fmtInt((n.raw_counts || [0, 0])[1])} Not Safe</strong> &bull; Node P(Not Safe): <strong>${fmtPct(n.prob_not_safe, 1)}</strong>`;

        return `
        <div class="path-step">
          <div class="path-step-head">
            <span>Step ${idx + 1}: Split on ${escapeHtml(n.feature_name)} (Node #${fmtInt(n.id)})</span>
            <span>${escapeHtml(branchLabel)}</span>
          </div>
          <div class="path-rule">
            x[${escapeHtml(n.feature_name)}] = ${fmtNum(step.inputValue, 3)} ${op} ${fmtNum(n.threshold, 3)}
          </div>
          <div class="path-meta">${supportMeta}</div>
        </div>`;
      })
      .join("");

    let rfExtraHtml = "";
    if (mode === "regressor" && rfStats && splitFeatureCounts) {
      const totalSplits = Array.from(splitFeatureCounts.values()).reduce((a, b) => a + b, 0) || 1;
      const sortedFeats = Array.from(splitFeatureCounts.entries()).sort((a, b) => b[1] - a[1]);

      rfExtraHtml = `
      <div class="rf-summary-panel">
        <h4>50-Tree Random Forest Spread &amp; Traversed Split Contributions</h4>
        <div class="rf-quantiles-grid">
          <div class="result-stat-box"><span>Min</span><strong>${fmtNum(rfStats.min, 1)} dBA</strong></div>
          <div class="result-stat-box"><span>Q1 (25%)</span><strong>${fmtNum(rfStats.q1, 1)} dBA</strong></div>
          <div class="result-stat-box"><span>Median</span><strong>${fmtNum(rfStats.median, 1)} dBA</strong></div>
          <div class="result-stat-box"><span>Mean</span><strong>${fmtNum(rfStats.mean, 1)} dBA</strong></div>
          <div class="result-stat-box"><span>Q3 (75%)</span><strong>${fmtNum(rfStats.q3, 1)} dBA</strong></div>
          <div class="result-stat-box"><span>Max</span><strong>${fmtNum(rfStats.max, 1)} dBA</strong></div>
        </div>
        <div class="rf-feature-bars">
          ${sortedFeats
            .map(([fname, cnt]) => {
              const pct = (cnt / totalSplits) * 100;
              return `
              <div class="rf-feat-row">
                <span>${escapeHtml(fname)}</span>
                <div class="rf-feat-track"><div class="rf-feat-fill" style="width:${pct.toFixed(1)}%"></div></div>
                <span style="text-align:right;font-weight:600;">${pct.toFixed(0)}%</span>
              </div>`;
            })
            .join("")}
        </div>
      </div>`;
    }

    $("decision-path-output").innerHTML = pathHtml + rfExtraHtml;
  }

  /* -------------------- Tab 4: Model Validation & Explainability -------------------- */

  function renderValidation(data) {
    const sweep = data.models?.depth_sweep || [];
    renderDepthSweepChart(sweep);
    renderDepthSweepTable(sweep);
    renderChiSquareChart(data.chi_square);
    renderRocComparison(data.models);
    renderConfusionMatrices(data.models);
    renderRegressionValidation(data.models?.regression);
  }

  function renderDepthSweepTable(sweep) {
    const wrap = $("depth-sweep-table-wrap");
    if (!wrap || !sweep.length) return;
    wrap.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Depth</th>
            <th class="num">Train Acc</th>
            <th class="num">Test Acc</th>
            <th class="num">Not Safe Recall</th>
            <th class="num">Safe Specificity</th>
            <th class="num">ROC AUC</th>
          </tr>
        </thead>
        <tbody>
          ${sweep.map((d) => `
            <tr>
              <td><strong>${d.depth}</strong>${d.depth >= 3 && d.depth <= 7 ? ' <span class="badge badge-teal">Optimal</span>' : ""}</td>
              <td class="num">${fmtPct(d.train_acc, 2)}</td>
              <td class="num">${fmtPct(d.test_acc, 2)}</td>
              <td class="num">${fmtPct(d.recall_not_safe, 2)}</td>
              <td class="num">${fmtPct(d.specificity_safe, 2)}</td>
              <td class="num">${fmtNum(d.roc_auc, 4)}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
  }

  function renderDepthSweepChart(sweep) {
    const container = $("validation-depth-sweep");
    container.innerHTML = "";
    if (!sweep.length) {
      container.textContent = "Depth sweep metrics unavailable.";
      return;
    }

    const W = 680;
    const H = 320;
    const margin = { top: 28, right: 24, bottom: 44, left: 50 };
    const plotW = W - margin.left - margin.right;
    const plotH = H - margin.top - margin.bottom;

    const minY = 55;
    const maxY = 102;
    const minX = 1;
    const maxX = Math.max(...sweep.map((d) => d.depth), 15);

    const xScale = (d) => margin.left + ((d - minX) / (maxX - minX)) * plotW;
    const yScale = (pct) => margin.top + plotH - ((pct - minY) / (maxY - minY)) * plotH;

    const svg = createSvgRoot(W, H, "Target-encoded tree depth sweep from depth 1 to 15");

    // Optimal zone shading (Depth 3-7)
    svg.appendChild(
      svgEl("rect", {
        x: xScale(3),
        y: margin.top,
        width: xScale(7) - xScale(3),
        height: plotH,
        fill: "#e6f4f4",
        opacity: 0.75,
      })
    );
    svg.appendChild(
      svgEl("text", { x: xScale(5), y: margin.top + 14, "text-anchor": "middle", fill: "#0d7377", "font-size": 10.5, "font-weight": 700 }, "Optimal Zone (3–7)")
    );

    // Y gridlines
    [60, 70, 80, 85, 90, 100].forEach((tick) => {
      const y = yScale(tick);
      svg.appendChild(svgEl("line", { x1: margin.left, y1: y, x2: W - margin.right, y2: y, stroke: tick === 85 ? "#d97706" : "#e2e8f0", "stroke-dasharray": tick === 85 ? "4 3" : null }));
      svg.appendChild(svgEl("text", { x: margin.left - 8, y: y + 4, "text-anchor": "end", fill: tick === 85 ? "#b45309" : "#64748b", "font-size": 10.5 }, `${tick}%`));
    });

    // Series definitions
    const series = [
      { key: "train_acc", label: "Train Acc", color: "#94a3b8", dash: "4 3" },
      { key: "test_acc", label: "Test Acc", color: "#0f2942", dash: null },
      { key: "recall_not_safe", label: "Recall (Not Safe)", color: "#0d7377", dash: null },
      { key: "roc_auc", label: "ROC AUC (%)", color: "#d97706", dash: null },
    ];

    series.forEach((s) => {
      const pts = sweep.map((d) => `${xScale(d.depth).toFixed(1)},${yScale(d[s.key] * 100).toFixed(1)}`).join(" ");
      svg.appendChild(
        svgEl("polyline", {
          fill: "none",
          stroke: s.color,
          "stroke-width": 2.3,
          "stroke-dasharray": s.dash,
          points: pts,
        })
      );
    });

    // Interactive points per depth
    sweep.forEach((d) => {
      const cx = xScale(d.depth);
      const cy = yScale(d.test_acc * 100);
      svg.appendChild(svgEl("text", { x: cx, y: margin.top + plotH + 17, "text-anchor": "middle", fill: "#475569", "font-size": 10.5 }, d.depth));

      const hit = svgEl("circle", { cx, cy, r: 6, fill: "#0f2942", stroke: "#ffffff", "stroke-width": 1.5 });
      bindTooltip(hit, () => `
        <strong>Tree Depth ${d.depth}</strong><br>
        Train Acc: <strong>${fmtPct(d.train_acc, 2)}</strong><br>
        Test Acc: <strong>${fmtPct(d.test_acc, 2)}</strong><br>
        Recall (Not Safe): <strong>${fmtPct(d.recall_not_safe, 2)}</strong><br>
        Specificity (Safe): <strong>${fmtPct(d.specificity_safe, 2)}</strong><br>
        ROC AUC: <strong>${fmtNum(d.roc_auc, 4)}</strong>
      `);
      svg.appendChild(hit);
    });

    // Legend top-left
    series.forEach((s, idx) => {
      const lx = margin.left + 8 + idx * 138;
      svg.appendChild(svgEl("line", { x1: lx, y1: 12, x2: lx + 16, y2: 12, stroke: s.color, "stroke-width": 2.5, "stroke-dasharray": s.dash }));
      svg.appendChild(svgEl("text", { x: lx + 20, y: 16, fill: "#334155", "font-size": 10.5, "font-weight": 600 }, s.label));
    });

    svg.appendChild(svgEl("line", { x1: margin.left, y1: margin.top + plotH, x2: W - margin.right, y2: margin.top + plotH, stroke: "#334155" }));
    svg.appendChild(svgEl("line", { x1: margin.left, y1: margin.top, x2: margin.left, y2: margin.top + plotH, stroke: "#334155" }));
    svg.appendChild(svgEl("text", { x: margin.left + plotW / 2, y: H - 6, "text-anchor": "middle", fill: "#334155", "font-size": 11.5, "font-weight": 600 }, "Maximum Tree Depth (max_depth)"));

    container.appendChild(svg);
  }

  function renderChiSquareChart(chi) {
    const container = $("validation-chi-square");
    container.innerHTML = "";
    const features = [...(chi?.features || [])].sort((a, b) => b.chi2 - a.chi2);
    if (!features.length) return;

    const W = 500;
    const H = 215;
    const margin = { top: 14, right: 86, bottom: 26, left: 175 };
    const plotW = W - margin.left - margin.right;
    const maxChi = Math.max(...features.map((f) => f.chi2), 1);

    const svg = createSvgRoot(W, H, "Chi-Square feature importance ranking");
    features.forEach((f, idx) => {
      const y = margin.top + idx * 34;
      const bw = Math.max(4, (f.chi2 / maxChi) * plotW);
      const isDropped = f.feature.toLowerCase().includes("nora");
      const color = isDropped ? "#94a3b8" : "#0d7377";

      const shortName = f.feature.length > 24 ? `${f.feature.slice(0, 22)}…` : f.feature;
      svg.appendChild(svgEl("text", { x: margin.left - 8, y: y + 14, "text-anchor": "end", fill: isDropped ? "#64748b" : "#0f2942", "font-size": 11, "font-weight": 600 }, shortName));

      const rect = svgEl("rect", { x: margin.left, y, width: bw, height: 20, fill: color, rx: 3 });
      bindTooltip(rect, () => `
        <strong>${escapeHtml(f.feature)}</strong>${isDropped ? " (Excluded: Collinear)" : ""}<br>
        &chi;&sup2;: <strong>${fmtNum(f.chi2, 2)}</strong> (dof=${fmtInt(f.dof)})<br>
        p-value: <strong>${fmtPValue(f.p_value)}</strong><br>
        Cardinality: <strong>${fmtInt(f.unique_count)}</strong> unique
      `);
      svg.appendChild(rect);

      svg.appendChild(svgEl("text", { x: margin.left + bw + 6, y: y + 14, fill: "#334155", "font-size": 10.5, "font-weight": 600 }, `${fmtNum(f.chi2, 1)}${isDropped ? " (drop)" : ""}`));
    });

    container.appendChild(svg);

    const col = chi.collinearity_nora_vs_naics;
    if (col) {
      $("collinearity-callout").innerHTML = `
        <strong>Collinearity Evidence (NORA Sector vs. NAICS Code):</strong>
        &chi;&sup2; = <code>${fmtNum(col.chi2, 2)}</code> (dof = ${fmtInt(col.dof)}, p = <code>${fmtPValue(col.p_value)}</code>).
        Because broad NORA sectors map deterministically onto granular NAICS codes, dropping
        <code>NORA Sector</code> removes structural redundancy while retaining higher-chi-square <code>NAICS Code</code>.
      `;
    }
  }

  function renderRocComparison(models) {
    const container = $("validation-roc-chart");
    container.innerHTML = "";
    const curves = [
      { key: "baseline_depth7", label: "Baseline Label (Depth 7)", color: "#64748b", dash: "5 4" },
      { key: "enhanced_depth5", label: "Target+Label (Depth 5)", color: "#0d7377", dash: null },
      { key: "enhanced_depth7", label: "Target+Label (Depth 7)", color: "#0f2942", dash: null },
    ];

    const W = 560;
    const H = 310;
    const margin = { top: 24, right: 24, bottom: 44, left: 52 };
    const plotW = W - margin.left - margin.right;
    const plotH = H - margin.top - margin.bottom;

    const xScale = (v) => margin.left + v * plotW;
    const yScale = (v) => margin.top + plotH - v * plotH;

    const svg = createSvgRoot(W, H, "ROC curve comparison between baseline and target-encoded models");

    // Gridlines
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      svg.appendChild(svgEl("line", { x1: margin.left, y1: yScale(t), x2: W - margin.right, y2: yScale(t), stroke: "#e2e8f0" }));
      svg.appendChild(svgEl("line", { x1: xScale(t), y1: margin.top, x2: xScale(t), y2: margin.top + plotH, stroke: "#e2e8f0" }));
      svg.appendChild(svgEl("text", { x: margin.left - 8, y: yScale(t) + 4, "text-anchor": "end", fill: "#64748b", "font-size": 10.5 }, t.toFixed(2)));
      svg.appendChild(svgEl("text", { x: xScale(t), y: margin.top + plotH + 17, "text-anchor": "middle", fill: "#64748b", "font-size": 10.5 }, t.toFixed(2)));
    });

    // Chance diagonal
    svg.appendChild(svgEl("line", { x1: xScale(0), y1: yScale(0), x2: xScale(1), y2: yScale(1), stroke: "#cbd5e1", "stroke-dasharray": "4 4", "stroke-width": 1.5 }));

    curves.forEach((c, idx) => {
      const m = models?.[c.key];
      const fpr = m?.roc_curve?.fpr || [];
      const tpr = m?.roc_curve?.tpr || [];
      if (!fpr.length) return;

      const pts = fpr.map((x, i) => `${xScale(x).toFixed(1)},${yScale(tpr[i]).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polyline", { fill: "none", stroke: c.color, "stroke-width": 2.4, "stroke-dasharray": c.dash, points: pts }));

      // Legend box bottom-right
      const ly = margin.top + plotH - 58 + idx * 18;
      const lx = margin.left + plotW - 215;
      svg.appendChild(svgEl("line", { x1: lx, y1: ly, x2: lx + 18, y2: ly, stroke: c.color, "stroke-width": 2.4, "stroke-dasharray": c.dash }));
      svg.appendChild(svgEl("text", { x: lx + 24, y: ly + 4, fill: "#1e293b", "font-size": 10.5, "font-weight": 600 }, `${c.label} (AUC ${fmtNum(m.roc_auc, 3)})`));
    });

    svg.appendChild(svgEl("line", { x1: margin.left, y1: margin.top + plotH, x2: W - margin.right, y2: margin.top + plotH, stroke: "#334155" }));
    svg.appendChild(svgEl("line", { x1: margin.left, y1: margin.top, x2: margin.left, y2: margin.top + plotH, stroke: "#334155" }));
    svg.appendChild(svgEl("text", { x: margin.left + plotW / 2, y: H - 6, "text-anchor": "middle", fill: "#334155", "font-size": 11.5, "font-weight": 600 }, "False Positive Rate (1 - Specificity)"));
    svg.appendChild(svgEl("text", { x: 14, y: margin.top + plotH / 2, transform: `rotate(-90 14 ${margin.top + plotH / 2})`, "text-anchor": "middle", fill: "#334155", "font-size": 11.5, "font-weight": 600 }, "True Positive Rate (Recall)"));

    container.appendChild(svg);
  }

  function renderConfusionMatrices(models) {
    const items = [
      { key: "baseline_depth7", title: "Baseline Label (Depth 7)" },
      { key: "enhanced_depth5", title: "Target+Label (Depth 5)" },
      { key: "enhanced_depth7", title: "Target+Label (Depth 7)" },
    ];

    $("validation-confusion-matrices").innerHTML = items
      .map((item) => {
        const m = models?.[item.key];
        if (!m || !m.confusion_matrix) return "";
        const cm = m.confusion_matrix;
        const tn = cm[0][0];
        const fp = cm[0][1];
        const fn = cm[1][0];
        const tp = cm[1][1];
        return `
        <div class="cm-card">
          <div class="cm-title">${escapeHtml(item.title)}</div>
          <table class="cm-table">
            <thead>
              <tr>
                <th>Actual \\ Pred</th>
                <th>Safe</th>
                <th>Not Safe</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>Safe</th>
                <td class="cm-cell-good">${fmtInt(tn)} (TN)</td>
                <td class="cm-cell-err">${fmtInt(fp)} (FP)</td>
              </tr>
              <tr>
                <th>Not Safe</th>
                <td class="cm-cell-err">${fmtInt(fn)} (FN)</td>
                <td class="cm-cell-good">${fmtInt(tp)} (TP)</td>
              </tr>
            </tbody>
          </table>
          <div class="cm-metrics-line">
            <span>Acc: <strong>${fmtPct(m.test_acc, 1)}</strong></span>
            <span>Recall: <strong>${fmtPct(m.recall_not_safe, 1)}</strong></span>
            <span>Spec: <strong>${fmtPct(m.specificity_safe, 1)}</strong></span>
            <span>AUC: <strong>${fmtNum(m.roc_auc, 3)}</strong></span>
          </div>
        </div>`;
      })
      .join("");
  }

  function renderRegressionValidation(reg) {
    if (!reg) return;
    const rf = reg.random_forest;
    const st = reg.single_tree_depth6;
    const bench = Number(reg.target_mae_benchmark ?? 4.0);

    $("reg-benchmark-tag").textContent = `Benchmark: MAE ≤ ${fmtNum(bench, 1)} dBA`;

    const cards = [
      {
        label: "Random Forest MAE",
        value: `${fmtNum(rf.mae, 2)} dBA`,
        sub: `RMSE ${fmtNum(rf.rmse, 2)} • R² ${fmtNum(rf.r2, 3)}`,
        accent: rf.meets_mae_benchmark ? "accent-safe" : "accent-warning",
      },
      {
        label: "RF 3-Tier & Exceedance",
        value: fmtPct(rf.tier_accuracy, 1),
        sub: `≥85 dBA Recall: ${fmtPct(rf.binary_exceedance_recall, 1)}`,
        accent: "accent-teal",
      },
      {
        label: "Single Tree (Depth 6) MAE",
        value: `${fmtNum(st.mae, 2)} dBA`,
        sub: `RMSE ${fmtNum(st.rmse, 2)} • R² ${fmtNum(st.r2, 3)}`,
        accent: "",
      },
      {
        label: "Benchmark Status",
        value: rf.meets_mae_benchmark ? "Meets ≤4.0 dBA" : `+${fmtNum(rf.mae - bench, 2)} dBA Gap`,
        sub: `Target MAE ≤ ${fmtNum(bench, 1)} dBA on test set`,
        accent: rf.meets_mae_benchmark ? "accent-safe" : "accent-warning",
      },
    ];

    $("regression-metrics-cards").innerHTML = cards
      .map(
        (c) => `
      <div class="kpi-card ${c.accent}">
        <div class="kpi-label">${escapeHtml(c.label)}</div>
        <div class="kpi-value">${escapeHtml(c.value)}</div>
        <div class="kpi-sub">${escapeHtml(c.sub)}</div>
      </div>`
      )
      .join("");

    $("regression-benchmark-note").innerHTML = rf.meets_mae_benchmark
      ? `<strong>Benchmark Evaluation:</strong> Achieved test MAE of <code>${fmtNum(rf.mae, 2)} dBA</code> satisfies the <code>&le; ${fmtNum(bench, 1)} dBA</code> target benchmark.`
      : `<strong>Benchmark Evaluation:</strong> With categorical-only job, activity, NAICS, and noise-type inputs (no physical SLM/distance covariates), the 50-tree RF achieves <code>MAE = ${fmtNum(rf.mae, 2)} dBA</code> (vs. <code>&le; ${fmtNum(bench, 1)} dBA</code> target), reflecting inherent within-role acoustic variance and supporting binary/3-tier triage alongside continuous estimates.`;

    // Scatter Plot
    const container = $("validation-reg-scatter");
    container.innerHTML = "";
    const pts = rf.sample_predictions || [];
    if (!pts.length) {
      container.textContent = "No regression scatter points available.";
      return;
    }

    const W = 540;
    const H = 310;
    const margin = { top: 20, right: 20, bottom: 44, left: 50 };
    const plotW = W - margin.left - margin.right;
    const plotH = H - margin.top - margin.bottom;

    const minV = 50;
    const maxV = 118;
    const xScale = (v) => margin.left + ((v - minV) / (maxV - minV)) * plotW;
    const yScale = (v) => margin.top + plotH - ((v - minV) / (maxV - minV)) * plotH;

    const svg = createSvgRoot(W, H, "Predicted vs Actual NIOSH REL dBA scatter plot");

    [60, 70, 80, 85, 90, 100, 110].forEach((t) => {
      svg.appendChild(svgEl("line", { x1: margin.left, y1: yScale(t), x2: W - margin.right, y2: yScale(t), stroke: t === 85 ? "#d97706" : t === 90 ? "#b91c1c" : "#e2e8f0", "stroke-dasharray": t === 85 || t === 90 ? "3 3" : null }));
      svg.appendChild(svgEl("line", { x1: xScale(t), y1: margin.top, x2: xScale(t), y2: margin.top + plotH, stroke: t === 85 ? "#d97706" : t === 90 ? "#b91c1c" : "#e2e8f0", "stroke-dasharray": t === 85 || t === 90 ? "3 3" : null }));
      if (t % 10 === 0) {
        svg.appendChild(svgEl("text", { x: margin.left - 8, y: yScale(t) + 4, "text-anchor": "end", fill: "#64748b", "font-size": 10.5 }, t));
        svg.appendChild(svgEl("text", { x: xScale(t), y: margin.top + plotH + 17, "text-anchor": "middle", fill: "#64748b", "font-size": 10.5 }, t));
      }
    });

    // Identity y = x line
    svg.appendChild(svgEl("line", { x1: xScale(minV), y1: yScale(minV), x2: xScale(maxV), y2: yScale(maxV), stroke: "#0f2942", "stroke-width": 1.6, "stroke-dasharray": "5 4" }));

    pts.forEach((p) => {
      const tier = classifyTier(p.actual);
      const circle = svgEl("circle", {
        cx: xScale(p.actual),
        cy: yScale(p.predicted),
        r: 3.8,
        fill: tier.color,
        opacity: 0.72,
      });
      bindTooltip(circle, () => `
        <strong>Actual: ${fmtNum(p.actual, 1)} dBA</strong> (${escapeHtml(p.tier || tier.short)})<br>
        Predicted: <strong>${fmtNum(p.predicted, 1)} dBA</strong><br>
        Error: <strong>${fmtNum(p.predicted - p.actual, 1)} dBA</strong>
      `);
      svg.appendChild(circle);
    });

    svg.appendChild(svgEl("line", { x1: margin.left, y1: margin.top + plotH, x2: W - margin.right, y2: margin.top + plotH, stroke: "#334155" }));
    svg.appendChild(svgEl("line", { x1: margin.left, y1: margin.top, x2: margin.left, y2: margin.top + plotH, stroke: "#334155" }));
    svg.appendChild(svgEl("text", { x: margin.left + plotW / 2, y: H - 6, "text-anchor": "middle", fill: "#334155", "font-size": 11.5, "font-weight": 600 }, "Actual Measured TWA (dBA)"));
    svg.appendChild(svgEl("text", { x: 14, y: margin.top + plotH / 2, transform: `rotate(-90 14 ${margin.top + plotH / 2})`, "text-anchor": "middle", fill: "#334155", "font-size": 11.5, "font-weight": 600 }, "Predicted TWA (dBA)"));

    container.appendChild(svg);
  }

  /* -------------------- Bootstrap -------------------- */

  async function init() {
    if (new URLSearchParams(window.location.search).get("embed") === "1") {
      document.documentElement.classList.add("embed-mode");
    }

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.querySelectorAll(".audience-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        const lens = pill.dataset.lens;
        document.querySelectorAll(".audience-pill").forEach((p) => p.classList.toggle("active", p.dataset.lens === lens));
        const hint = $("audience-hint-text");
        if (lens === "ohs") {
          if (hint) hint.textContent = "OHS Team Focus: Acoustic primer, compliance tiers, and sector/role risk drill-downs.";
          switchTab("overview");
        } else if (lens === "ds") {
          if (hint) hint.textContent = "Data Science Focus: CRISP-DM stack, Chi-Square pruning, depth sweep, and regression evals.";
          switchTab("validation");
        } else {
          if (hint) hint.textContent = "Click any chart bar, compliance tier, or table row to drill down.";
        }
      });
    });

    try {
      const resp = await fetch("data/dashboard_data.json", { cache: "no-store" });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} while fetching dashboard_data.json`);
      }
      const data = await resp.json();
      state.data = data;
      hideStatus();

      const pill = $("data-status-pill");
      if (pill) {
        pill.textContent = `${fmtInt(data.summary_stats?.count || 0)} Records • Ready`;
      }

      renderOverview(data);
      initExplorer(data);
      initPredictor(data);
      renderValidation(data);
    } catch (err) {
      const pill = $("data-status-pill");
      if (pill) pill.textContent = "Data Load Pending";
      showStatus(
        `Unable to load dashboard_data.json (${err && err.message ? err.message : "unknown error"}). Run scripts/run_pipeline.py and serve via HTTP (e.g. python -m noise_exposure.serve).`,
        true
      );
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
