/* Retrieval Lens dashboard. Reads data/index.json and data/<dataset>.json produced by
   `retrieval-lens report`. No build step: plain JavaScript + Plotly + KaTeX. */
(() => {
  "use strict";

  const state = { index: [], cache: {}, ds: null, data: null, selectedQuery: null };
  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const fmt = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x) ? "–" : Number(x).toFixed(d));
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const FAMILY_LABEL = { lexical: "Lexical", dense: "Dense", hybrid: "Hybrid (RRF)", rerank: "Cross-encoder rerank", finetuned: "Fine-tuned" };
  const familyColor = (f) => css(`--${f}`) || css("--accent");
  const PRETTY = {
    bm25: "BM25", minilm: "MiniLM-L6", "bge-small": "BGE-small", "granite-r2": "Granite-R2 small",
    "minilm-ft": "MiniLM-L6 fine-tuned",
  };
  const pretty = (m) => {
    if (PRETTY[m]) return PRETTY[m];
    const [kind, base] = m.split(":");
    if (kind === "hybrid") return `BM25 + ${PRETTY[base] || base} (RRF)`;
    if (kind === "rerank") return `${PRETTY[base] || base} → cross-encoder`;
    return m;
  };

  function layout(extra = {}) {
    const text = css("--text-2");
    const grid = css("--grid");
    const base = {
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "Inter, system-ui, sans-serif", size: 12.5, color: text },
      margin: { l: 60, r: 20, t: 36, b: 50 },
      xaxis: { gridcolor: grid, zerolinecolor: grid, linecolor: grid, automargin: true },
      yaxis: { gridcolor: grid, zerolinecolor: grid, linecolor: grid, automargin: true },
      hoverlabel: { bgcolor: css("--surface"), bordercolor: css("--border"), font: { color: css("--text") } },
      legend: { orientation: "h", y: -0.18 },
    };
    const out = { ...base, ...extra };
    out.xaxis = { ...base.xaxis, ...(extra.xaxis || {}) };
    out.yaxis = { ...base.yaxis, ...(extra.yaxis || {}) };
    return out;
  }
  const CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
  const plot = (id, traces, lay) => Plotly.react(id, traces, layout(lay), CONFIG);

  // ---------------------------------------------------------------- loading
  async function init() {
    state.index = await (await fetch("data/index.json")).json();
    const sel = $("dataset");
    sel.innerHTML = state.index.map((d) => `<option value="${d.dataset}">${d.dataset} · ${d.n_docs.toLocaleString()} docs · ${d.n_queries.toLocaleString()} queries</option>`).join("");
    sel.addEventListener("change", () => load(sel.value));
    $("theme").addEventListener("click", toggleTheme);
    document.querySelectorAll(".tex").forEach((el) => katex.render(el.dataset.tex, el, { displayMode: true, throwOnError: false }));
    setupTabs();
    setupBm25Curve();
    const wanted = new URLSearchParams(location.search).get("ds");
    const first = state.index.some((d) => d.dataset === wanted) ? wanted : state.index[0].dataset;
    sel.value = first;
    await load(first);
  }

  async function load(name) {
    if (!state.cache[name]) state.cache[name] = await (await fetch(`data/${name}.json`)).json();
    state.ds = name;
    state.data = state.cache[name];
    state.selectedQuery = null;
    renderAll();
  }

  function toggleTheme() {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    renderAll();
    renderBm25Curve();
  }

  function setupTabs() {
    const links = [...document.querySelectorAll("#tabs a")];
    const show = () => {
      const id = (location.hash || "#overview").slice(1);
      document.querySelectorAll("main .panel").forEach((p) => { p.hidden = p.id !== id; });
      links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${id}`));
      window.dispatchEvent(new Event("resize"));
    };
    window.addEventListener("hashchange", show);
    show();
  }

  function renderAll() {
    const fns = [renderOverview, renderTradeoff, renderSignificance, renderMismatch, renderExplorer, renderMap, renderGeometry, renderFinetune];
    for (const fn of fns) {
      try { fn(); } catch (err) { console.error(fn.name, err); }
    }
  }

  const rows = () => state.data.summary;
  const sorted = () => [...rows()].sort((a, b) => a["ndcg@10"].mean - b["ndcg@10"].mean);

  // ---------------------------------------------------------------- overview
  function renderOverview() {
    const r = sorted();
    const best = r[r.length - 1];
    const bm = rows().find((x) => x.method === "bm25");
    const bestDense = rows().filter((x) => x.family === "dense").sort((a, b) => b["ndcg@10"].mean - a["ndcg@10"].mean)[0];
    $("kpis").innerHTML = [
      [fmt(best["ndcg@10"].mean), `Best nDCG@10 · ${pretty(best.method)}`],
      [fmt(bm["ndcg@10"].mean), "BM25 nDCG@10"],
      [bestDense ? fmt(bestDense["ndcg@10"].mean) : "–", `Best single dense model · ${bestDense ? pretty(bestDense.method) : ""}`],
      [`${state.data.n_queries.toLocaleString()}`, `Test queries · ${state.data.n_docs.toLocaleString()} documents`],
    ].map(([v, l]) => `<div class="kpi"><div class="v">${v}</div><div class="l">${esc(l)}</div></div>`).join("");

    const families = [...new Set(r.map((x) => x.family))];
    const traces = families.map((f) => {
      const sub = r.filter((x) => x.family === f);
      return {
        type: "scatter", mode: "markers", name: FAMILY_LABEL[f] || f,
        x: sub.map((x) => x["ndcg@10"].mean), y: sub.map((x) => pretty(x.method)),
        error_x: { type: "data", symmetric: false, array: sub.map((x) => x["ndcg@10"].hi - x["ndcg@10"].mean), arrayminus: sub.map((x) => x["ndcg@10"].mean - x["ndcg@10"].lo), color: familyColor(f), thickness: 2, width: 4 },
        marker: { color: familyColor(f), size: 11, line: { color: css("--surface"), width: 2 } },
        hovertemplate: "<b>%{y}</b><br>nDCG@10 %{x:.3f}<extra></extra>",
      };
    });
    plot("leader", traces, {
      xaxis: { title: "nDCG@10 (95% CI)" },
      yaxis: { categoryorder: "array", categoryarray: r.map((x) => pretty(x.method)) },
      margin: { l: 230, r: 20, t: 20, b: 70 },
    });

    const head = "<tr><th>Method</th><th>nDCG@10</th><th>95% CI</th><th>Recall@100</th><th>MRR@10</th><th>Hit@10</th><th>p50 ms</th><th>p95 ms</th><th>Index s</th><th>Index MB</th></tr>";
    const body = [...r].reverse().map((x) => `<tr><td><span class="swatch" style="background:${familyColor(x.family)}"></span>${esc(pretty(x.method))}</td><td>${fmt(x["ndcg@10"].mean)}</td><td>${fmt(x["ndcg@10"].lo)}–${fmt(x["ndcg@10"].hi)}</td><td>${fmt(x["recall@100"].mean)}</td><td>${fmt(x["mrr@10"].mean)}</td><td>${fmt(x["hit@10"].mean)}</td><td>${fmt(x.latency_ms?.p50, 1)}</td><td>${fmt(x.latency_ms?.p95, 1)}</td><td>${fmt(x.index_seconds, 1)}</td><td>${fmt(x.index_mb, 1)}</td></tr>`).join("");
    $("leader-table").innerHTML = `<table>${head}${body}</table><p class="note">Hybrid rows have no latency of their own: they cost one BM25 plus one dense search, then a cheap fusion.</p>`;
  }

  // ---------------------------------------------------------------- trade-off
  function renderTradeoff() {
    const pts = rows().filter((x) => x.latency_ms && x.latency_ms.p50);
    const families = [...new Set(pts.map((x) => x.family))];
    // Alternate label positions along the latency axis so neighbouring labels do not collide.
    const labelPos = {};
    [...pts].sort((a, b) => a.latency_ms.p50 - b.latency_ms.p50)
      .forEach((p, i) => { labelPos[p.method] = ["top center", "bottom center", "middle right", "middle left"][i % 4]; });
    const traces = families.map((f) => {
      const sub = pts.filter((x) => x.family === f);
      return {
        type: "scatter", mode: "markers+text", name: FAMILY_LABEL[f] || f,
        x: sub.map((x) => x.latency_ms.p50), y: sub.map((x) => x["ndcg@10"].mean),
        text: sub.map((x) => pretty(x.method)), textposition: sub.map((x) => labelPos[x.method]), textfont: { color: css("--text-2"), size: 11 },
        marker: { color: familyColor(f), size: 12, line: { color: css("--surface"), width: 2 } },
        customdata: sub.map((x) => [x.latency_ms.p95, x["recall@100"].mean]),
        hovertemplate: "<b>%{text}</b><br>p50 %{x:.1f} ms · p95 %{customdata[0]:.1f} ms<br>nDCG@10 %{y:.3f}<br>Recall@100 %{customdata[1]:.3f}<extra></extra>",
      };
    });
    const byLat = [...pts].sort((a, b) => a.latency_ms.p50 - b.latency_ms.p50);
    const front = [];
    let bestY = -1;
    for (const p of byLat) if (p["ndcg@10"].mean > bestY) { front.push(p); bestY = p["ndcg@10"].mean; }
    traces.push({ type: "scatter", mode: "lines", name: "Pareto frontier", x: front.map((p) => p.latency_ms.p50), y: front.map((p) => p["ndcg@10"].mean), line: { color: css("--muted"), dash: "dot", width: 2, shape: "hv" }, hoverinfo: "skip" });
    plot("pareto", traces, { xaxis: { title: "Median latency per query, ms (log scale)", type: "log" }, yaxis: { title: "nDCG@10" } });

    const idx = rows().filter((x) => x.index_seconds);
    plot("index-cost", [{
      type: "bar", orientation: "h", x: idx.map((x) => x.index_seconds), y: idx.map((x) => pretty(x.method)),
      marker: { color: idx.map((x) => familyColor(x.family)) },
      customdata: idx.map((x) => x.index_mb),
      hovertemplate: "<b>%{y}</b><br>%{x:.1f} s to index<br>%{customdata:.1f} MB index<extra></extra>",
    }], { title: { text: "One-off indexing cost (seconds, whole corpus)", font: { size: 13 } }, xaxis: { title: "seconds" }, margin: { l: 160, r: 20, t: 40, b: 40 }, showlegend: false });
  }

  // ---------------------------------------------------------------- significance
  function renderSignificance() {
    const names = sorted().reverse().map((x) => x.method);
    const lookup = {};
    for (const s of state.data.significance) {
      lookup[`${s.a}|${s.b}`] = { diff: s.diff, p: s.p_holm };
      lookup[`${s.b}|${s.a}`] = { diff: -s.diff, p: s.p_holm };
    }
    const z = names.map((a) => names.map((b) => (a === b ? null : lookup[`${a}|${b}`]?.diff ?? null)));
    const text = names.map((a) => names.map((b) => {
      if (a === b) return "";
      const c = lookup[`${a}|${b}`];
      return c ? `${c.diff >= 0 ? "+" : ""}${c.diff.toFixed(3)}${c.p < 0.05 ? " ●" : ""}` : "";
    }));
    const hover = names.map((a) => names.map((b) => {
      const c = lookup[`${a}|${b}`];
      return c ? `${pretty(a)} − ${pretty(b)}<br>Δ nDCG@10 = ${c.diff.toFixed(4)}<br>Holm-adjusted p = ${c.p.toFixed(4)}` : "";
    }));
    const m = Math.max(0.01, ...z.flat().filter((v) => v !== null).map(Math.abs));
    const labels = names.map(pretty);
    plot("sig", [{
      type: "heatmap", z, x: labels, y: labels, text, texttemplate: "%{text}", hovertext: hover, hoverinfo: "text",
      zmin: -m, zmax: m, xgap: 2, ygap: 2,
      colorscale: [[0, "#1c5cab"], [0.5, css("--surface") || "#fcfcfb"], [1, "#c2410c"]],
      colorbar: { title: { text: "Δ nDCG@10<br>(row − col)", side: "right" }, thickness: 12 },
    }], { margin: { l: 230, r: 20, t: 20, b: 200 }, xaxis: { tickangle: -40, gridcolor: "rgba(0,0,0,0)" }, yaxis: { autorange: "reversed", gridcolor: "rgba(0,0,0,0)" } });
  }

  // ---------------------------------------------------------------- vocabulary mismatch
  function renderMismatch() {
    const f = state.data.failure;
    if (!f || !f.overlap_bins) return;
    const bd = f.best_dense;
    const show = ["bm25", bd, `hybrid:${bd}`, ...rows().filter((x) => x.family === "rerank").map((x) => x.method)].filter((m) => rows().some((x) => x.method === m));
    const bins = f.overlap_bins.bins;
    const xs = bins.map((b) => `${Math.round(b.lo * 100)}–${Math.round(b.hi * 100)}%<br>(n=${b.n})`);
    const traces = show.map((m) => {
      const fam = rows().find((x) => x.method === m).family;
      return { type: "scatter", mode: "lines+markers", name: pretty(m), x: xs, y: bins.map((b) => b.means[m]), line: { color: familyColor(fam), width: 2 }, marker: { size: 8, color: familyColor(fam), line: { color: css("--surface"), width: 2 } }, hovertemplate: `<b>${esc(pretty(m))}</b><br>overlap %{x}<br>mean nDCG@10 %{y:.3f}<extra></extra>` };
    });
    plot("overlap", traces, { xaxis: { title: "Share of query terms that appear in its relevant documents (quantile bins)" }, yaxis: { title: "mean nDCG@10", rangemode: "tozero" } });
    $("mismatch-note").innerHTML = `Queries are binned by how many of their (stop-word-filtered) terms occur in their relevant documents. Low overlap is the vocabulary-mismatch regime. Spearman correlation between overlap and the per-query gain of ${esc(pretty(bd))} over BM25: <b>ρ = ${fmt(f.spearman_overlap_vs_delta)}</b> (negative = dense helps most when words do not match). Query length vs gain: ρ = ${fmt(f.spearman_qlen_vs_delta)}.`;
    const c = f.categories;
    const cats = [["Both find a relevant doc in top-10", c.both, css("--muted")], ["Only BM25", c.only_a, css("--lexical")], [`Only ${pretty(bd)}`, c.only_b, css("--dense")], ["Neither", c.neither, css("--bad")]];
    plot("cats", [{ type: "bar", orientation: "h", x: cats.map((k) => k[1]), y: cats.map((k) => k[0]), marker: { color: cats.map((k) => k[2]) }, text: cats.map((k) => k[1]), textposition: "outside", hovertemplate: "%{y}: %{x} queries<extra></extra>" }],
      { title: { text: "Hit@10 outcomes per query", font: { size: 13 } }, margin: { l: 250, r: 40, t: 40, b: 40 }, yaxis: { autorange: "reversed" }, showlegend: false });
  }

  // ---------------------------------------------------------------- query explorer
  function methodIndex(m) { return state.data.summary.findIndex((x) => x.method === m); }

  function renderExplorer() {
    const sel = $("cmp");
    const opts = rows().filter((x) => x.method !== "bm25").map((x) => x.method);
    const prev = sel.value;
    sel.innerHTML = opts.map((m) => `<option value="${m}">${esc(pretty(m))}</option>`).join("");
    const bestRow = [...rows()].filter((x) => x.method !== "bm25").sort((a, b) => b["ndcg@10"].mean - a["ndcg@10"].mean)[0];
    sel.value = opts.includes(prev) ? prev : bestRow.method;
    sel.onchange = drawExplorer;
    $("qsearch").oninput = drawExplorer;
    drawExplorer();
  }

  function jitter(id) { let h = 0; for (const ch of id) h = (h * 31 + ch.charCodeAt(0)) >>> 0; return ((h % 1000) / 1000 - 0.5) * 0.03; }

  function drawExplorer() {
    const m = $("cmp").value;
    const filter = $("qsearch").value.trim().toLowerCase();
    const qids = state.data.query_ids.filter((q) => !filter || state.data.queries[q].text.toLowerCase().includes(filter));
    const xs = [], ys = [], col = [], txt = [];
    let win = 0, loss = 0;
    for (const q of qids) {
      const Q = state.data.queries[q];
      const a = Q.m.bm25[0], b = Q.m[m][0];
      xs.push(a + jitter(q)); ys.push(b + jitter(q + "y"));
      col.push(b > a ? css("--good") : b < a ? css("--bad") : css("--muted"));
      if (b > a) win++; else if (b < a) loss++;
      txt.push(`${esc(Q.text.slice(0, 120))}<br>BM25 ${a.toFixed(3)} → ${b.toFixed(3)}`);
    }
    plot("qscatter", [
      { type: "scatter", mode: "lines", x: [0, 1], y: [0, 1], line: { color: css("--muted"), dash: "dot", width: 1 }, hoverinfo: "skip", showlegend: false },
      { type: "scattergl", mode: "markers", x: xs, y: ys, customdata: qids, text: txt, hovertemplate: "%{text}<extra></extra>", marker: { color: col, size: 8, opacity: 0.75, line: { color: css("--surface"), width: 1 } }, showlegend: false },
    ], {
      xaxis: { title: "BM25 nDCG@10", range: [-0.05, 1.05] }, yaxis: { title: `${pretty(m)} nDCG@10`, range: [-0.05, 1.05] },
      annotations: [{ x: 0.02, y: 1.02, xref: "x", yref: "y", showarrow: false, xanchor: "left", text: `${win} better · ${loss} worse · ${qids.length - win - loss} tied`, font: { color: css("--text-2") } }],
    });
    const el = $("qscatter");
    el.removeAllListeners?.("plotly_click");
    el.on("plotly_click", (ev) => { const q = ev.points[0].customdata; if (q) showQuery(q, ["bm25", m], "qdetail"); });
    if (state.selectedQuery) showQuery(state.selectedQuery, ["bm25", m], "qdetail");
    else $("qdetail").innerHTML = "";
  }

  function docCard(id, rels, rank) {
    const d = state.data.docs[id] || { t: "", x: "(text not exported)" };
    const r = rels[id];
    return `<div class="doc ${r ? "rel" : ""}"><span class="badge">#${rank}</span>${r ? `<span class="badge">relevant · grade ${r}</span>` : ""} <span class="t">${esc(d.t)}</span><div class="x">${esc(d.x)}…</div></div>`;
  }

  function showQuery(q, methods, target) {
    state.selectedQuery = q;
    const Q = state.data.queries[q];
    const cols = methods.map((m) => {
      const [nd, rc] = Q.m[m];
      return `<div><h3>${esc(pretty(m))} <span class="badge">nDCG@10 ${nd.toFixed(3)}</span> <span class="badge">R@100 ${rc.toFixed(2)}</span></h3>${Q.top[m].map((d, i) => docCard(d, Q.rel, i + 1)).join("")}</div>`;
    }).join("");
    const missing = Object.keys(Q.rel).filter((d) => !methods.some((m) => Q.top[m].includes(d)));
    $(target).innerHTML = `<h3>“${esc(Q.text)}”</h3><p class="note">${Object.keys(Q.rel).length} judged-relevant document(s) · lexical overlap ${(Q.overlap * 100).toFixed(0)}% · ${Q.len} words</p><div class="cols">${cols}</div>${missing.length ? `<h3>Relevant documents neither method put in its top 10</h3>${missing.map((d) => docCard(d, Q.rel, "–")).join("")}` : ""}`;
  }

  // ---------------------------------------------------------------- embedding map
  function renderMap() {
    const proj = state.data.projection || {};
    const models = Object.keys(proj);
    const sel = $("mapmodel");
    const prev = sel.value;
    sel.innerHTML = models.map((m) => `<option value="${m}">${esc(pretty(m))}</option>`).join("");
    if (models.includes(prev)) sel.value = prev;
    sel.onchange = () => drawMap();
    drawMap();
  }

  function drawMap(q = null) {
    const m = $("mapmodel").value;
    const P = state.data.projection[m];
    if (!P) return;
    const qids = state.data.query_ids;
    const docPos = new Map(P.doc_ids.map((d, i) => [d, P.docs[i]]));
    const traces = [
      { type: "scattergl", mode: "markers", name: "documents", x: P.docs.map((p) => p[0]), y: P.docs.map((p) => p[1]), text: P.doc_ids.map((d) => esc((state.data.docs[d]?.t || d).slice(0, 90))), hovertemplate: "%{text}<extra>document</extra>", marker: { size: 4, color: css("--muted"), opacity: 0.35 } },
      { type: "scattergl", mode: "markers", name: "test queries", x: P.queries.map((p) => p[0]), y: P.queries.map((p) => p[1]), customdata: qids, text: qids.map((id) => esc(state.data.queries[id].text.slice(0, 100))), hovertemplate: "%{text}<extra>query</extra>", marker: { size: 7, color: css("--dense"), line: { color: css("--surface"), width: 1 } } },
    ];
    if (q) {
      const qi = qids.indexOf(q);
      const qp = P.queries[qi];
      const Q = state.data.queries[q];
      const lx = [], ly = [];
      for (const d of Object.keys(Q.rel)) { const p = docPos.get(d); if (p) { lx.push(qp[0], p[0], null); ly.push(qp[1], p[1], null); } }
      traces.push({ type: "scatter", mode: "lines", name: "query → relevant", x: lx, y: ly, line: { color: css("--good"), width: 2 }, hoverinfo: "skip" });
      const top = Q.top[m] || [];
      const tp = top.map((d) => docPos.get(d)).filter(Boolean);
      traces.push({ type: "scatter", mode: "markers", name: `top-10 of ${pretty(m)}`, x: tp.map((p) => p[0]), y: tp.map((p) => p[1]), marker: { size: 10, symbol: "diamond", color: css("--rerank"), line: { color: css("--surface"), width: 2 } }, hoverinfo: "skip" });
      traces.push({ type: "scatter", mode: "markers", name: "selected query", x: [qp[0]], y: [qp[1]], marker: { size: 16, symbol: "star", color: css("--text"), line: { color: css("--surface"), width: 2 } }, hoverinfo: "skip" });
    }
    plot("umap", traces, { xaxis: { showticklabels: false, zeroline: false, title: "UMAP-1" }, yaxis: { showticklabels: false, zeroline: false, title: "UMAP-2" } });
    const el = $("umap");
    el.removeAllListeners?.("plotly_click");
    el.on("plotly_click", (ev) => {
      const id = ev.points[0].customdata;
      if (id && state.data.queries[id]) { drawMap(id); showQuery(id, [m], "mapdetail"); }
    });
    if (!q) $("mapdetail").innerHTML = "";
  }

  // ---------------------------------------------------------------- geometry
  function renderGeometry() {
    const G = state.data.geometry || {};
    const models = Object.keys(G);
    const famOf = (m) => rows().find((x) => x.method === m)?.family || "dense";
    const palette = [css("--dense"), css("--hybrid"), css("--rerank"), css("--finetuned")];
    const colorOf = (i) => palette[i % palette.length];
    $("geo-table").innerHTML = `<table><tr><th>Model</th><th>Dim</th><th>Anisotropy (mean cos)</th><th>Effective rank</th><th>PCs for 90% variance</th><th>nDCG@10</th></tr>${models.map((m, i) => `<tr><td><span class="swatch" style="background:${colorOf(i)}"></span>${esc(pretty(m))}</td><td>${G[m].dim}</td><td>${fmt(G[m].anisotropy)}</td><td>${fmt(G[m].effective_rank, 1)}</td><td>${G[m].pcs_for_90pct}</td><td>${fmt(rows().find((x) => x.method === m)?.["ndcg@10"].mean)}</td></tr>`).join("")}</table>`;
    plot("cosine", models.map((m, i) => ({ type: "scatter", mode: "lines", name: pretty(m), x: G[m].cosine_hist[0], y: G[m].cosine_hist[1], line: { color: colorOf(i), width: 2, shape: "spline" }, hovertemplate: `${esc(pretty(m))}<br>cos %{x:.2f}: %{y} pairs<extra></extra>` })),
      { title: { text: "Cosine similarity of random document pairs", font: { size: 13 } }, xaxis: { title: "cosine similarity" }, yaxis: { title: "pairs" } });
    plot("variance", models.map((m, i) => ({ type: "scatter", mode: "lines", name: pretty(m), x: G[m].explained_variance.map((_, k) => k + 1), y: G[m].explained_variance, line: { color: colorOf(i), width: 2 }, hovertemplate: `${esc(pretty(m))}<br>%{x} PCs: %{y:.1%}<extra></extra>` })),
      { title: { text: "Cumulative explained variance (first 64 PCs)", font: { size: 13 } }, xaxis: { title: "principal components" }, yaxis: { title: "variance explained", tickformat: ".0%", range: [0, 1] } });
    void famOf;
  }

  // ---------------------------------------------------------------- fine-tuning
  function renderFinetune() {
    const L = state.data.finetune_log;
    if (!L) {
      $("ft-note").textContent = `No fine-tuned model for ${state.ds}: fine-tuning needs a training split, and the study fine-tunes on SciFact and FiQA only. Pick one of those datasets.`;
      Plotly.purge("ftloss"); Plotly.purge("ftgain");
      return;
    }
    const steps = L.steps;
    const win = 10;
    const smooth = steps.map((_, i) => { const s = steps.slice(Math.max(0, i - win + 1), i + 1); return s.reduce((a, b) => a + b.loss, 0) / s.length; });
    const c = L.config;
    $("ft-note").innerHTML = `${esc(c.base_model)} fine-tuned on the <b>train</b> split of ${esc(state.ds)} (${L.n_triples.toLocaleString()} query–positive pairs, ${c.hard_negatives ? "one BM25-mined hard negative each" : "in-batch negatives only"}), ${c.epochs} epoch(s), batch ${c.batch_size}, lr ${c.lr}, τ = ${c.temperature}, on CPU in ${(L.train_seconds / 60).toFixed(1)} min. Evaluated on the disjoint test queries.`;
    plot("ftloss", [
      { type: "scatter", mode: "lines", name: "loss per step", x: steps.map((s) => s.step), y: steps.map((s) => s.loss), line: { color: css("--muted"), width: 1 } },
      { type: "scatter", mode: "lines", name: `moving average (${win})`, x: steps.map((s) => s.step), y: smooth, line: { color: css("--finetuned"), width: 2.5 } },
    ], { title: { text: "InfoNCE training loss", font: { size: 13 } }, xaxis: { title: "optimizer step" }, yaxis: { title: "loss" } });
    const pairs = [["minilm", "minilm-ft"], ["hybrid:minilm", "hybrid:minilm-ft"]];
    const labels = [], before = [], after = [];
    for (const [a, b] of pairs) {
      const ra = rows().find((x) => x.method === a), rb = rows().find((x) => x.method === b);
      if (ra && rb) { labels.push(a.startsWith("hybrid") ? "BM25 + MiniLM (RRF)" : "MiniLM-L6 alone"); before.push(ra["ndcg@10"]); after.push(rb["ndcg@10"]); }
    }
    const err = (arr) => ({ type: "data", symmetric: false, array: arr.map((c) => c.hi - c.mean), arrayminus: arr.map((c) => c.mean - c.lo), thickness: 1.5, width: 4, color: css("--text-2") });
    const sig = state.data.significance.find((s) => (s.a === "minilm" && s.b === "minilm-ft") || (s.a === "minilm-ft" && s.b === "minilm"));
    plot("ftgain", [
      { type: "bar", name: "pre-trained", x: labels, y: before.map((c) => c.mean), error_y: err(before), marker: { color: css("--dense") }, hovertemplate: "%{x}<br>pre-trained %{y:.3f}<extra></extra>" },
      { type: "bar", name: "fine-tuned", x: labels, y: after.map((c) => c.mean), error_y: err(after), marker: { color: css("--finetuned") }, hovertemplate: "%{x}<br>fine-tuned %{y:.3f}<extra></extra>" },
    ], { barmode: "group", bargap: 0.35, bargroupgap: 0.08, title: { text: `nDCG@10 before vs after${sig ? ` (MiniLM alone: Holm p = ${sig.p_holm.toFixed(4)})` : ""}`, font: { size: 13 } }, yaxis: { title: "nDCG@10 (95% CI)", rangemode: "tozero" } });
  }

  // ---------------------------------------------------------------- BM25 curve
  function setupBm25Curve() {
    for (const [id, out] of [["k1", "k1v"], ["bb", "bv"]]) $(id).addEventListener("input", () => { $(out).textContent = $(id).value; renderBm25Curve(); });
    renderBm25Curve();
  }
  function renderBm25Curve() {
    const k1 = +$("k1").value, b = +$("bb").value;
    const tf = Array.from({ length: 21 }, (_, i) => i);
    const ratios = [[0.5, "short doc (½ × avgdl)", css("--hybrid")], [1, "average length", css("--dense")], [2, "long doc (2 × avgdl)", css("--rerank")]];
    plot("bm25curve", ratios.map(([r, name, color]) => ({
      type: "scatter", mode: "lines", name, x: tf, y: tf.map((f) => (f * (k1 + 1)) / (f + k1 * (1 - b + b * r) || 1e-9)), line: { color, width: 2.5 },
      hovertemplate: `${name}<br>tf %{x} → weight %{y:.2f} × idf<extra></extra>`,
    })), { xaxis: { title: "term frequency in document" }, yaxis: { title: "weight / idf", rangemode: "tozero" }, margin: { l: 50, r: 10, t: 10, b: 80 } });
  }

  init().catch((err) => {
    console.error(err);
    document.querySelector("main").insertAdjacentHTML("afterbegin", `<div class="panel">Could not load results: ${esc(err.message)}. Run <code>retrieval-lens report</code> to create <code>docs/data</code>.</div>`);
  });
})();
