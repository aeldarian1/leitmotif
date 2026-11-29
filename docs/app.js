const state = {
  bundle: null,
  inputMode: "catalog",
  vocalMode: "instrumental",
  selectedBookId: 0,
  selectedPreset: "cyberpunk",
  lastPayload: null,
  evalLoaded: false,
};

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function renderRadarChart(targetAudio, summary) {
  const axes = [
    { label: "Valence", t: targetAudio.valence, r: summary.mean_valence },
    { label: "Energy", t: targetAudio.energy, r: summary.mean_energy },
    { label: "Acoustic", t: targetAudio.acousticness, r: summary.mean_acousticness },
    { label: "Dance", t: targetAudio.danceability, r: summary.mean_danceability },
    {
      label: "Tempo",
      t: Math.min(Math.max((targetAudio.tempo - 50) / 150, 0), 1),
      r: Math.min(Math.max((summary.mean_tempo - 50) / 150, 0), 1),
    },
  ];
  const cx = 130, cy = 122, radius = 84, n = axes.length;
  const pt = (i, val) => {
    const a = (Math.PI * 2 * i) / n - Math.PI / 2;
    return [cx + radius * val * Math.cos(a), cy + radius * val * Math.sin(a)];
  };

  let grid = "", spokes = "", labels = "";
  [0.25, 0.5, 0.75, 1.0].forEach((lvl) => {
    grid += `<polygon points="${axes.map((_, i) => pt(i, lvl).join(",")).join(" ")}" fill="none" stroke="rgba(255,255,255,0.09)" stroke-width="1"/>`;
  });
  axes.forEach((ax, i) => {
    const [x, y] = pt(i, 1.0), [lx, ly] = pt(i, 1.24);
    spokes += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="rgba(255,255,255,0.09)" stroke-width="1"/>`;
    labels += `<text x="${lx}" y="${ly}" fill="#98a0b3" font-size="10.5" font-family="Plus Jakarta Sans" text-anchor="middle" dominant-baseline="middle">${ax.label}</text>`;
  });
  const bookPts = axes.map((a, i) => pt(i, a.t).join(",")).join(" ");
  const recPts = axes.map((a, i) => pt(i, a.r).join(",")).join(" ");

  $("#radar-container").innerHTML = `
    <svg viewBox="0 0 260 245" role="img" aria-label="Target vs. playlist audio profile radar">
      ${grid}${spokes}
      <polygon points="${bookPts}" fill="rgba(232,168,73,0.22)" stroke="#e8a849" stroke-width="2"/>
      <polygon points="${recPts}" fill="rgba(30,215,96,0.20)" stroke="#1ed760" stroke-width="2"/>
      ${labels}
    </svg>`;
}

function renderActiveSelection() {
  if (!state.bundle) return;
  const topK = Number($("#top-k-select").value);

  let item, sourceLabel;
  if (state.inputMode === "catalog") {
    item = state.bundle.books[state.selectedBookId];
    sourceLabel = "Goodreads Catalog";
  } else {
    item = state.bundle.presets[state.selectedPreset];
    sourceLabel = "Custom Text Preset";
    $("#custom-title").value = item.title;
    $("#custom-genres").value = item.genres;
    $("#custom-desc").value = item.description;
  }

  const modeData = item.modes[state.vocalMode];
  const tracks = modeData.tracks.slice(0, topK);
  const mean = (k) => tracks.reduce((s, t) => s + t[k], 0) / Math.max(tracks.length, 1);
  const sum = {
    ...modeData.summary,
    mean_valence: mean("valence"),
    mean_energy: mean("energy"),
    mean_acousticness: mean("acousticness"),
    mean_danceability: mean("danceability"),
    mean_tempo: mean("tempo"),
    mean_audio_cosine: mean("audio_cosine"),
    mean_semantic_raw: mean("semantic_raw"),
    unique_genres: new Set(tracks.map((t) => t.track_genre)).size,
    unique_artists: new Set(tracks.map((t) => t.artists.split(";")[0].trim().toLowerCase())).size,
  };

  state.lastPayload = { book_info: item, playlist_summary: sum, recommendations: tracks };

  $("#stage-empty").classList.add("hidden");
  $("#stage-content").classList.remove("hidden");
  $("#spotify-dock").classList.add("hidden");
  $("#spotify-iframe").src = "";

  const img = $("#book-cover"), fb = $("#book-cover-fallback");
  if (item.cover_img) {
    img.src = item.cover_img;
    img.classList.remove("hidden");
    fb.classList.add("hidden");
    img.onerror = () => { img.classList.add("hidden"); fb.classList.remove("hidden"); };
  } else {
    img.classList.add("hidden");
    fb.classList.remove("hidden");
  }

  $("#book-source-badge").textContent = sourceLabel;
  const ratingBadge = $("#book-rating-badge");
  if (item.rating) {
    ratingBadge.textContent = `★ ${item.rating} (${Number(item.numRatings || 0).toLocaleString("en-US")} ratings)`;
    ratingBadge.classList.remove("hidden");
  } else {
    ratingBadge.classList.add("hidden");
  }

  $("#result-title").textContent = item.title;
  $("#result-author").textContent = item.author ? `by ${item.author}` : "";
  $("#result-genres").innerHTML = (item.genres || "")
    .split(",").map((g) => g.trim()).filter(Boolean).slice(0, 7)
    .map((g) => `<span class="genre-tag">${escapeHtml(g)}</span>`).join("");
  $("#result-desc").textContent = item.description || "";
  $("#result-moods").innerHTML = (item.top_moods || [])
    .map((m) => `<span class="mood-chip">${escapeHtml(m)}</span>`).join("");

  const ta = item.target_audio;
  renderRadarChart(ta, sum);

  const kpis = [
    { label: "Valence (positivity)", val: sum.mean_valence.toFixed(2), sub: `Book target: ${ta.valence.toFixed(2)}` },
    { label: "Energy (intensity)", val: sum.mean_energy.toFixed(2), sub: `Book target: ${ta.energy.toFixed(2)}` },
    { label: "Acousticness", val: sum.mean_acousticness.toFixed(2), sub: `Book target: ${ta.acousticness.toFixed(2)}` },
    { label: "Audio Cosine ↑", val: sum.mean_audio_cosine.toFixed(2), sub: `Semantic: ${sum.mean_semantic_raw.toFixed(2)}` },
    { label: "Mean Tempo", val: `${Math.round(sum.mean_tempo)} BPM`, sub: `Target: ${Math.round(ta.tempo)} BPM` },
    { label: "List Diversity", val: `${sum.unique_genres} genres`, sub: `${sum.unique_artists} unique artists` },
  ];
  $("#kpi-grid").innerHTML = kpis.map((k) => `
    <div class="kpi-box">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-value">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>`).join("");

  const modeLabel = state.vocalMode === "instrumental" ? "Instrumental only" : state.vocalMode === "vocal" ? "Vocal only" : "All tracks";
  $("#playlist-subtitle").textContent = `${tracks.length} tracks ranked from ${sum.candidate_pool_size.toLocaleString("en-US")} candidates · ${modeLabel}`;

  $("#track-list").innerHTML = tracks.map((t) => {
    const modePill = t.is_instrumental
      ? `<span class="badge-emerald">🎹 Instrumental (${t.instrumentalness.toFixed(2)})</span>`
      : `<span class="badge-amber">🎤 Vocal (${t.instrumentalness.toFixed(2)})</span>`;
    const bar = (lbl, val) => `
      <div class="mini-bar-row">
        <span>${lbl}</span>
        <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${Math.round(val * 100)}%"></div></div>
        <span class="mono">${val.toFixed(2)}</span>
      </div>`;
    return `
      <article class="track-card" data-track-id="${escapeHtml(t.track_id)}">
        <div class="track-rank">#${t.rank}</div>
        <div class="track-main">
          <div class="track-head">
            <a class="track-name" href="${escapeHtml(t.spotify_url)}" target="_blank" rel="noopener">${escapeHtml(t.track_name)}</a>
            <span class="track-artist">— ${escapeHtml(t.artists)}</span>
          </div>
          <div class="track-submeta">
            <span class="badge-subtle">${escapeHtml(t.genres_text)}</span>
            ${modePill}
            <span class="badge-mono">${Math.round(t.tempo)} BPM</span>
            <span class="badge-mono">Pop ${t.popularity}</span>
          </div>
          <p class="track-explanation">${escapeHtml(t.explanation)}</p>
          <div class="track-actions">
            <button class="btn-play" data-embed="${escapeHtml(t.embed_url)}" data-label="${escapeHtml(t.track_name)} — ${escapeHtml(t.artists)}" data-tid="${escapeHtml(t.track_id)}">▶ Preview Track</button>
            <a class="btn-link" href="${escapeHtml(t.spotify_url)}" target="_blank" rel="noopener">Open in Spotify ↗</a>
          </div>
        </div>
        <div class="track-metrics">
          <div class="score-row"><span>Match Score</span><strong>${t.final_score.toFixed(2)}</strong></div>
          ${bar("Valence", t.valence)}
          ${bar("Energy", t.energy)}
          ${bar("Acoustic", t.acousticness)}
          ${bar("Audio Fit", t.audio_score)}
        </div>
      </article>`;
  }).join("");

  $$(".btn-play").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("#dock-track-title").textContent = btn.dataset.label;
      $("#spotify-iframe").src = btn.dataset.embed;
      $("#spotify-dock").classList.remove("hidden");
      $$(".track-card").forEach((c) => c.classList.toggle("playing", c.dataset.trackId === btn.dataset.tid));
      $("#spotify-dock").scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  });

  $$(".book-chip").forEach((c) => c.classList.toggle("active", state.inputMode === "catalog" && Number(c.dataset.id) === state.selectedBookId));
}

function performLocalSearch(query) {
  const dropdown = $("#search-results");
  const q = query.trim().toLowerCase();
  if (!q || !state.bundle) { dropdown.classList.add("hidden"); return; }

  const hits = state.bundle.books
    .filter((b) => b.title.toLowerCase().includes(q) || b.author.toLowerCase().includes(q) || b.genres.toLowerCase().includes(q))
    .slice(0, 12);

  if (!hits.length) {
    dropdown.innerHTML = `<div class="search-item"><div class="search-item-sub">No match in the 100-book showcase for "${escapeHtml(query)}".</div></div>`;
  } else {
    dropdown.innerHTML = hits.map((b) => `
      <div class="search-item" data-id="${b.id}" data-title="${escapeHtml(b.title)}">
        ${b.cover_img ? `<img class="search-thumb" src="${escapeHtml(b.cover_img)}" alt=""/>` : `<div class="search-thumb"></div>`}
        <div>
          <div class="search-item-title">${escapeHtml(b.title)}</div>
          <div class="search-item-sub">${escapeHtml(b.author)} ${b.rating ? `· ★ ${b.rating}` : ""}</div>
        </div>
      </div>`).join("");
    $$(".search-item[data-id]").forEach((el) => {
      el.addEventListener("click", () => {
        state.selectedBookId = Number(el.dataset.id);
        $("#book-search").value = el.dataset.title;
        $("#clear-search").classList.remove("hidden");
        dropdown.classList.add("hidden");
        renderActiveSelection();
      });
    });
  }
  dropdown.classList.remove("hidden");
}

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}

async function loadEvaluationView() {
  if (state.evalLoaded) return;
  const resp = await fetch("./data/evaluation.json");
  const data = await resp.json();
  state.evalLoaded = true;

  const s2 = data.step2 || {}, s3 = data.step3 || {}, s5 = data.step5 || {};
  const hybridCv = s3.cross_validation?.models?.hybrid_ensemble || s3.cross_validation?.models?.hybrid_ridge_knn || {};
  const dualRet = s3.dual_encoder?.heldout_retrieval_benchmark?.v3_pytorch_dual_encoder || {};
  const bestRow = (s5.ablation_results || []).find((r) => r.strategy.includes("Leitmotif")) || {};

  $("#eval-kpi-row").innerHTML = [
    { label: "Cleaned Catalog", val: `${(s2.goodreads?.clean_shape?.[0] || 0).toLocaleString("en-US")} books`, sub: `${(s2.spotify?.clean_shape?.[0] || 0).toLocaleString("en-US")} Spotify tracks` },
    { label: "PyTorch Dual-Encoder", val: `P@10 ${(dualRet["mood_precision@10"] || 0).toFixed(3)}`, sub: `R@100 ${(dualRet["exact_recall@100"] || 0).toFixed(3)} · Lift +${(dualRet.cosine_lift || 0).toFixed(3)}` },
    { label: "Leitmotif v3 Top-10", val: `Cos ${(bestRow.audio_cosine || 0).toFixed(3)}`, sub: `${(bestRow.unique_artists || 0).toFixed(1)} artists · ${(bestRow.unique_genres || 0).toFixed(2)} genres` },
    { label: "Filter Compliance", val: "100.0%", sub: "all / instrumental / vocal" },
  ].map((k) => `<div class="kpi-box"><div class="kpi-label">${k.label}</div><div class="kpi-value">${k.val}</div><div class="kpi-sub">${k.sub}</div></div>`).join("");

  $("#ablation-table").innerHTML = `
    <thead><tr><th>Strategy</th><th>Audio Cos ↑</th><th>Joint Sim ↑</th><th>Valence MAE ↓</th><th>Energy MAE ↓</th><th>Genres ↑</th><th>Artists ↑</th><th>Pers. ↑</th></tr></thead>
    <tbody>${(s5.ablation_results || []).map((r) => `
      <tr class="${r.strategy.includes("Leitmotif") ? "row-highlight" : ""}">
        <td>${escapeHtml(r.strategy)}</td>
        <td class="mono">${r.audio_cosine.toFixed(3)}</td>
        <td class="mono">${(r.joint_sim != null ? r.joint_sim : r.semantic_sim).toFixed(3)}</td>
        <td class="mono">${r.mae_valence.toFixed(3)}</td>
        <td class="mono">${r.mae_energy.toFixed(3)}</td>
        <td class="mono">${r.unique_genres.toFixed(2)}</td>
        <td class="mono">${r.unique_artists.toFixed(2)}</td>
        <td class="mono">${r.personalization.toFixed(3)}</td>
      </tr>`).join("")}</tbody>`;

  const retBench = s3.dual_encoder?.heldout_retrieval_benchmark || {};
  const retOrder = [
    ["random_baseline", "Random Baseline"],
    ["bge_text_only", "v1/v2 BGE Text-Only"],
    ["v2_reverse_ridge", "v2 Reverse Ridge (Audio+Genre → 768D)"],
    ["v3_pytorch_dual_encoder", "v3 PyTorch Dual-Encoder (256D InfoNCE)"],
  ];
  if ($("#retrieval-table") && Object.keys(retBench).length) {
    $("#retrieval-table").innerHTML = `
      <thead><tr><th>Retrieval Model</th><th>Mood P@10 ↑</th><th>Mood NDCG@10 ↑</th><th>Exact R@50 ↑</th><th>Exact R@100 ↑</th><th>Med. Rank % ↓</th><th>Cosine Lift ↑</th><th>VAD MAE ↓</th></tr></thead>
      <tbody>${retOrder.filter(([k]) => retBench[k]).map(([k, label]) => {
        const m = retBench[k];
        return `<tr class="${k === "v3_pytorch_dual_encoder" ? "row-highlight" : ""}">
          <td>${escapeHtml(label)}</td>
          <td class="mono">${m["mood_precision@10"].toFixed(4)}</td>
          <td class="mono">${m["mood_ndcg@10"].toFixed(4)}</td>
          <td class="mono">${m["exact_recall@50"].toFixed(4)}</td>
          <td class="mono">${m["exact_recall@100"].toFixed(4)}</td>
          <td class="mono">${m.exact_median_rank_pct.toFixed(1)}%</td>
          <td class="mono">+${m.cosine_lift.toFixed(4)}</td>
          <td class="mono">${m["vad_retrieval_mae@10"].toFixed(3)}</td>
        </tr>`;
      }).join("")}</tbody>`;
  }

  const bridgeN = s3.cross_validation?.n_bridge_samples;
  if (bridgeN && $("#cv-bridge-badge")) {
    $("#cv-bridge-badge").textContent = `Spotify–MuSe Bridge (n = ${bridgeN.toLocaleString("en-US")})`;
  }
  $("#cv-table").innerHTML = `
    <thead><tr><th>Audio Feature</th><th>Pearson r ↑</th><th>R² ↑</th><th>Raw MAE ↓</th></tr></thead>
    <tbody>${Object.entries(hybridCv.per_feature || {}).map(([feat, m]) => `
      <tr><td>${escapeHtml(feat)}</td><td class="mono">${m.pearson_r.toFixed(4)}</td><td class="mono">${m.r2.toFixed(4)}</td><td class="mono">${m.mae_raw.toFixed(3)}</td></tr>`).join("")}</tbody>`;

  $("#modes-table").innerHTML = `
    <thead><tr><th>Filter Mode</th><th>Compliance</th><th>Audio Cos ↑</th><th>Semantic ↑</th><th>ILD Sem. ↑</th><th>Genres ↑</th><th>Artists ↑</th><th>Unique Tracks</th></tr></thead>
    <tbody>${(s5.vocal_mode_results || []).map((r) => `
      <tr><td><strong>${escapeHtml(r.vocal_mode)}</strong></td><td class="mono">${(r.filter_compliance * 100).toFixed(1)}%</td><td class="mono">${r.audio_cosine.toFixed(3)}</td><td class="mono">${r.semantic_sim.toFixed(3)}</td><td class="mono">${r.ild_semantic.toFixed(3)}</td><td class="mono">${r.unique_genres.toFixed(2)}</td><td class="mono">${r.unique_artists.toFixed(2)}</td><td class="mono">${r.unique_tracks_recommended}</td></tr>`).join("")}</tbody>`;

  $("#figures-gallery").innerHTML = (data.figures || []).map((f) => `
    <div class="fig-card" data-url="${escapeHtml(f.url)}" data-title="${escapeHtml(f.title)}">
      <img src="${escapeHtml(f.url)}" alt="${escapeHtml(f.title)}" loading="lazy"/>
      <div class="fig-meta"><div class="fig-stage">${escapeHtml(f.stage)}</div><div class="fig-title">${escapeHtml(f.title)}</div></div>
    </div>`).join("");

  $$(".fig-card").forEach((card) => {
    card.addEventListener("click", () => {
      $("#lightbox-img").src = card.dataset.url;
      $("#lightbox-title").textContent = card.dataset.title;
      $("#lightbox").classList.remove("hidden");
    });
  });
}

async function init() {
  $$(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.view;
      $$(".nav-tab").forEach((t) => { t.classList.toggle("active", t === tab); t.setAttribute("aria-selected", String(t === tab)); });
      $("#view-studio").classList.toggle("active", target === "studio");
      $("#view-analytics").classList.toggle("active", target === "analytics");
      if (target === "analytics") loadEvaluationView();
    });
  });

  $$(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.inputMode = btn.dataset.inputMode;
      $$(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $("#input-catalog").classList.toggle("active", state.inputMode === "catalog");
      $("#input-custom").classList.toggle("active", state.inputMode === "custom");
      renderActiveSelection();
    });
  });

  $$(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.vocalMode = btn.dataset.vocal;
      $$(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderActiveSelection();
    });
  });

  $("#top-k-select").addEventListener("change", renderActiveSelection);

  $$(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedPreset = btn.dataset.preset;
      renderActiveSelection();
    });
  });

  const searchInput = $("#book-search");
  searchInput.addEventListener("input", () => {
    $("#clear-search").classList.toggle("hidden", !searchInput.value);
    performLocalSearch(searchInput.value);
  });
  $("#clear-search").addEventListener("click", () => {
    searchInput.value = "";
    $("#clear-search").classList.add("hidden");
    $("#search-results").classList.add("hidden");
    searchInput.focus();
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-wrap") && !e.target.closest("#search-results")) $("#search-results").classList.add("hidden");
  });

  $("#btn-export-csv").addEventListener("click", () => {
    if (!state.lastPayload) return;
    const cols = ["rank", "track_name", "artists", "album_name", "track_genre", "instrumentalness", "valence", "energy", "acousticness", "tempo", "final_score", "spotify_url", "explanation"];
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const lines = [cols.join(","), ...state.lastPayload.recommendations.map((r) => cols.map((c) => esc(r[c])).join(","))];
    const slug = state.lastPayload.book_info.title.replace(/[^a-z0-9]+/gi, "_").slice(0, 36);
    downloadBlob("\uFEFF" + lines.join("\n"), `leitmotif_${slug}.csv`, "text/csv;charset=utf-8");
  });
  $("#btn-export-json").addEventListener("click", () => {
    if (!state.lastPayload) return;
    const slug = state.lastPayload.book_info.title.replace(/[^a-z0-9]+/gi, "_").slice(0, 36);
    downloadBlob(JSON.stringify(state.lastPayload, null, 2), `leitmotif_${slug}.json`, "application/json");
  });

  $("#dock-close").addEventListener("click", () => {
    $("#spotify-dock").classList.add("hidden");
    $("#spotify-iframe").src = "";
    $$(".track-card").forEach((c) => c.classList.remove("playing"));
  });
  $("#lightbox-close").addEventListener("click", () => $("#lightbox").classList.add("hidden"));
  $("#lightbox").addEventListener("click", (e) => { if (e.target.id === "lightbox") $("#lightbox").classList.add("hidden"); });

  const resp = await fetch("./data/demo_bundle.json");
  state.bundle = await resp.json();
  const c = state.bundle.catalog;
  $("#catalog-pills").innerHTML = `
    <span class="pill-stat">${c.showcase_books} showcase books</span>
    <span class="pill-stat">${c.tracks.toLocaleString("en-US")} tracks</span>
    <a class="pill-stat" href="https://github.com/aeldarian1/leitmotif" target="_blank" rel="noopener" style="text-decoration:none;color:#e8a849;">GitHub ↗</a>
  `;

  $("#featured-chips").innerHTML = state.bundle.featured_ids.map((id) => {
    const b = state.bundle.books[id];
    const shortTitle = b.title.length > 22 ? b.title.slice(0, 20) + "…" : b.title;
    return `<button class="book-chip" data-id="${b.id}">${escapeHtml(shortTitle)}</button>`;
  }).join("");

  $$(".book-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      state.selectedBookId = Number(chip.dataset.id);
      $("#book-search").value = "";
      $("#clear-search").classList.add("hidden");
      renderActiveSelection();
    });
  });

  renderActiveSelection();
}

document.addEventListener("DOMContentLoaded", init);
