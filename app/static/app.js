const CUSTOM_PRESETS = {
  cyberpunk: {
    title: "Nocturne of the Glass City",
    genres: "Cyberpunk, Noir, Mystery, Science Fiction",
    description:
      "In a rain-drenched neon metropolis where memories are traded like contraband, a solitary detective hunts a vanished composer through misty rooftops, lonely jazz clubs, and shadowy corporate towers.",
  },
  cozy: {
    title: "The Lantern Maker's Valley",
    genres: "Fantasy, Cozy, Adventure, Folklore",
    description:
      "In a quiet mountain village surrounded by golden autumn forests, an apprentice lantern maker discovers ancient music boxes that rekindle forgotten stories, warm friendships, and gentle magic.",
  },
  gothic: {
    title: "The Belltower of Ashmoor",
    genres: "Gothic, Horror, Mystery, Historical Fiction",
    description:
      "During a freezing winter storm on the northern cliffs, an archivist arrives at a crumbling abbey to catalog forbidden manuscripts and uncovers an eerie choral melody echoing from beneath the crypt.",
  },
};

const appState = {
  inputMode: "catalog",
  vocalMode: "instrumental",
  selectedBookIndex: null,
  featuredBooks: [],
  lastResponse: null,
  evaluationLoaded: false,
  searchTimer: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function showError(msg) {
  const el = $("#form-error");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function setLoading(isLoading) {
  const btn = $("#btn-generate");
  btn.disabled = isLoading;
  btn.querySelector(".btn-spinner").classList.toggle("hidden", !isLoading);
  btn.querySelector(".btn-label").textContent = isLoading
    ? "Analyzing & Ranking…"
    : "Generate Soundtrack";
}

function readParams() {
  return {
    vocal_mode: appState.vocalMode,
    top_k: Number($("#top-k-select").value),
    max_per_artist: Number($("#max-artist-select").value),
    audio_share: Number($("#slider-audio-share").value) / 100,
    instrumental_threshold: Number($("#slider-instr-thresh").value) / 100,
    mmr_lambda: Number($("#slider-mmr-lambda").value) / 100,
    min_popularity: Number($("#slider-min-pop").value),
    use_mmr: $("#chk-mmr").checked,
  };
}

/* ---------- SVG RADAR CHART ---------- */
function renderRadarChart(targetAudio, summary) {
  const axes = [
    { key: "valence", label: "Valence", t: targetAudio.valence, r: summary.mean_valence },
    { key: "energy", label: "Energy", t: targetAudio.energy, r: summary.mean_energy },
    { key: "acousticness", label: "Acoustic", t: targetAudio.acousticness, r: summary.mean_acousticness },
    { key: "danceability", label: "Dance", t: targetAudio.danceability, r: summary.mean_danceability },
    {
      key: "tempo",
      label: "Tempo",
      t: Math.min(Math.max((targetAudio.tempo - 50) / 150, 0), 1),
      r: Math.min(Math.max((summary.mean_tempo - 50) / 150, 0), 1),
    },
  ];

  const cx = 130;
  const cy = 122;
  const radius = 84;
  const n = axes.length;

  const point = (i, val) => {
    const angle = (Math.PI * 2 * i) / n - Math.PI / 2;
    return [cx + radius * val * Math.cos(angle), cy + radius * val * Math.sin(angle)];
  };

  let gridSvg = "";
  [0.25, 0.5, 0.75, 1.0].forEach((lvl) => {
    const pts = axes.map((_, i) => point(i, lvl).join(",")).join(" ");
    gridSvg += `<polygon points="${pts}" fill="none" stroke="rgba(255,255,255,0.09)" stroke-width="1"/>`;
  });

  let spokesSvg = "";
  let labelsSvg = "";
  axes.forEach((ax, i) => {
    const [x, y] = point(i, 1.0);
    const [lx, ly] = point(i, 1.24);
    spokesSvg += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="rgba(255,255,255,0.09)" stroke-width="1"/>`;
    labelsSvg += `<text x="${lx}" y="${ly}" fill="#98a0b3" font-size="10.5" font-family="Plus Jakarta Sans" text-anchor="middle" dominant-baseline="middle">${ax.label}</text>`;
  });

  const bookPts = axes.map((a, i) => point(i, a.t).join(",")).join(" ");
  const recPts = axes.map((a, i) => point(i, a.r).join(",")).join(" ");

  $("#radar-container").innerHTML = `
    <svg viewBox="0 0 260 245" role="img" aria-label="Target vs. playlist audio profile radar">
      ${gridSvg}
      ${spokesSvg}
      <polygon points="${bookPts}" fill="rgba(232,168,73,0.22)" stroke="#e8a849" stroke-width="2"/>
      <polygon points="${recPts}" fill="rgba(30,215,96,0.20)" stroke="#1ed760" stroke-width="2"/>
      ${labelsSvg}
    </svg>
  `;
}

/* ---------- RENDER RESULTS ---------- */
function renderRecommendations(data) {
  appState.lastResponse = data;
  $("#stage-empty").classList.add("hidden");
  $("#stage-content").classList.remove("hidden");
  $("#spotify-dock").classList.add("hidden");

  const info = data.book_info;
  const sum = data.playlist_summary;
  const ta = info.target_audio;

  const img = $("#book-cover");
  const fb = $("#book-cover-fallback");
  if (info.cover_img) {
    img.src = info.cover_img;
    img.classList.remove("hidden");
    fb.classList.add("hidden");
    img.onerror = () => {
      img.classList.add("hidden");
      fb.classList.remove("hidden");
    };
  } else {
    img.classList.add("hidden");
    fb.classList.remove("hidden");
  }

  $("#book-source-badge").textContent =
    info.source === "goodreads" ? "Goodreads Catalog" : "Custom Text Input";

  const ratingBadge = $("#book-rating-badge");
  if (info.rating) {
    ratingBadge.textContent = `★ ${info.rating} (${Number(info.numRatings || 0).toLocaleString("en-US")} ratings)`;
    ratingBadge.classList.remove("hidden");
  } else {
    ratingBadge.classList.add("hidden");
  }
  $("#latency-badge").textContent = `${sum.latency_ms} ms`;

  $("#result-title").textContent = info.title;
  $("#result-author").textContent = info.author ? `by ${info.author}` : "";

  const genresArr = (info.genres || "")
    .split(",")
    .map((g) => g.trim())
    .filter(Boolean)
    .slice(0, 7);
  $("#result-genres").innerHTML = genresArr
    .map((g) => `<span class="genre-tag">${escapeHtml(g)}</span>`)
    .join("");

  $("#result-desc").textContent = info.description || "";
  $("#result-moods").innerHTML = (info.top_moods || [])
    .map((m) => `<span class="mood-chip">${escapeHtml(m)}</span>`)
    .join("");

  renderRadarChart(ta, sum);

  const kpis = [
    { label: "Valence (positivity)", val: sum.mean_valence.toFixed(2), sub: `Book target: ${ta.valence.toFixed(2)}` },
    { label: "Energy (intensity)", val: sum.mean_energy.toFixed(2), sub: `Book target: ${ta.energy.toFixed(2)}` },
    { label: "Acousticness", val: sum.mean_acousticness.toFixed(2), sub: `Book target: ${ta.acousticness.toFixed(2)}` },
    { label: "Audio Cosine ↑", val: sum.mean_audio_cosine.toFixed(2), sub: `Semantic: ${sum.mean_semantic_raw.toFixed(2)}` },
    { label: "Mean Tempo", val: `${Math.round(sum.mean_tempo)} BPM`, sub: `Target: ${Math.round(ta.tempo)} BPM` },
    { label: "List Diversity", val: `${sum.unique_genres} genres`, sub: `${sum.unique_artists} unique artists` },
  ];
  $("#kpi-grid").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-box">
        <div class="kpi-label">${escapeHtml(k.label)}</div>
        <div class="kpi-value">${escapeHtml(k.val)}</div>
        <div class="kpi-sub">${escapeHtml(k.sub)}</div>
      </div>`
    )
    .join("");

  const modeLabel =
    sum.vocal_mode === "instrumental"
      ? "Instrumental only"
      : sum.vocal_mode === "vocal"
      ? "Vocal only"
      : "All tracks";
  $("#playlist-subtitle").textContent = `${data.recommendations.length} tracks ranked from ${sum.candidate_pool_size.toLocaleString("en-US")} candidates · ${modeLabel}`;

  $("#track-list").innerHTML = data.recommendations
    .map((t) => {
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
              <button class="btn-play" data-embed="${escapeHtml(t.embed_url)}" data-label="${escapeHtml(t.track_name)} — ${escapeHtml(t.artists)}" data-tid="${escapeHtml(t.track_id)}">
                ▶ Preview Track
              </button>
              <a class="btn-link" href="${escapeHtml(t.spotify_url)}" target="_blank" rel="noopener">Open in Spotify ↗</a>
            </div>
          </div>
          <div class="track-metrics">
            <div class="score-row">
              <span>Match Score</span>
              <strong>${t.final_score.toFixed(2)}</strong>
            </div>
            ${bar("Valence", t.valence)}
            ${bar("Energy", t.energy)}
            ${bar("Acoustic", t.acousticness)}
            ${bar("Audio Fit", t.audio_score)}
          </div>
        </article>`;
    })
    .join("");

  $$(".btn-play").forEach((btn) => {
    btn.addEventListener("click", () => openSpotifyDock(btn.dataset.embed, btn.dataset.label, btn.dataset.tid));
  });
}

function openSpotifyDock(embedUrl, label, trackId) {
  const dock = $("#spotify-dock");
  $("#dock-track-title").textContent = label;
  $("#spotify-iframe").src = embedUrl;
  dock.classList.remove("hidden");
  $$(".track-card").forEach((c) => c.classList.toggle("playing", c.dataset.trackId === trackId));
  dock.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---------- API CALLS ---------- */
async function recommendSelectedBook(bookIndex) {
  appState.selectedBookIndex = bookIndex;
  $$(".book-chip").forEach((c) => c.classList.toggle("active", Number(c.dataset.idx) === bookIndex));
  showError("");
  setLoading(true);
  try {
    const resp = await fetch("/api/recommend/book", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ book_index: bookIndex, ...readParams() }),
    });
    const payload = await resp.json();
    if (!resp.ok) throw new Error(payload.detail || "Failed to fetch recommendations.");
    renderRecommendations(payload);
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
}

async function recommendCustomText() {
  const title = $("#custom-title").value.trim();
  const genres = $("#custom-genres").value.trim();
  const description = $("#custom-desc").value.trim();
  if (description.length < 15) {
    showError("Please enter a book description of at least 15 characters.");
    return;
  }
  showError("");
  setLoading(true);
  try {
    const resp = await fetch("/api/recommend/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, genres, description, ...readParams() }),
    });
    const payload = await resp.json();
    if (!resp.ok) throw new Error(payload.detail || "Failed to analyze custom text.");
    renderRecommendations(payload);
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
}

async function performSearch(query) {
  const dropdown = $("#search-results");
  if (!query.trim()) {
    dropdown.classList.add("hidden");
    return;
  }
  try {
    const resp = await fetch(`/api/books/search?q=${encodeURIComponent(query)}&limit=10`);
    const data = await resp.json();
    if (!data.results.length) {
      dropdown.innerHTML = `<div class="search-item"><div class="search-item-sub">No results for "${escapeHtml(query)}".</div></div>`;
    } else {
      dropdown.innerHTML = data.results
        .map(
          (b) => `
          <div class="search-item" data-idx="${b.book_index}" data-title="${escapeHtml(b.title)}">
            ${b.cover_img ? `<img class="search-thumb" src="${escapeHtml(b.cover_img)}" alt=""/>` : `<div class="search-thumb"></div>`}
            <div>
              <div class="search-item-title">${escapeHtml(b.title)}</div>
              <div class="search-item-sub">${escapeHtml(b.author)} ${b.rating ? `· ★ ${b.rating}` : ""}</div>
            </div>
          </div>`
        )
        .join("");
      $$(".search-item[data-idx]").forEach((item) => {
        item.addEventListener("click", () => {
          $("#book-search").value = item.dataset.title;
          $("#clear-search").classList.remove("hidden");
          dropdown.classList.add("hidden");
          recommendSelectedBook(Number(item.dataset.idx));
        });
      });
    }
    dropdown.classList.remove("hidden");
  } catch {
    dropdown.classList.add("hidden");
  }
}

/* ---------- EXPORT ---------- */
function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function exportCsv() {
  if (!appState.lastResponse) return;
  const cols = ["rank", "track_name", "artists", "album_name", "track_genre", "instrumentalness", "valence", "energy", "acousticness", "tempo", "final_score", "spotify_url", "explanation"];
  const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const lines = [cols.join(",")];
  appState.lastResponse.recommendations.forEach((r) => lines.push(cols.map((c) => esc(r[c])).join(",")));
  const slug = appState.lastResponse.book_info.title.replace(/[^a-z0-9]+/gi, "_").slice(0, 36);
  downloadBlob("\uFEFF" + lines.join("\n"), `leitmotif_${slug}.csv`, "text/csv;charset=utf-8");
}

function exportJson() {
  if (!appState.lastResponse) return;
  const slug = appState.lastResponse.book_info.title.replace(/[^a-z0-9]+/gi, "_").slice(0, 36);
  downloadBlob(JSON.stringify(appState.lastResponse, null, 2), `leitmotif_${slug}.json`, "application/json");
}

/* ---------- EVALUATION VIEW ---------- */
const STRATEGY_EN_MAP = {
  "Hybrid (bez MMR)": "Hybrid (no MMR)",
  "Hybrid + MMR (naš sustav)": "Hybrid + MMR (Leitmotif)",
};

function mapStrategyName(name) {
  return STRATEGY_EN_MAP[name] || name;
}

async function loadEvaluationView() {
  if (appState.evaluationLoaded) return;
  try {
    const resp = await fetch("/api/evaluation");
    const data = await resp.json();
    appState.evaluationLoaded = true;

    const s2 = data.step2 || {};
    const s3 = data.step3 || {};
    const s5 = data.step5 || {};
    const hybridCv = s3.cross_validation?.models?.hybrid_ensemble || s3.cross_validation?.models?.hybrid_ridge_knn || {};
    const dualRet = s3.dual_encoder?.heldout_retrieval_benchmark?.v3_pytorch_dual_encoder || {};
    const bestRow = (s5.ablation_results || []).find((r) => r.strategy.includes("Leitmotif")) || {};

    const topKpis = [
      { label: "Cleaned Catalog", val: `${(s2.goodreads?.clean_shape?.[0] || 0).toLocaleString("en-US")} books`, sub: `${(s2.spotify?.clean_shape?.[0] || 0).toLocaleString("en-US")} Spotify tracks` },
      { label: "PyTorch Dual-Encoder", val: `P@10 ${(dualRet["mood_precision@10"] || 0).toFixed(3)}`, sub: `R@100 ${(dualRet["exact_recall@100"] || 0).toFixed(3)} · Lift +${(dualRet.cosine_lift || 0).toFixed(3)}` },
      { label: "Leitmotif v3 Top-10", val: `Cos ${(bestRow.audio_cosine || 0).toFixed(3)}`, sub: `${(bestRow.unique_artists || 0).toFixed(1)} artists · ${(bestRow.unique_genres || 0).toFixed(2)} genres` },
      { label: "Filter Compliance", val: "100.0%", sub: "all / instrumental / vocal" },
    ];
    $("#eval-kpi-row").innerHTML = topKpis
      .map((k) => `<div class="kpi-box"><div class="kpi-label">${k.label}</div><div class="kpi-value">${k.val}</div><div class="kpi-sub">${k.sub}</div></div>`)
      .join("");

    const abRows = s5.ablation_results || [];
    $("#ablation-table").innerHTML = `
      <thead>
        <tr>
          <th>Strategy</th><th>Audio Cos ↑</th><th>Joint Sim ↑</th><th>Valence MAE ↓</th><th>Energy MAE ↓</th><th>Genres ↑</th><th>Artists ↑</th><th>Pers. ↑</th>
        </tr>
      </thead>
      <tbody>
        ${abRows
          .map((r) => {
            const label = mapStrategyName(r.strategy);
            const isOurs = label.includes("Leitmotif");
            const jVal = r.joint_sim != null ? r.joint_sim : r.semantic_sim;
            return `
          <tr class="${isOurs ? "row-highlight" : ""}">
            <td>${escapeHtml(label)}</td>
            <td class="mono">${r.audio_cosine.toFixed(3)}</td>
            <td class="mono">${jVal.toFixed(3)}</td>
            <td class="mono">${r.mae_valence.toFixed(3)}</td>
            <td class="mono">${r.mae_energy.toFixed(3)}</td>
            <td class="mono">${r.unique_genres.toFixed(2)}</td>
            <td class="mono">${r.unique_artists.toFixed(2)}</td>
            <td class="mono">${r.personalization.toFixed(3)}</td>
          </tr>`;
          })
          .join("")}
      </tbody>`;

    const retBench = s3.dual_encoder?.heldout_retrieval_benchmark || {};
    const retOrder = [
      ["random_baseline", "Random Baseline"],
      ["bge_text_only", "v1/v2 BGE Text-Only"],
      ["v2_reverse_ridge", "v2 Reverse Ridge (Audio+Genre → 768D)"],
      ["v3_pytorch_dual_encoder", "v3 PyTorch Dual-Encoder (256D InfoNCE)"],
    ];
    if ($("#retrieval-table") && Object.keys(retBench).length) {
      $("#retrieval-table").innerHTML = `
        <thead>
          <tr>
            <th>Retrieval Model</th><th>Mood P@10 ↑</th><th>Mood NDCG@10 ↑</th><th>Exact R@50 ↑</th><th>Exact R@100 ↑</th><th>Med. Rank % ↓</th><th>Cosine Lift ↑</th><th>VAD MAE ↓</th>
          </tr>
        </thead>
        <tbody>
          ${retOrder
            .filter(([k]) => retBench[k])
            .map(([k, label]) => {
              const m = retBench[k];
              const isV3 = k === "v3_pytorch_dual_encoder";
              return `
            <tr class="${isV3 ? "row-highlight" : ""}">
              <td>${escapeHtml(label)}</td>
              <td class="mono">${m["mood_precision@10"].toFixed(4)}</td>
              <td class="mono">${m["mood_ndcg@10"].toFixed(4)}</td>
              <td class="mono">${m["exact_recall@50"].toFixed(4)}</td>
              <td class="mono">${m["exact_recall@100"].toFixed(4)}</td>
              <td class="mono">${m.exact_median_rank_pct.toFixed(1)}%</td>
              <td class="mono">+${m.cosine_lift.toFixed(4)}</td>
              <td class="mono">${m["vad_retrieval_mae@10"].toFixed(3)}</td>
            </tr>`;
            })
            .join("")}
        </tbody>`;
    }

    const pf = hybridCv.per_feature || {};
    const bridgeN = s3.cross_validation?.n_bridge_samples;
    if (bridgeN && $("#cv-bridge-badge")) {
      $("#cv-bridge-badge").textContent = `Spotify–MuSe Bridge (n = ${bridgeN.toLocaleString("en-US")})`;
    }
    $("#cv-table").innerHTML = `
      <thead><tr><th>Audio Feature</th><th>Pearson r ↑</th><th>R² ↑</th><th>Raw MAE ↓</th></tr></thead>
      <tbody>
        ${Object.entries(pf)
          .map(
            ([feat, m]) => `
          <tr>
            <td>${escapeHtml(feat)}</td>
            <td class="mono">${m.pearson_r.toFixed(4)}</td>
            <td class="mono">${m.r2.toFixed(4)}</td>
            <td class="mono">${m.mae_raw.toFixed(3)}</td>
          </tr>`
          )
          .join("")}
      </tbody>`;

    const mRows = s5.vocal_mode_results || [];
    $("#modes-table").innerHTML = `
      <thead><tr><th>Filter Mode</th><th>Compliance</th><th>Audio Cos ↑</th><th>Semantic ↑</th><th>ILD Sem. ↑</th><th>Genres ↑</th><th>Artists ↑</th><th>Unique Tracks</th></tr></thead>
      <tbody>
        ${mRows
          .map(
            (r) => `
          <tr>
            <td><strong>${escapeHtml(r.vocal_mode)}</strong></td>
            <td class="mono">${(r.filter_compliance * 100).toFixed(1)}%</td>
            <td class="mono">${r.audio_cosine.toFixed(3)}</td>
            <td class="mono">${r.semantic_sim.toFixed(3)}</td>
            <td class="mono">${r.ild_semantic.toFixed(3)}</td>
            <td class="mono">${r.unique_genres.toFixed(2)}</td>
            <td class="mono">${r.unique_artists.toFixed(2)}</td>
            <td class="mono">${r.unique_tracks_recommended}</td>
          </tr>`
          )
          .join("")}
      </tbody>`;

    $("#figures-gallery").innerHTML = (data.figures || [])
      .map(
        (f) => `
        <div class="fig-card" data-url="${escapeHtml(f.url)}" data-title="${escapeHtml(f.title)}">
          <img src="${escapeHtml(f.url)}" alt="${escapeHtml(f.title)}" loading="lazy"/>
          <div class="fig-meta">
            <div class="fig-stage">${escapeHtml(f.stage)}</div>
            <div class="fig-title">${escapeHtml(f.title)}</div>
          </div>
        </div>`
      )
      .join("");

    $$(".fig-card").forEach((card) => {
      card.addEventListener("click", () => {
        $("#lightbox-img").src = card.dataset.url;
        $("#lightbox-title").textContent = card.dataset.title;
        $("#lightbox").classList.remove("hidden");
      });
    });
  } catch (err) {
    console.error("Failed to load evaluation:", err);
  }
}

/* ---------- INIT & EVENTS ---------- */
async function init() {
  $$(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.view;
      $$(".nav-tab").forEach((t) => {
        t.classList.toggle("active", t === tab);
        t.setAttribute("aria-selected", String(t === tab));
      });
      $("#view-studio").classList.toggle("active", target === "studio");
      $("#view-analytics").classList.toggle("active", target === "analytics");
      if (target === "analytics") loadEvaluationView();
    });
  });

  $$(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      appState.inputMode = btn.dataset.inputMode;
      $$(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $("#input-catalog").classList.toggle("active", appState.inputMode === "catalog");
      $("#input-custom").classList.toggle("active", appState.inputMode === "custom");
      showError("");
    });
  });

  $$(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      appState.vocalMode = btn.dataset.vocal;
      $$(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (appState.inputMode === "catalog" && appState.selectedBookIndex !== null) {
        recommendSelectedBook(appState.selectedBookIndex);
      }
    });
  });

  $$(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = CUSTOM_PRESETS[btn.dataset.preset];
      if (!p) return;
      $("#custom-title").value = p.title;
      $("#custom-genres").value = p.genres;
      $("#custom-desc").value = p.description;
    });
  });

  $("#slider-audio-share").addEventListener("input", (e) => {
    const a = Number(e.target.value);
    $("#val-audio-share").textContent = `${a}% / ${100 - a}%`;
  });
  $("#slider-instr-thresh").addEventListener("input", (e) => {
    $("#val-instr-thresh").textContent = (Number(e.target.value) / 100).toFixed(2);
  });
  $("#slider-mmr-lambda").addEventListener("input", (e) => {
    $("#val-mmr-lambda").textContent = (Number(e.target.value) / 100).toFixed(2);
  });
  $("#slider-min-pop").addEventListener("input", (e) => {
    $("#val-min-pop").textContent = e.target.value;
  });

  const searchInput = $("#book-search");
  searchInput.addEventListener("input", () => {
    const q = searchInput.value;
    $("#clear-search").classList.toggle("hidden", !q);
    clearTimeout(appState.searchTimer);
    appState.searchTimer = setTimeout(() => performSearch(q), 180);
  });
  $("#clear-search").addEventListener("click", () => {
    searchInput.value = "";
    $("#clear-search").classList.add("hidden");
    $("#search-results").classList.add("hidden");
    searchInput.focus();
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-wrap") && !e.target.closest("#search-results")) {
      $("#search-results").classList.add("hidden");
    }
  });

  $("#btn-generate").addEventListener("click", () => {
    if (appState.inputMode === "catalog") {
      if (appState.selectedBookIndex === null) {
        showError("Select a book from the catalog or click one of the featured titles.");
        return;
      }
      recommendSelectedBook(appState.selectedBookIndex);
    } else {
      recommendCustomText();
    }
  });

  $("#btn-export-csv").addEventListener("click", exportCsv);
  $("#btn-export-json").addEventListener("click", exportJson);
  $("#dock-close").addEventListener("click", () => {
    $("#spotify-dock").classList.add("hidden");
    $("#spotify-iframe").src = "";
    $$(".track-card").forEach((c) => c.classList.remove("playing"));
  });
  $("#lightbox-close").addEventListener("click", () => $("#lightbox").classList.add("hidden"));
  $("#lightbox").addEventListener("click", (e) => {
    if (e.target.id === "lightbox") $("#lightbox").classList.add("hidden");
  });

  try {
    const resp = await fetch("/api/meta");
    const meta = await resp.json();
    const c = meta.catalog;
    $("#catalog-pills").innerHTML = `
      <span class="pill-stat">${c.books.toLocaleString("en-US")} books</span>
      <span class="pill-stat">${c.tracks.toLocaleString("en-US")} tracks</span>
      <span class="pill-stat">${c.unique_genres} genres</span>
    `;
    appState.featuredBooks = meta.featured_books || [];
    $("#featured-chips").innerHTML = appState.featuredBooks
      .map((b) => {
        const shortTitle = b.title.length > 22 ? b.title.slice(0, 20) + "…" : b.title;
        return `<button class="book-chip" data-idx="${b.book_index}">${escapeHtml(shortTitle)}</button>`;
      })
      .join("");

    $$(".book-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("#book-search").value = "";
        $("#clear-search").classList.add("hidden");
        recommendSelectedBook(Number(chip.dataset.idx));
      });
    });

    if (appState.featuredBooks.length > 0) {
      recommendSelectedBook(appState.featuredBooks[0].book_index);
    }
  } catch (err) {
    showError("Unable to connect to the Leitmotif API server.");
  }
}

document.addEventListener("DOMContentLoaded", init);
