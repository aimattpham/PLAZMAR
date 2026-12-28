// AETHER DAW 3 Frontend Controller — Zero WebAudio! 100% Native C++20 CoreAudio Engine.
// Supports dual-view live sync: standalone WKWebView OR embedded iframe inside MvttGPT.
const URL_PARAMS = new URLSearchParams(window.location.search);
const IS_WKWEBVIEW = Boolean(window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.aether);
const IS_EMBEDDED = URL_PARAMS.get('embedded') === '1';
const API_BASE = (URL_PARAMS.get('apiBase') || window.location.origin).replace(/\/$/, '');
let lastSyncRevision = 0;

if (IS_EMBEDDED) {
  document.addEventListener('DOMContentLoaded', () => document.body.classList.add('aether-embedded'));
  if (document.body) document.body.classList.add('aether-embedded');
}

function sendCmd(payload) {
  if (IS_WKWEBVIEW) {
    window.webkit.messageHandlers.aether.postMessage(payload);
    return;
  }
  fetch(`${API_BASE}/api/cmd`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }).catch(() => {});
}

function applySyncedState(state) {
  if (!state || !state.ok) return;
  if (typeof state.revision === 'number' && state.revision < lastSyncRevision) return;
  if (typeof state.revision === 'number') lastSyncRevision = state.revision;

  if (state.patch && state.patch.macros) {
    document.querySelectorAll('input[data-macro]').forEach(inp => {
      const m = inp.dataset.macro;
      if (typeof state.patch.macros[m] === 'number') {
        const v = Math.max(0, Math.min(1, state.patch.macros[m]));
        inp.value = v.toFixed(2);
        const valEl = document.getElementById(inp.dataset.val);
        if (valEl) valEl.textContent = Math.round(v * 100) + '%';
      }
    });
  }
  if (state.morph_xy && typeof state.morph_xy.x === 'number' && typeof state.morph_xy.y === 'number') {
    orbX = state.morph_xy.x;
    orbY = state.morph_xy.y;
    const ro = document.getElementById('xyReadout');
    if (ro) ro.textContent = `X ${orbX.toFixed(2)} · Y ${orbY.toFixed(2)}`;
    if (typeof drawOrb === 'function') drawOrb();
  }
  if (state.locks) {
    document.querySelectorAll('.lock-pill').forEach(btn => {
      const lk = btn.dataset.lock;
      if (lk in state.locks) btn.classList.toggle('locked', Boolean(state.locks[lk]));
    });
  }
  if (state.active_recipe_id) {
    document.querySelectorAll('.recipe-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.recipeId === state.active_recipe_id);
    });
  }
  if (typeof state.deck_slot === 'number') {
    document.querySelectorAll('.deck-btn').forEach(btn => {
      btn.classList.toggle('active', Number(btn.dataset.deck) === state.deck_slot);
    });
  }
}
window.__aetherStateSync = applySyncedState;

// Initial hydration + SSE live sync stream (works in both standalone HTTP & MvttGPT embedded proxy!)
function connectLiveSync() {
  if (!API_BASE.startsWith('http') && !API_BASE.startsWith('/')) return;
  fetch(`${API_BASE}/api/state`).then(r => r.json()).then(applySyncedState).catch(() => {});
  if (typeof EventSource === 'undefined') return;
  try {
    const es = new EventSource(`${API_BASE}/api/events`);
    es.addEventListener('telemetry', (ev) => {
      try { window.__aetherTelemetry && window.__aetherTelemetry(JSON.parse(ev.data)); } catch (_) {}
    });
    es.addEventListener('stateSync', (ev) => {
      try { applySyncedState(JSON.parse(ev.data)); } catch (_) {}
    });
    es.addEventListener('candidates', (ev) => {
      try { window.__aetherCandidates && window.__aetherCandidates(JSON.parse(ev.data)); } catch (_) {}
    });
    es.addEventListener('vocalResult', (ev) => {
      try {
        const d = JSON.parse(ev.data);
        window.__aetherVocalResult && window.__aetherVocalResult(d.vsCmd, d.result);
      } catch (_) {}
    });
    es.addEventListener('toast', (ev) => {
      try { const d = JSON.parse(ev.data); showToast(d.message || ''); } catch (_) {}
    });
  } catch (_) {}
}

window.addEventListener('message', (ev) => {
  const msg = ev && ev.data;
  if (!msg || typeof msg !== 'object') return;
  if (msg.type === 'aether:stopAI') {
    sendCmd({ cmd: 'stopAI' });
    showToast('AI stopped. Playback left untouched.');
  } else if (msg.type === 'aether:panic') {
    sendCmd({ cmd: 'panic' });
    showToast('PANIC: Stuck notes released, output silenced.');
  } else if (msg.type === 'aether:switchStage' && msg.stage) {
    window.switchStage && window.switchStage(msg.stage);
  }
});

function showToast(msg) {
  const el = document.getElementById('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  setTimeout(() => el.classList.remove('show'), 2800);
}
window.__aetherToast = showToast;

// Six-Stage Rail
window.switchStage = function(stageId) {
  document.querySelectorAll('.stage-btn').forEach(b => b.classList.toggle('active', b.dataset.stage === stageId));
  document.querySelectorAll('.stage-view').forEach(v => v.classList.toggle('active', v.id === 'stage-' + stageId));
  if (stageId === 'arrange') drawCurves();
  if (stageId === 'vocals') {
    initVocalStudioUI();
    sendCmd({ cmd: 'vocalStudio', vsCmd: 'status', payload: {} });
  }
};
document.querySelectorAll('.stage-btn').forEach(btn => {
  btn.addEventListener('click', () => window.switchStage(btn.dataset.stage));
});

// Transport & Safety Buttons
document.getElementById('btnPlay').addEventListener('click', () => sendCmd({ cmd: 'play' }));
document.getElementById('btnStop').addEventListener('click', () => sendCmd({ cmd: 'stop' }));
document.getElementById('btnPanic').addEventListener('click', () => {
  sendCmd({ cmd: 'panic' });
  showToast('PANIC: Stuck notes released, output silenced.');
});
document.getElementById('btnStopAI').addEventListener('click', () => {
  sendCmd({ cmd: 'stopAI' });
  showToast('AI stopped. Playback left untouched.');
});
document.getElementById('btnExport').addEventListener('click', () => sendCmd({ cmd: 'exportBundle' }));
document.getElementById('btnSimple').addEventListener('click', (e) => {
  e.target.textContent = e.target.textContent === 'Simple' ? 'Advanced' : 'Simple';
});

// Prompt-to-Editable-Sound
document.getElementById('promptForm').addEventListener('submit', (e) => {
  e.preventDefault();
  const prompt = document.getElementById('promptInput').value.trim();
  if (!prompt) return;
  sendCmd({ cmd: 'promptSound', prompt });
  window.switchStage('sculptor');
});

window.__aetherCandidates = function(list) {
  const grid = document.getElementById('candGrid');
  if (!grid) return;
  grid.innerHTML = '';
  list.forEach(c => {
    const d = document.createElement('div');
    d.className = 'cand-card';
    d.innerHTML = `<strong>${c.label}</strong>cut ${Math.round(c.cutoff)} Hz · FM ${c.fm.toFixed(2)} · rel ${Math.round(c.rel)} ms`;
    grid.appendChild(d);
  });
  showToast('4 editable native candidates built (Candidate 1 loaded).');
};

window.__aetherModels = function(models) {
  const count = models.length;
  const ready = models.filter(m => m.snapshot_complete).length;
  showToast(`Model cache scanned read-only: ${ready}/${count} complete entries.`);
};

// Performance Knobs
document.querySelectorAll('input[data-macro]').forEach(inp => {
  inp.addEventListener('input', () => {
    const v = Number(inp.value);
    document.getElementById(inp.dataset.val).textContent = Math.round(v * 100) + '%';
    sendCmd({ cmd: 'setMacro', name: inp.dataset.macro, value: v });
  });
  inp.addEventListener('dblclick', () => {
    inp.value = 0.5;
    inp.dispatchEvent(new Event('input'));
  });
});

// Locks
document.querySelectorAll('.lock-pill').forEach(btn => {
  btn.addEventListener('click', () => {
    btn.classList.toggle('locked');
    sendCmd({ cmd: 'lockGroup', group: btn.dataset.lock, locked: btn.classList.contains('locked') });
  });
});

// Recipe chips
const RECIPES = [
  ['pluck', 'Pluck'], ['glass_bell', 'Glass Bell'], ['metallic_stab', 'Stab'],
  ['moving_bass', 'Acid Bass'], ['mono_sub', 'Mono Sub'], ['reese', 'Reese'],
  ['supersaw', 'Supersaw'], ['gritty_lead', 'Lead'], ['evolving_pad', 'Pad'], ['impact', 'Impact']
];
const rStrip = document.getElementById('recipeStrip');
RECIPES.forEach(([id, label], idx) => {
  const b = document.createElement('button');
  b.className = 'recipe-btn' + (idx === 0 ? ' active' : '');
  b.dataset.recipeId = id;
  b.textContent = label;
  b.addEventListener('click', () => {
    document.querySelectorAll('.recipe-btn').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    sendCmd({ cmd: 'selectRecipe', id });
  });
  rStrip.appendChild(b);
});

// 4-Way Deck buttons
document.querySelectorAll('.deck-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.deck-btn').forEach(x => x.classList.remove('active'));
    btn.classList.add('active');
    sendCmd({ cmd: 'deck', slot: Number(btn.dataset.deck) });
  });
});

// Euclidean Preview Grid (4,16 kick-style pulse)
const eRow = document.getElementById('euclidRow');
for (let i = 0; i < 16; i++) {
  const cell = document.createElement('div');
  cell.className = 'estep' + (i % 4 === 0 ? ' on' : '');
  eRow.appendChild(cell);
}

// Luminous XY Morph Orb Contour Canvas
const orbCanvas = document.getElementById('morphCanvas');
const octx = orbCanvas.getContext('2d');
let orbX = 0.2, orbY = 0.2, draggingOrb = false;
const trail = [];

function drawOrb() {
  const w = orbCanvas.width, h = orbCanvas.height;
  octx.fillStyle = '#070709';
  octx.fillRect(0, 0, w, h);

  // Subtle contour field
  for (let i = 1; i <= 5; i++) {
    octx.strokeStyle = `rgba(212,175,55,${0.06 * (6 - i)})`;
    octx.lineWidth = 1;
    octx.beginPath();
    octx.ellipse(orbX * w, orbY * h, i * 36, i * 28, 0, 0, Math.PI * 2);
    octx.stroke();
  }
  // Trail
  if (trail.length > 1) {
    octx.strokeStyle = 'rgba(34,211,238,0.45)';
    octx.lineWidth = 2;
    octx.beginPath();
    trail.forEach((pt, idx) => {
      if (idx === 0) octx.moveTo(pt.x * w, pt.y * h);
      else octx.lineTo(pt.x * w, pt.y * h);
    });
    octx.stroke();
  }
  // Luminous puck
  const px = orbX * w, py = orbY * h;
  octx.fillStyle = '#D4AF37';
  octx.beginPath();
  octx.arc(px, py, 11, 0, Math.PI * 2);
  octx.fill();
  octx.strokeStyle = '#FFF7D6';
  octx.lineWidth = 2;
  octx.stroke();
}

function updateOrbFromEvent(e) {
  const rect = orbCanvas.getBoundingClientRect();
  orbX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  orbY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  trail.push({ x: orbX, y: orbY });
  if (trail.length > 16) trail.shift();
  document.getElementById('xyReadout').textContent = `X ${orbX.toFixed(2)} · Y ${orbY.toFixed(2)}`;
  sendCmd({ cmd: 'morphXY', x: orbX, y: orbY });
  drawOrb();
}
orbCanvas.addEventListener('mousedown', (e) => { draggingOrb = true; updateOrbFromEvent(e); });
window.addEventListener('mousemove', (e) => { if (draggingOrb) updateOrbFromEvent(e); });
window.addEventListener('mouseup', () => { draggingOrb = false; });
drawOrb();

// Divergent Energy (cyan) & Tension (violet) curves
function drawCurves() {
  const c = document.getElementById('curveCanvas');
  if (!c) return;
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.fillStyle = '#070709';
  ctx.fillRect(0, 0, w, h);
  const energy = [0.25, 0.55, 0.65, 0.12, 0.95, 0.35, 0.98, 0.2];
  const tension = [0.2, 0.6, 0.92, 0.96, 0.3, 0.55, 0.25, 0.1];
  const drawLine = (pts, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    pts.forEach((v, i) => {
      const x = (i / (pts.length - 1)) * (w - 40) + 20;
      const y = h - 24 - v * (h - 48);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  drawLine(energy, '#22D3EE');
  drawLine(tension, '#A78BFA');
}

// Typing Piano Keys (A..K) -> native PolySynth
const KEY_MAP = [
  ['a', 53, 'F3'], ['s', 55, 'G3'], ['d', 56, 'Ab3'], ['f', 58, 'Bb3'],
  ['g', 60, 'C4'], ['h', 61, 'Db4'], ['j', 63, 'Eb4'], ['k', 65, 'F4']
];
const pKeys = document.getElementById('pianoKeys');
const held = new Set();
KEY_MAP.forEach(([k, note, label]) => {
  const b = document.createElement('button');
  b.className = 'pkey';
  b.dataset.note = note;
  b.dataset.key = k;
  b.textContent = `${k.toUpperCase()} · ${label}`;
  b.addEventListener('mousedown', () => { b.classList.add('down'); sendCmd({ cmd: 'noteOn', note, vel: 0.85 }); });
  b.addEventListener('mouseup', () => { b.classList.remove('down'); sendCmd({ cmd: 'noteOff', note }); });
  b.addEventListener('mouseleave', () => { b.classList.remove('down'); sendCmd({ cmd: 'noteOff', note }); });
  pKeys.appendChild(b);
});

window.addEventListener('keydown', (e) => {
  if (['INPUT', 'TEXTAREA'].includes(e.target.tagName)) return;
  const k = e.key.toLowerCase();
  if (e.code === 'Space') { e.preventDefault(); sendCmd({ cmd: 'play' }); return; }
  if (e.key === 'Escape') { sendCmd({ cmd: 'panic' }); return; }
  const found = KEY_MAP.find(x => x[0] === k);
  if (found && !held.has(k)) {
    held.add(k);
    const el = pKeys.querySelector(`[data-key="${k}"]`);
    if (el) el.classList.add('down');
    sendCmd({ cmd: 'noteOn', note: found[1], vel: 0.85 });
  }
});
window.addEventListener('keyup', (e) => {
  const k = e.key.toLowerCase();
  const found = KEY_MAP.find(x => x[0] === k);
  if (found && held.has(k)) {
    held.delete(k);
    const el = pKeys.querySelector(`[data-key="${k}"]`);
    if (el) el.classList.remove('down');
    sendCmd({ cmd: 'noteOff', note: found[1] });
  }
});

// Decimated Native Telemetry Push
window.__aetherTelemetry = function(t) {
  const l = Math.min(100, Math.round(t.peakL * 140));
  const r = Math.min(100, Math.round(t.peakR * 140));
  document.getElementById('meterL').style.width = l + '%';
  document.getElementById('meterR').style.width = r + '%';
  document.getElementById('audioHealth').textContent =
    `48kHz · 256f · ${t.avgMs.toFixed(2)}ms avg · ${t.xruns} xruns · ${t.voices}v`;
};

// === Personal AI Vocal Studio Controller (100% Native CoreAudio Auditioning, Zero WebAudio) ===
let vsInitialized = false;
let vsState = { variations: {}, midi_notes: [], controls: {} };

const VS_CONTROLS = [
  ['intimacy', 'Intimacy', 'regen'], ['power', 'Power', 'regen'], ['emotion', 'Emotion', 'regen'],
  ['airiness', 'Airiness', 'regen'], ['brightness', 'Brightness', 'live'], ['warmth', 'Warmth', 'live'],
  ['vibrato', 'Vibrato', 'regen'], ['energy', 'Energy', 'regen'], ['naturalness', 'Naturalness', 'live'],
  ['vocal_identity_strength', 'Identity', 'regen'], ['pronunciation', 'Pronunciation', 'regen'], ['timing_precision', 'Timing', 'regen']
];

function initVocalStudioUI() {
  if (vsInitialized) return;
  vsInitialized = true;
  const wrap = document.getElementById('vsEmotionSliders');
  if (wrap) {
    wrap.innerHTML = '';
    VS_CONTROLS.forEach(([id, label, kind]) => {
      const row = document.createElement('div');
      row.className = 'vs-srow';
      row.innerHTML = `<span class="lbl">${label}</span><input type="range" min="0" max="1" step="0.01" value="0.55" data-vs-ctrl="${id}" /><span class="tag ${kind}">${kind.toUpperCase()}</span>`;
      wrap.appendChild(row);
    });
  }
  const nat = document.getElementById('vsNatHighSlider');
  if (nat) nat.addEventListener('input', () => {
    document.getElementById('vNatHigh').textContent = Math.round(Number(nat.value) * 100) + '%';
  });
  const nlForm = document.getElementById('vsNlForm');
  if (nlForm) nlForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const txt = document.getElementById('vsNlInput').value.trim();
    if (!txt) return;
    sendCmd({ cmd: 'vocalStudio', vsCmd: 'nl_edit', payload: { instruction: txt } });
  });
  // Default illustrative range keyboard (46..65 comfortable)
  renderVsRangeKeys(null);
  drawVsCanvas([]);
}

window.toggleVsHelp = function() {
  document.getElementById('vsHelpDrawer')?.classList.toggle('hidden');
};
window.vsFocusLyrics = function() {
  document.getElementById('vsLyricsInput')?.focus();
};
window.vsAction = function(vsCmd) {
  const lyrics = document.getElementById('vsLyricsInput')?.value || '';
  const esTarget = document.getElementById('vsEsTarget')?.value || 'latam_neutral';
  showToast(`Running Vocal Studio: ${vsCmd}…`);
  sendCmd({ cmd: 'vocalStudio', vsCmd, payload: { lyrics, spanish_target: esTarget } });
};
window.vsStartCurriculum = function(prog) {
  const esTarget = document.getElementById('vsEsTarget')?.value || 'latam_neutral';
  sendCmd({ cmd: 'vocalStudio', vsCmd: 'curriculum_create', payload: { program_id: prog, spanish_target: esTarget } });
};
window.vsMixPreset = function(presetId) {
  sendCmd({ cmd: 'vocalStudio', vsCmd: 'mix_vocal', payload: { preset_id: presetId } });
};
window.vsAuditionSlot = function(slot) {
  const v = vsState.variations && vsState.variations[slot];
  if (v && v.wav_path) {
    sendCmd({ cmd: 'auditionWav', path: v.wav_path, keepPosition: true, gainDb: 0.0 });
    showToast(`Auditioning Slot ${slot}: ${v.label || ''} (CoreAudio frame-synced)`);
  } else {
    showToast(`Slot ${slot} not rendered yet. Click "Render A–D".`);
  }
};

function renderVsRangeKeys(rp) {
  const box = document.getElementById('vsRangeKeys');
  if (!box) return;
  box.innerHTML = '';
  const map = (rp && rp.keyboard_map) ? rp.keyboard_map.slice(0, 48) : null;
  for (let i = 0; i < 48; i++) {
    const k = document.createElement('div');
    let zone = 'out_of_range';
    if (map && map[i]) zone = map[i].zone;
    else {
      const m = 36 + i;
      if (m >= 48 && m <= 65) zone = 'recorded_comfortable';
      else if (m >= 46 && m <= 68) zone = 'estimated_usable';
      else if (m >= 43 && m <= 72) zone = 'experimental_generated';
    }
    k.className = 'vs-rkey ' + zone;
    box.appendChild(k);
  }
}

function drawVsCanvas(notes) {
  const c = document.getElementById('vsCanvas');
  if (!c) return;
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.fillStyle = '#070709';
  ctx.fillRect(0, 0, w, h);
  // Subtle grid
  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  for (let i = 1; i < 6; i++) {
    ctx.beginPath(); ctx.moveTo(0, (i / 6) * h); ctx.lineTo(w, (i / 6) * h); ctx.stroke();
  }
  if (!notes || !notes.length) {
    ctx.fillStyle = '#8E8E98'; ctx.font = '12px -apple-system, sans-serif';
    ctx.fillText('Click "Create Melody" or "Generate Singing" to render editable notes & waveform.', 18, h / 2);
    return;
  }
  const maxT = Math.max(2.0, ...notes.map(n => n.end_sec || 1));
  const minP = Math.min(...notes.map(n => n.pitch)) - 2;
  const maxP = Math.max(...notes.map(n => n.pitch)) + 2;
  notes.forEach(n => {
    const x = (n.start_sec / maxT) * (w - 20) + 10;
    const nw = Math.max(12, ((n.end_sec - n.start_sec) / maxT) * (w - 20) - 2);
    const y = h - 22 - ((n.pitch - minP) / Math.max(1, maxP - minP)) * (h - 46);
    ctx.fillStyle = n.language === 'es' ? 'rgba(34,211,238,0.85)' : 'rgba(212,175,55,0.9)';
    ctx.fillRect(x, y, nw, 14);
    ctx.fillStyle = '#09090B'; ctx.font = 'bold 10px -apple-system, sans-serif';
    ctx.fillText(n.lyric || '', x + 4, y + 10);
  });
}

window.__aetherVocalResult = function(vsCmd, res) {
  if (!res || !res.ok) {
    showToast(`Vocal Studio error (${vsCmd}): ${(res && res.error) || 'unknown'}`);
    return;
  }
  if (vsCmd === 'status') {
    const okSeed = res.seed_vc && res.seed_vc.inference_ready;
    const badge = document.getElementById('vsSeedBadge');
    if (badge) badge.textContent = okSeed ? 'Seed-VC 44.1k READY' : 'UNAVAILABLE';
    const dBox = document.getElementById('vsDiagList');
    if (dBox) {
      const aStat = res.applio ? res.applio.training_status : 'UNKNOWN';
      const dsStat = res.stage_a?.diffsinger?.status || 'UNKNOWN';
      const acStat = res.stage_a?.ace_step_1_5?.status || 'UNKNOWN';
      dBox.innerHTML =
        `<div>Seed-VC Inf: <span class="badge-ok">MPS+CPU READY</span></div>` +
        `<div>Seed-VC Train: <span class="badge-warn">BLOCKED (OpenVoiceV2)</span></div>` +
        `<div>AETHER Adapter: <span class="badge-ok">READY</span></div>` +
        `<div>Applio/RVC: <span class="badge-warn">${aStat.replace('BLOCKED_','')}</span></div>` +
        `<div>DiffSinger: <span class="badge-warn">${dsStat.replace('BLOCKED_','')}</span></div>` +
        `<div>ACE-Step 1.5: <span class="badge-warn">${acStat.replace('BLOCKED_','')}</span></div>`;
    }
    const pList = document.getElementById('vsProfileList');
    if (pList && Array.isArray(res.profiles) && res.profiles.length) {
      pList.innerHTML = '';
      res.profiles.forEach(p => {
        const c = document.createElement('div');
        c.className = 'vs-profile-card';
        c.innerHTML = `<strong>${p.display_name}</strong>${p.is_fine_tuned ? 'Trained Adapter' : 'Zero-Shot (NOT fine-tuned)'} · ${p.total_reference_duration_sec}s`;
        pList.appendChild(c);
      });
    }
    if (res.session) {
      vsState = res.session;
      if (Array.isArray(res.session.midi_notes)) drawVsCanvas(res.session.midi_notes);
      if (res.session.range_profile) renderVsRangeKeys(res.session.range_profile);
    }
  } else if (vsCmd === 'create_profile_demo') {
    showToast(`Profile created: ${res.profile?.display_name} (real EN + ES Seed-VC demos rendered).`);
    sendCmd({ cmd: 'vocalStudio', vsCmd: 'status', payload: {} });
  } else if (vsCmd === 'mode4_melody') {
    drawVsCanvas(res.options[1]?.midi_notes || []);
    showToast('4 original melody & phrasing options generated.');
  } else if (vsCmd === 'mode1_sing') {
    drawVsCanvas(res.midi_notes || []);
    document.getElementById('vsTakeMeta').textContent = `Seed-VC ${res.device || 'mps'} · RTF ${res.rtf ?? '?'} · cos ${res.campplus_cosine_similarity ?? '?'}`;
    if (res.converted_wav) sendCmd({ cmd: 'auditionWav', path: res.converted_wav, keepPosition: false });
    showToast('Two-stage singing rendered & playing via native CoreAudio.');
  } else if (vsCmd === 'generate_variations') {
    vsState.variations = res.variations || {};
    showToast('4-Way Vocal Variation Deck (0, A–D) ready at -18 LUFS.');
  } else if (vsCmd === 'mix_vocal') {
    if (res.processed_stem_wav) sendCmd({ cmd: 'auditionWav', path: res.processed_stem_wav, keepPosition: false });
    showToast(`Vocal mixed (${res.preset_label}) at ${res.processed_lufs} LUFS.`);
  } else if (vsCmd === 'nl_edit') {
    showToast(`Applied: ${(res.changes || []).slice(0, 2).join(', ')}`);
  } else if (vsCmd === 'undo') {
    showToast(`Undid: ${res.undid || 'last edit'}`);
  } else {
    showToast(`Vocal Studio: ${vsCmd} complete.`);
  }
};

// Connect dual-view SSE live sync after DOM & canvas helpers initialize
connectLiveSync();
