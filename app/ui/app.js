// AETHER DAW 3 Frontend Controller — Zero WebAudio! 100% Native C++20 CoreAudio Engine.
function sendCmd(payload) {
  if (window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.aether) {
    window.webkit.messageHandlers.aether.postMessage(payload);
  }
}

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
