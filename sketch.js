// ============================================================
//  DOUBLE PENDULUM  –  p5.js cinematic simulation
//  Chaotic motion with Velocity-Verlet integration
// ============================================================

// --- Simulation constants ---
const G_ACC = 9.81;           // real gravitational acceleration (m/s^2)
const PX_PER_M = 200;         // pixels per meter for display scaling
const DT = 1 / 60;            // real-time step (seconds, synced to 60fps)
const SUB_STEPS = 16;         // integration sub-steps per frame for stability
const TRAIL_LEN = 800;        // max trail points for tip
let speedMultiplier = 1;      // simulation speed (0.25x - 4x)

// --- Visual knobs ---
const BODY_GLOW_LAYERS = 6;
const SHOW_GRID_DEFAULT = true;
const SHOW_INFO = true;

// --- State ---
let pendulum = null;
let time = 0;
let paused = false;
let showTrails = true;
let showGrid = SHOW_GRID_DEFAULT;
let cam = { x: 0, y: 0, zoom: 1, targetZoom: 1 };

// --- Audio ---
let audioCtx = null;
let sfxEnabled = true;
let audioStarted = false;
let masterGain = null;
let ambientDrone = null;
let swingOsc1 = null;
let swingOsc2 = null;
let chaosOsc = null;

// --- Recording ---
let mediaRecorder = null;
let recordedChunks = [];
let isRecording = false;

// --- Presets ---
// Presets use real SI units: L in meters, m in kg
const PRESETS = [
  {
    name: "Classic Chaos",
    L1: 1.0, L2: 1.0, m1: 2.0, m2: 2.0,
    a1: Math.PI / 2, a2: Math.PI / 2,
    col1: [255, 100, 60], col2: [60, 160, 255],
  },
  {
    name: "Heavy Tip",
    L1: 0.8, L2: 1.2, m1: 1.0, m2: 4.0,
    a1: Math.PI * 0.75, a2: Math.PI * 0.5,
    col1: [120, 255, 120], col2: [255, 80, 180],
  },
  {
    name: "Near Flip",
    L1: 1.0, L2: 0.9, m1: 2.5, m2: 1.5,
    a1: Math.PI - 0.01, a2: Math.PI - 0.01,
    col1: [255, 200, 50], col2: [50, 200, 255],
  },
  {
    name: "Asymmetric",
    L1: 0.6, L2: 1.3, m1: 3.0, m2: 1.0,
    a1: Math.PI * 0.6, a2: Math.PI * 1.2,
    col1: [255, 160, 40], col2: [100, 180, 255],
  },
  {
    name: "Gentle Swing",
    L1: 1.2, L2: 1.0, m1: 2.0, m2: 2.0,
    a1: Math.PI * 0.3, a2: Math.PI * 0.15,
    col1: [255, 70, 70], col2: [70, 255, 200],
  },
];

let currentPreset = 0;

// ============================================================
//  Double Pendulum class (Lagrangian mechanics)
// ============================================================
class DoublePendulum {
  constructor(L1, L2, m1, m2, a1, a2, col1, col2) {
    this.L1 = L1;
    this.L2 = L2;
    this.m1 = m1;
    this.m2 = m2;
    this.a1 = a1;
    this.a2 = a2;
    this.a1_v = 0;
    this.a2_v = 0;
    this.col1 = col1;
    this.col2 = col2;
    this.trail = [];
    this.prevA1_v = 0;
    this.prevA2_v = 0;
  }

  // Compute angular accelerations from Lagrangian equations of motion
  computeAccelerations(a1, a2, a1_v, a2_v) {
    let { L1, L2, m1, m2 } = this;
    let g = G_ACC;
    let da = a1 - a2;
    let sinDa = Math.sin(da);
    let cosDa = Math.cos(da);

    let denom1 = L1 * (2 * m1 + m2 - m2 * Math.cos(2 * da));
    let num1 = -g * (2 * m1 + m2) * Math.sin(a1)
             - m2 * g * Math.sin(a1 - 2 * a2)
             - 2 * sinDa * m2 * (a2_v * a2_v * L2 + a1_v * a1_v * L1 * cosDa);
    let a1_a = num1 / denom1;

    let denom2 = L2 * (2 * m1 + m2 - m2 * Math.cos(2 * da));
    let num2 = 2 * sinDa * (
      a1_v * a1_v * L1 * (m1 + m2)
      + g * (m1 + m2) * Math.cos(a1)
      + a2_v * a2_v * L2 * m2 * cosDa
    );
    let a2_a = num2 / denom2;

    return { a1_a, a2_a };
  }

  step(dt) {
    // RK4 integration for stability with chaotic system
    let { a1, a2, a1_v, a2_v } = this;

    let k1 = this.computeAccelerations(a1, a2, a1_v, a2_v);
    let k1_a1v = a1_v, k1_a2v = a2_v;

    let k2 = this.computeAccelerations(
      a1 + 0.5 * dt * k1_a1v, a2 + 0.5 * dt * k1_a2v,
      a1_v + 0.5 * dt * k1.a1_a, a2_v + 0.5 * dt * k1.a2_a
    );
    let k2_a1v = a1_v + 0.5 * dt * k1.a1_a;
    let k2_a2v = a2_v + 0.5 * dt * k1.a2_a;

    let k3 = this.computeAccelerations(
      a1 + 0.5 * dt * k2_a1v, a2 + 0.5 * dt * k2_a2v,
      a1_v + 0.5 * dt * k2.a1_a, a2_v + 0.5 * dt * k2.a2_a
    );
    let k3_a1v = a1_v + 0.5 * dt * k2.a1_a;
    let k3_a2v = a2_v + 0.5 * dt * k2.a2_a;

    let k4 = this.computeAccelerations(
      a1 + dt * k3_a1v, a2 + dt * k3_a2v,
      a1_v + dt * k3.a1_a, a2_v + dt * k3.a2_a
    );

    this.a1_v += (dt / 6) * (k1.a1_a + 2 * k2.a1_a + 2 * k3.a1_a + k4.a1_a);
    this.a2_v += (dt / 6) * (k1.a2_a + 2 * k2.a2_a + 2 * k3.a2_a + k4.a2_a);

    this.a1 += (dt / 6) * (k1_a1v + 2 * k2_a1v + 2 * k3_a1v + (a1_v + dt * k4.a1_a));
    this.a2 += (dt / 6) * (k1_a2v + 2 * k2_a2v + 2 * k3_a2v + (a2_v + dt * k4.a2_a));
  }

  simulate() {
    let dt = DT / SUB_STEPS;
    this.prevA1_v = this.a1_v;
    this.prevA2_v = this.a2_v;
    for (let s = 0; s < SUB_STEPS; s++) {
      this.step(dt);
    }
    // Store trail for second bob (tip)
    let pos = this.getTipPos();
    this.trail.push({ x: pos.x2, y: pos.y2 });
    if (this.trail.length > TRAIL_LEN) this.trail.shift();
  }

  getTipPos() {
    // Return positions in pixels for rendering
    let x1 = this.L1 * PX_PER_M * Math.sin(this.a1);
    let y1 = this.L1 * PX_PER_M * Math.cos(this.a1);
    let x2 = x1 + this.L2 * PX_PER_M * Math.sin(this.a2);
    let y2 = y1 + this.L2 * PX_PER_M * Math.cos(this.a2);
    return { x1, y1, x2, y2 };
  }

  totalEnergy() {
    let { L1, L2, m1, m2, a1, a2, a1_v, a2_v } = this;
    let g = G_ACC;
    // Kinetic energy (SI: Joules)
    let v1sq = L1 * L1 * a1_v * a1_v;
    let v2sq = L1 * L1 * a1_v * a1_v + L2 * L2 * a2_v * a2_v
             + 2 * L1 * L2 * a1_v * a2_v * Math.cos(a1 - a2);
    let KE = 0.5 * m1 * v1sq + 0.5 * m2 * v2sq;
    // Potential energy (y-axis points down, reference at pivot)
    let y1 = -L1 * Math.cos(a1);
    let y2 = y1 - L2 * Math.cos(a2);
    let PE = m1 * g * y1 + m2 * g * y2;
    return { KE, PE, total: KE + PE };
  }

  draw() {
    let pos = this.getTipPos();

    // --- Rod 1 ---
    stroke(255, 255, 255, 80);
    strokeWeight(2);
    line(0, 0, pos.x1, pos.y1);

    // --- Rod 2 ---
    stroke(255, 255, 255, 60);
    strokeWeight(1.5);
    line(pos.x1, pos.y1, pos.x2, pos.y2);

    // --- Bob 1 glow ---
    noStroke();
    let r1 = map(this.m1, 0.5, 5, 8, 22);
    for (let i = BODY_GLOW_LAYERS; i >= 1; i--) {
      let t = i / BODY_GLOW_LAYERS;
      let r = r1 + i * (r1 * 0.7);
      let alpha = lerp(45, 3, t);
      fill(this.col1[0], this.col1[1], this.col1[2], alpha);
      ellipse(pos.x1, pos.y1, r * 2, r * 2);
    }
    fill(255, 255, 255, 230);
    ellipse(pos.x1, pos.y1, r1 * 1.1, r1 * 1.1);
    fill(this.col1[0], this.col1[1], this.col1[2], 200);
    ellipse(pos.x1, pos.y1, r1 * 2, r1 * 2);
    fill(255, 255, 255, 180);
    ellipse(pos.x1, pos.y1, r1 * 0.6, r1 * 0.6);

    // --- Bob 2 glow ---
    let r2 = map(this.m2, 0.5, 5, 8, 22);
    for (let i = BODY_GLOW_LAYERS; i >= 1; i--) {
      let t = i / BODY_GLOW_LAYERS;
      let r = r2 + i * (r2 * 0.7);
      let alpha = lerp(45, 3, t);
      fill(this.col2[0], this.col2[1], this.col2[2], alpha);
      ellipse(pos.x2, pos.y2, r * 2, r * 2);
    }
    fill(255, 255, 255, 230);
    ellipse(pos.x2, pos.y2, r2 * 1.1, r2 * 1.1);
    fill(this.col2[0], this.col2[1], this.col2[2], 200);
    ellipse(pos.x2, pos.y2, r2 * 2, r2 * 2);
    fill(255, 255, 255, 180);
    ellipse(pos.x2, pos.y2, r2 * 0.6, r2 * 0.6);

    // --- Pivot point ---
    fill(255, 255, 255, 100);
    noStroke();
    ellipse(0, 0, 8, 8);
  }

  drawTrail() {
    noFill();
    let len = this.trail.length;
    if (len < 2) return;
    for (let i = 1; i < len; i++) {
      let t = i / len;
      let alpha = t * 160;
      let weight = t * 3;
      stroke(this.col2[0], this.col2[1], this.col2[2], alpha);
      strokeWeight(weight);
      line(this.trail[i - 1].x, this.trail[i - 1].y, this.trail[i].x, this.trail[i].y);
    }
  }
}

// ============================================================
//  Camera – smooth follow center of pendulum motion
// ============================================================
function updateCamera() {
  if (!pendulum) return;
  let pos = pendulum.getTipPos();
  let cx = (pos.x1 + pos.x2) / 2;
  let cy = (pos.y1 + pos.y2) / 2;

  cam.x = lerp(cam.x, cx, 0.03);
  cam.y = lerp(cam.y, cy, 0.03);

  let maxReach = (pendulum.L1 + pendulum.L2) * PX_PER_M;
  let desiredZoom = min(width, height) / (maxReach * 3.0 + 100);
  desiredZoom = constrain(desiredZoom, 0.3, 2.5);
  cam.targetZoom = desiredZoom;
  cam.zoom = lerp(cam.zoom, cam.targetZoom, 0.02);
}

// ============================================================
//  UI Drawing
// ============================================================
function drawGrid() {
  let gridSize = 100;
  let alpha = 20;
  stroke(255, alpha);
  strokeWeight(0.5);

  let halfW = (width / 2) / cam.zoom;
  let halfH = (height / 2) / cam.zoom;
  let startX = floor((cam.x - halfW) / gridSize) * gridSize;
  let endX = ceil((cam.x + halfW) / gridSize) * gridSize;
  let startY = floor((cam.y - halfH) / gridSize) * gridSize;
  let endY = ceil((cam.y + halfH) / gridSize) * gridSize;

  for (let x = startX; x <= endX; x += gridSize) {
    line(x, startY, x, endY);
  }
  for (let y = startY; y <= endY; y += gridSize) {
    line(startX, y, endX, y);
  }
}

function drawHUD() {
  resetMatrix();

  fill(255, 255, 255, 200);
  noStroke();
  textFont("monospace");
  textSize(22);
  textAlign(LEFT, TOP);
  text("DOUBLE PENDULUM", 30, 25);

  textSize(14);
  fill(255, 255, 255, 120);
  text(`Preset: ${PRESETS[currentPreset].name}`, 30, 55);

  textSize(13);
  fill(255, 255, 255, 100);
  text(`t = ${time.toFixed(1)}`, 30, 78);

  // Pendulum info
  let yOff = 108;
  if (pendulum) {
    let p = PRESETS[currentPreset];

    // Bob 1
    fill(pendulum.col1[0], pendulum.col1[1], pendulum.col1[2], 200);
    ellipse(45, yOff + 7, 10, 10);
    fill(255, 255, 255, 150);
    textSize(12);
    text(`m1=${p.m1}kg  L1=${p.L1}m  w1=${pendulum.a1_v.toFixed(2)} rad/s`, 58, yOff);
    yOff += 22;

    // Bob 2
    fill(pendulum.col2[0], pendulum.col2[1], pendulum.col2[2], 200);
    ellipse(45, yOff + 7, 10, 10);
    fill(255, 255, 255, 150);
    text(`m2=${p.m2}kg  L2=${p.L2}m  w2=${pendulum.a2_v.toFixed(2)} rad/s`, 58, yOff);
    yOff += 22;

    // Energy
    let e = pendulum.totalEnergy();
    fill(255, 255, 255, 80);
    textSize(11);
    text(`Energy: ${e.total.toFixed(1)}J  (KE: ${e.KE.toFixed(1)}J  PE: ${e.PE.toFixed(1)}J)`, 30, yOff + 10);
  }

  // Buttons drawn separately
  drawButtons();

  // Recording indicator
  if (isRecording) {
    textAlign(RIGHT, TOP);
    let pulse = 200 + Math.sin(frameCount * 0.1) * 55;
    fill(255, 40, 40, pulse);
    noStroke();
    ellipse(width - 35, 30, 14, 14);
    fill(255, 255, 255, 180);
    textSize(13);
    text("REC", width - 48, 22);
  }

  if (paused) {
    textAlign(CENTER, CENTER);
    textSize(28);
    fill(255, 255, 255, 150);
    text("PAUSED", width / 2, height / 2);
  }
}

// ============================================================
//  Button UI
// ============================================================
const BTN_H = 28;
const BTN_GAP = 4;
const BTN_Y_OFF = 48;

function getButtons() {
  return [
    { label: paused ? "PLAY" : "PAUSE", action: () => { paused = !paused; }, w: 46 },
    { label: "RESET", action: () => { loadPreset(currentPreset); }, w: 44 },
    { label: "1", action: () => loadPreset(0), w: 24, hi: currentPreset === 0 },
    { label: "2", action: () => loadPreset(1), w: 24, hi: currentPreset === 1 },
    { label: "3", action: () => loadPreset(2), w: 24, hi: currentPreset === 2 },
    { label: "4", action: () => loadPreset(3), w: 24, hi: currentPreset === 3 },
    { label: "5", action: () => loadPreset(4), w: 24, hi: currentPreset === 4 },
    { label: "TRAIL", action: () => { showTrails = !showTrails; }, w: 42, hi: showTrails },
    { label: "GRID", action: () => { showGrid = !showGrid; }, w: 38, hi: showGrid },
    { label: "SFX", action: () => { sfxEnabled = !sfxEnabled; if (masterGain) masterGain.gain.value = sfxEnabled ? 0.35 : 0; }, w: 34, hi: sfxEnabled },
    { label: "-", action: () => { speedMultiplier = max(speedMultiplier / 2, 0.25); }, w: 24 },
    { label: `${speedMultiplier}x`, action: () => {}, w: 38 },
    { label: "+", action: () => { speedMultiplier = min(speedMultiplier * 2, 4); }, w: 24 },
    { label: isRecording ? "STOP" : "REC", action: () => { if (isRecording) stopRecording(); else startRecording(); }, w: 38, hi: isRecording },
  ];
}

function drawButtons() {
  resetMatrix();
  let btns = getButtons();
  let totalW = btns.reduce((s, b) => s + b.w + BTN_GAP, -BTN_GAP);
  let sx = (width - totalW) / 2;
  let y = height - BTN_Y_OFF;

  noStroke();
  fill(10, 12, 25, 190);
  rect(sx - 10, y - 6, totalW + 20, BTN_H + 12, 8);

  let x = sx;
  textFont("monospace");
  textSize(10);
  textAlign(CENTER, CENTER);

  for (let b of btns) {
    if (b.hi) {
      fill(255, 255, 255, 25);
      stroke(255, 255, 255, 60);
    } else {
      fill(255, 255, 255, 8);
      stroke(255, 255, 255, 25);
    }
    strokeWeight(1);
    rect(x, y, b.w, BTN_H, 4);

    noStroke();
    fill(255, 255, 255, b.hi ? 200 : 130);
    text(b.label, x + b.w / 2, y + BTN_H / 2);
    x += b.w + BTN_GAP;
  }
}

function handleButtonClick(mx, my) {
  if (!audioStarted) initAudio();
  let btns = getButtons();
  let totalW = btns.reduce((s, b) => s + b.w + BTN_GAP, -BTN_GAP);
  let sx = (width - totalW) / 2;
  let y = height - BTN_Y_OFF;
  let x = sx;
  for (let b of btns) {
    if (mx >= x && mx <= x + b.w && my >= y && my <= y + BTN_H) {
      b.action();
      return true;
    }
    x += b.w + BTN_GAP;
  }
  return false;
}

// ============================================================
//  Recording (MediaRecorder API)
// ============================================================
function startRecording() {
  let stream = document.querySelector('canvas').captureStream(60);
  mediaRecorder = new MediaRecorder(stream, {
    mimeType: 'video/webm;codecs=vp9',
    videoBitsPerSecond: 8000000
  });
  recordedChunks = [];
  mediaRecorder.ondataavailable = (e) => {
    if (e.data.size > 0) recordedChunks.push(e.data);
  };
  mediaRecorder.onstop = () => {
    let blob = new Blob(recordedChunks, { type: 'video/webm' });
    let url = URL.createObjectURL(blob);
    let a = document.createElement('a');
    a.href = url;
    a.download = `DoublePendulum_${PRESETS[currentPreset].name.replace(/\s+/g, '_')}_${Date.now()}.webm`;
    a.click();
    URL.revokeObjectURL(url);
  };
  mediaRecorder.start();
  isRecording = true;
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state !== 'inactive') {
    mediaRecorder.stop();
  }
  isRecording = false;
}

// ============================================================
//  Audio System (Web Audio API – procedural)
// ============================================================
function initAudio() {
  if (audioStarted) return;
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  audioStarted = true;

  masterGain = audioCtx.createGain();
  masterGain.gain.value = 0.35;
  masterGain.connect(audioCtx.destination);

  // --- Ambient space drone ---
  ambientDrone = createDrone();

  // --- Swing oscillator for bob 1 (maps angular velocity to pitch) ---
  swingOsc1 = createSwingOsc(55, [255, 100, 60]);
  swingOsc2 = createSwingOsc(73.4, [60, 160, 255]);

  // --- Chaos resonance oscillator (maps energy to eerie tone) ---
  chaosOsc = createChaosOsc();
}

function createDrone() {
  let droneGain = audioCtx.createGain();
  droneGain.gain.value = 0.06;
  let filter = audioCtx.createBiquadFilter();
  filter.type = "lowpass";
  filter.frequency.value = 160;
  filter.Q.value = 1;
  filter.connect(droneGain);
  droneGain.connect(masterGain);

  [30, 30.15, 45, 60.1].forEach((freq) => {
    let osc = audioCtx.createOscillator();
    osc.type = "sawtooth";
    osc.frequency.value = freq;
    osc.connect(filter);
    osc.start();
  });

  let lfo = audioCtx.createOscillator();
  lfo.type = "sine";
  lfo.frequency.value = 0.06;
  let lfoGain = audioCtx.createGain();
  lfoGain.gain.value = 50;
  lfo.connect(lfoGain);
  lfoGain.connect(filter.frequency);
  lfo.start();

  return { filter, droneGain };
}

function createSwingOsc(baseFreq) {
  let osc = audioCtx.createOscillator();
  osc.type = "sine";
  osc.frequency.value = baseFreq;
  let filter = audioCtx.createBiquadFilter();
  filter.type = "lowpass";
  filter.frequency.value = 300;
  filter.Q.value = 4;
  let g = audioCtx.createGain();
  g.gain.value = 0;
  osc.connect(filter);
  filter.connect(g);
  g.connect(masterGain);
  osc.start();
  return { osc, gain: g, filter, baseFreq };
}

function createChaosOsc() {
  let osc = audioCtx.createOscillator();
  osc.type = "triangle";
  osc.frequency.value = 40;
  let filter = audioCtx.createBiquadFilter();
  filter.type = "lowpass";
  filter.frequency.value = 100;
  filter.Q.value = 8;
  let g = audioCtx.createGain();
  g.gain.value = 0;
  osc.connect(filter);
  filter.connect(g);
  g.connect(masterGain);
  osc.start();
  return { osc, gain: g, filter };
}

function updateAudio() {
  if (!audioStarted || !sfxEnabled || paused) return;
  let now = audioCtx.currentTime;

  // Swing oscillator 1: maps angular velocity of bob 1
  let speed1 = Math.abs(pendulum.a1_v);
  let vol1 = constrain(map(speed1, 0, 5, 0, 0.1), 0, 0.1);
  swingOsc1.gain.gain.linearRampToValueAtTime(vol1, now + 0.05);
  swingOsc1.osc.frequency.linearRampToValueAtTime(swingOsc1.baseFreq + speed1 * 40, now + 0.05);
  swingOsc1.filter.frequency.linearRampToValueAtTime(150 + speed1 * 300, now + 0.05);

  // Swing oscillator 2: maps angular velocity of bob 2
  let speed2 = Math.abs(pendulum.a2_v);
  let vol2 = constrain(map(speed2, 0, 8, 0, 0.12), 0, 0.12);
  swingOsc2.gain.gain.linearRampToValueAtTime(vol2, now + 0.05);
  swingOsc2.osc.frequency.linearRampToValueAtTime(swingOsc2.baseFreq + speed2 * 25, now + 0.05);
  swingOsc2.filter.frequency.linearRampToValueAtTime(150 + speed2 * 250, now + 0.05);

  // Chaos oscillator: gets louder when angular velocity changes rapidly (chaotic regime)
  let dw1 = Math.abs(pendulum.a1_v - pendulum.prevA1_v);
  let dw2 = Math.abs(pendulum.a2_v - pendulum.prevA2_v);
  let chaosLevel = constrain(map(dw1 + dw2, 0, 2, 0, 0.15), 0, 0.15);
  chaosOsc.gain.gain.linearRampToValueAtTime(chaosLevel, now + 0.08);
  chaosOsc.osc.frequency.linearRampToValueAtTime(35 + (dw1 + dw2) * 20, now + 0.08);
  chaosOsc.filter.frequency.linearRampToValueAtTime(60 + chaosLevel * 600, now + 0.08);
}

function playImpact() {
  if (!audioStarted || !sfxEnabled) return;
  let now = audioCtx.currentTime;

  // Percussive boom
  let osc = audioCtx.createOscillator();
  osc.type = "sine";
  osc.frequency.setValueAtTime(80, now);
  osc.frequency.exponentialRampToValueAtTime(25, now + 0.4);
  let g = audioCtx.createGain();
  g.gain.setValueAtTime(0.3, now);
  g.gain.exponentialRampToValueAtTime(0.001, now + 0.5);
  osc.connect(g);
  g.connect(masterGain);
  osc.start(now);
  osc.stop(now + 0.5);

  // Noise burst
  let bufferSize = audioCtx.sampleRate * 0.15;
  let noiseBuffer = audioCtx.createBuffer(1, bufferSize, audioCtx.sampleRate);
  let data = noiseBuffer.getChannelData(0);
  for (let s = 0; s < bufferSize; s++) data[s] = (Math.random() * 2 - 1) * 0.5;
  let noise = audioCtx.createBufferSource();
  noise.buffer = noiseBuffer;
  let nf = audioCtx.createBiquadFilter();
  nf.type = "lowpass";
  nf.frequency.value = 200;
  let ng = audioCtx.createGain();
  ng.gain.setValueAtTime(0.15, now);
  ng.gain.exponentialRampToValueAtTime(0.001, now + 0.2);
  noise.connect(nf);
  nf.connect(ng);
  ng.connect(masterGain);
  noise.start(now);
  noise.stop(now + 0.2);
}

// ============================================================
//  Setup & Draw
// ============================================================
function setup() {
  createCanvas(windowWidth, windowHeight);
  pixelDensity(1);
  loadPreset(currentPreset);
}

function loadPreset(index) {
  currentPreset = index;
  let p = PRESETS[index];
  pendulum = new DoublePendulum(p.L1, p.L2, p.m1, p.m2, p.a1, p.a2, p.col1, p.col2);
  time = 0;
  cam.x = 0;
  cam.y = 0;
  cam.zoom = 1;
  cam.targetZoom = 1;
  playImpact();
}

function draw() {
  background(5, 5, 15);

  if (!paused) {
    for (let i = 0; i < speedMultiplier; i++) {
      pendulum.simulate();
      time += DT;
    }
    updateAudio();
  }

  updateCamera();

  // Camera transform – pivot at top-center
  translate(width / 2, height * 0.3);
  scale(cam.zoom);
  translate(-cam.x, -cam.y);

  // Grid
  if (showGrid) drawGrid();

  // Trail
  if (showTrails) pendulum.drawTrail();

  // Pendulum
  pendulum.draw();

  // HUD
  drawHUD();
}

// ============================================================
//  Input
// ============================================================
function keyPressed() {
  if (!audioStarted) initAudio();

  if (key === " ") paused = !paused;
  if (key === "r" || key === "R") loadPreset(currentPreset);
  if (key === "t" || key === "T") showTrails = !showTrails;
  if (key === "g" || key === "G") showGrid = !showGrid;
  if (key === "m" || key === "M") {
    sfxEnabled = !sfxEnabled;
    if (masterGain) masterGain.gain.value = sfxEnabled ? 0.35 : 0;
  }
  if (key === "=" || key === "+") speedMultiplier = min(speedMultiplier * 2, 4);
  if (key === "-" || key === "_") speedMultiplier = max(speedMultiplier / 2, 0.25);
  if (key === "v" || key === "V") {
    if (isRecording) stopRecording();
    else startRecording();
  }
  if (key >= "1" && key <= "5") loadPreset(int(key) - 1);
}

function mousePressed() {
  if (!audioStarted) initAudio();
  handleButtonClick(mouseX, mouseY);
}

function windowResized() {
  resizeCanvas(windowWidth, windowHeight);
}
