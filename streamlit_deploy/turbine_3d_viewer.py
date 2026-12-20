"""
Rüzgâr Türbini 3B Hareketli Görselleştirme Bileşeni (Sıfır Dış Bağımlılık)
HTML5 Canvas üzerinde gerçek 3B perspektif projeksiyon, Z-sıralama (painter's algorithm),
yönlü aydınlatma, eksensel kanat açısı (pitch/feather) dönüşü, yarı saydam nasel içinde
ısınan mekanik disk fren + kaliper animasyonu ve rüzgâr hızına bağlı akış çizgileri sunar.
"""

from __future__ import annotations

import json
import numpy as np

from simulation_engine import SimulationConfig, TurbineParams


def render_turbine_3d_html(
    res: dict,
    cfg: SimulationConfig,
    params: TurbineParams,
    mode_label: str,
) -> str:
    """Simülasyon sonucunu etkileşimli 3B HTML5 Canvas bileşenine dönüştürür."""
    t_arr = np.asarray(res["t"], dtype=float)
    n_total = len(t_arr)
    target_n = min(n_total, 240)
    idx = np.linspace(0, n_total - 1, target_n).round().astype(int)

    data = {
        "t": [round(float(x), 3) for x in t_arr[idx]],
        "rpm": [round(float(x), 3) for x in np.asarray(res["rpm"], dtype=float)[idx]],
        "rpm_ref": [round(float(x), 3) for x in np.asarray(res["rpm_ref"], dtype=float)[idx]],
        "beta": [round(float(x), 2) for x in np.asarray(res["beta_deg"], dtype=float)[idx]],
        "brake_knm": [round(float(x), 1) for x in np.asarray(res["t_brake_knm"], dtype=float)[idx]],
        "wind": [round(float(x), 2) for x in np.asarray(res["v_wind"], dtype=float)[idx]],
        "aero_knm": [round(float(x), 1) for x in np.asarray(res["t_aero_knm"], dtype=float)[idx]],
        "t_end": round(float(t_arr[-1]), 2),
        "t_brake_max_knm": round(float(params.T_brake_max / 1000.0), 1),
        "rpm_emerg": round(float(params.rpm_emerg), 2),
        "rpm_rated": round(float(params.rpm_rated), 2),
        "mode": str(cfg.mode),
        "mode_label": str(mode_label),
        "inertia_e6": round(float(params.J / 1.0e6), 2),
        "apply_gust": bool(cfg.apply_gust),
        "gust_start": round(float(cfg.gust_start), 2),
        "gust_end": round(float(cfg.gust_start + cfg.gust_duration), 2),
        "wind_base": round(float(cfg.wind_speed), 2),
    }

    payload_json = json.dumps(data, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%; overflow: hidden;
    background: #0E1117; color: #F1F5F9;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .card {{
    display: flex; flex-direction: column;
    height: 585px; width: 100%;
    background: linear-gradient(180deg, #111827 0%, #0B1120 100%);
    border: 1px solid #263042; border-radius: 12px;
    overflow: hidden;
  }}
  .topbar {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 12px; background: rgba(15, 23, 42, 0.92);
    border-bottom: 1px solid #1E293B; gap: 8px;
  }}
  .title {{
    font-size: 13px; font-weight: 600; color: #E2E8F0;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  .sub {{ font-size: 10.5px; color: #94A3B8; margin-top: 1px; }}
  .cam-group {{ display: flex; gap: 4px; flex-shrink: 0; }}
  .btn {{
    background: #1E293B; color: #CBD5E1; border: 1px solid #334155;
    border-radius: 6px; padding: 4px 8px; font-size: 11px;
    cursor: pointer; transition: all 0.15s ease;
  }}
  .btn:hover {{ background: #334155; color: #FFFFFF; }}
  .btn.active {{ background: #0284C7; border-color: #38BDF8; color: #FFFFFF; }}
  .btn-play {{ background: #059669; border-color: #10B981; color: #FFFFFF; font-weight: 600; min-width: 68px; }}
  .btn-play.paused {{ background: #2563EB; border-color: #60A5FA; }}
  .stage {{
    position: relative; flex: 1; min-height: 0; width: 100%; cursor: grab;
  }}
  .stage:active {{ cursor: grabbing; }}
  canvas {{ display: block; width: 100%; height: 100%; }}
  .hud-left {{
    position: absolute; top: 8px; left: 10px; pointer-events: none;
    display: flex; flex-direction: column; gap: 4px;
  }}
  .hud-right {{
    position: absolute; top: 8px; right: 10px; pointer-events: none;
    display: flex; flex-direction: column; gap: 5px; align-items: flex-end;
  }}
  .pill {{
    background: rgba(15, 23, 42, 0.78); border: 1px solid rgba(71, 85, 105, 0.6);
    border-radius: 7px; padding: 4px 8px; font-size: 11px; line-height: 1.25;
    backdrop-filter: blur(4px);
  }}
  .pill b {{ color: #F8FAFC; font-variant-numeric: tabular-nums; }}
  .pill.alert {{
    background: rgba(159, 18, 57, 0.88); border-color: #FB7185; color: #FFE4E6;
    animation: pulse 0.9s infinite alternate;
  }}
  .pill.gust {{
    background: rgba(180, 83, 9, 0.86); border-color: #FBBF24; color: #FEF3C7;
  }}
  @keyframes pulse {{
    from {{ opacity: 0.78; }}
    to {{ opacity: 1.0; }}
  }}
  .bars {{
    position: absolute; bottom: 8px; left: 10px; right: 10px;
    display: flex; gap: 10px; pointer-events: none;
  }}
  .bar-box {{
    flex: 1; background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(71, 85, 105, 0.5); border-radius: 7px;
    padding: 5px 8px;
  }}
  .bar-label {{
    display: flex; justify-content: space-between; font-size: 10px; color: #CBD5E1;
    margin-bottom: 3px; font-variant-numeric: tabular-nums;
  }}
  .bar-track {{
    height: 6px; width: 100%; background: #1E293B; border-radius: 4px; overflow: hidden;
  }}
  .bar-fill {{ height: 100%; width: 0%; border-radius: 4px; transition: width 0.04s linear; }}
  .controls {{
    padding: 8px 12px 10px 12px; background: rgba(15, 23, 42, 0.96);
    border-top: 1px solid #1E293B; display: flex; flex-direction: column; gap: 6px;
  }}
  .row {{
    display: flex; align-items: center; gap: 8px;
  }}
  .time-lbl {{
    font-size: 11px; color: #E2E8F0; min-width: 82px; text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  input[type=range] {{
    flex: 1; accent-color: #38BDF8; cursor: pointer; height: 5px;
  }}
  .hint {{
    font-size: 10px; color: #64748B; margin-left: auto; white-space: nowrap;
  }}
  .legend {{
    display: flex; gap: 10px; font-size: 10px; color: #94A3B8; flex-wrap: wrap;
  }}
  .dot {{
    display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; vertical-align: middle;
  }}
</style>
</head>
<body>
<div class="card">
  <div class="topbar">
    <div style="min-width:0;">
      <div class="title">3B Canlı Rüzgâr Türbini Modeli</div>
      <div class="sub">{mode_label} | J = {data["inertia_e6"]:.1f}×10⁶ kg·m²</div>
    </div>
    <div class="cam-group">
      <button class="btn active" id="camPersp" onclick="setCamera('persp')">3B</button>
      <button class="btn" id="camFront" onclick="setCamera('front')">Ön</button>
      <button class="btn" id="camSide" onclick="setCamera('side')">Yan (Fren)</button>
    </div>
  </div>

  <div class="stage" id="stage">
    <canvas id="cv"></canvas>
    <div class="hud-left">
      <div class="pill">Zaman: <b id="hudT">0.00 s</b></div>
      <div class="pill">Rotor Hızı: <b id="hudRpm">0.00 RPM</b></div>
      <div class="pill">Rüzgâr: <b id="hudWind">0.0 m/s</b></div>
    </div>
    <div class="hud-right">
      <div class="pill" id="hudStatus">Durum: Normal</div>
      <div class="pill gust" id="hudGust" style="display:none;">FIRTINA AKTİF</div>
      <div class="pill">Aero Tork: <b id="hudAero">0.0 kN·m</b></div>
    </div>
    <div class="bars">
      <div class="bar-box">
        <div class="bar-label">
          <span>Kanat Açısı β (Bayraklama)</span>
          <b id="lblBeta">0.0°</b>
        </div>
        <div class="bar-track"><div class="bar-fill" id="barBeta" style="background:linear-gradient(90deg,#38BDF8,#0EA5E9);"></div></div>
      </div>
      <div class="bar-box">
        <div class="bar-label">
          <span>Mekanik Disk Fren</span>
          <b id="lblBrake">0.0 kN·m</b>
        </div>
        <div class="bar-track"><div class="bar-fill" id="barBrake" style="background:linear-gradient(90deg,#F59E0B,#EF4444);"></div></div>
      </div>
    </div>
  </div>

  <div class="controls">
    <div class="row">
      <button class="btn btn-play" id="btnPlay" onclick="togglePlay()">Duraklat</button>
      <button class="btn" onclick="resetSim()">Başa Sar</button>
      <button class="btn" id="spdBtn" onclick="cycleSpeed()">1× Hız</button>
      <input type="range" id="timeSlider" min="0" max="1000" value="0" />
      <div class="time-lbl" id="lblTime">0.0 / {data["t_end"]:.1f} s</div>
    </div>
    <div class="row" style="justify-content:space-between;">
      <div class="legend">
        <span><i class="dot" style="background:#38BDF8;"></i>Rüzgâr Akışı</span>
        <span><i class="dot" style="background:#F59E0B;"></i>Fırtına</span>
        <span><i class="dot" style="background:#EF4444;"></i>Fren Diski Isınması</span>
        <span><i class="dot" style="background:#E2E8F0;"></i>Kanat Yüzü (β)</span>
      </div>
      <div class="hint">Sürükle: döndür</div>
    </div>
  </div>
</div>

<script>
const SIM = {payload_json};
const N = SIM.t.length;
const T_END = SIM.t_end || 1;

const canvas = document.getElementById('cv');
const ctx = canvas.getContext('2d');
const stage = document.getElementById('stage');

let W = 400, H = 400, dpr = 1;
function resize() {{
  const rect = stage.getBoundingClientRect();
  dpr = window.devicePixelRatio || 1;
  W = Math.max(200, rect.width);
  H = Math.max(200, rect.height);
  canvas.width = Math.floor(W * dpr);
  canvas.height = Math.floor(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}}
resize();
window.addEventListener('resize', resize);

// Kamera durumu (küresel açı: yaw, pitch)
let camYaw = -0.58;
let camPitch = 0.22;
let camZoom = 1.0;

function setCamera(preset) {{
  document.getElementById('camPersp').classList.toggle('active', preset === 'persp');
  document.getElementById('camFront').classList.toggle('active', preset === 'front');
  document.getElementById('camSide').classList.toggle('active', preset === 'side');
  if (preset === 'persp') {{ camYaw = -0.58; camPitch = 0.22; camZoom = 1.0; }}
  else if (preset === 'front') {{ camYaw = 0.0; camPitch = 0.06; camZoom = 1.06; }}
  else {{ camYaw = -1.32; camPitch = 0.14; camZoom = 1.24; }}
}}

let dragging = false, lastX = 0, lastY = 0;
stage.addEventListener('pointerdown', (e) => {{
  dragging = true; lastX = e.clientX; lastY = e.clientY;
  stage.setPointerCapture(e.pointerId);
}});
stage.addEventListener('pointermove', (e) => {{
  if (!dragging) return;
  const dx = e.clientX - lastX;
  const dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  camYaw += dx * 0.009;
  camPitch = Math.max(-0.28, Math.min(0.85, camPitch + dy * 0.007));
  document.getElementById('camPersp').classList.remove('active');
  document.getElementById('camFront').classList.remove('active');
  document.getElementById('camSide').classList.remove('active');
}});
stage.addEventListener('pointerup', () => {{ dragging = false; }});
stage.addEventListener('pointercancel', () => {{ dragging = false; }});

// Oynatma durumu
let playing = true;
let speedMult = 1.0;
const speeds = [0.5, 1.0, 2.0, 4.0];
let speedIdx = 1;
let simTime = 0.0;
let rotorAngle = 0.0;
let lastFrame = performance.now();

const slider = document.getElementById('timeSlider');
const btnPlay = document.getElementById('btnPlay');
slider.addEventListener('input', () => {{
  const frac = parseFloat(slider.value) / 1000.0;
  simTime = frac * T_END;
}});

function togglePlay() {{
  playing = !playing;
  btnPlay.textContent = playing ? 'Duraklat' : 'Oynat';
  btnPlay.classList.toggle('paused', !playing);
}}
function resetSim() {{
  simTime = 0.0;
  rotorAngle = 0.0;
  slider.value = 0;
  if (!playing) togglePlay();
}}
function cycleSpeed() {{
  speedIdx = (speedIdx + 1) % speeds.length;
  speedMult = speeds[speedIdx];
  document.getElementById('spdBtn').textContent = speedMult + '× Hız';
}}

function sampleSim(t) {{
  const clamped = Math.max(0, Math.min(T_END, t));
  const f = (clamped / T_END) * (N - 1);
  const i0 = Math.floor(f);
  const i1 = Math.min(N - 1, i0 + 1);
  const a = f - i0;
  const lerp = (arr) => arr[i0] + (arr[i1] - arr[i0]) * a;
  return {{
    t: clamped,
    rpm: lerp(SIM.rpm),
    rpm_ref: lerp(SIM.rpm_ref),
    beta: lerp(SIM.beta),
    brake: lerp(SIM.brake_knm),
    wind: lerp(SIM.wind),
    aero: lerp(SIM.aero_knm),
  }};
}}

// 3B parçacıklar (rüzgâr akış çizgileri: -Z -> +Z yönünde akar; ön yüz +Z tarafında)
const WIND_COUNT = 36;
const particles = [];
for (let i = 0; i < WIND_COUNT; i++) {{
  particles.push({{
    x: (Math.random() - 0.5) * 4.4,
    y: -0.9 + Math.random() * 3.1,
    z: (Math.random() - 0.5) * 4.8,
    len: 0.35 + Math.random() * 0.45,
    alpha: 0.28 + Math.random() * 0.45,
  }});
}}

// 3B koordinat sistemi: merkez (0,0,0) = göbek (hub) merkezi
// +X sağ, +Y yukarı, +Z ön (rüzgârın geldiği yön; rüzgâr +Z'den -Z'ye eser)
function project(p) {{
  // Y ekseni etrafında yaw
  const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
  const x1 = p.x * cy - p.z * sy;
  const z1 = p.x * sy + p.z * cy;
  const y1 = p.y;

  // X ekseni etrafında pitch
  const cp = Math.cos(camPitch), sp = Math.sin(camPitch);
  const y2 = y1 * cp - z1 * sp;
  const z2 = y1 * sp + z1 * cp;
  const x2 = x1;

  // Merkez kaydırması: göbek biraz yukarıda dursun
  const yOff = y2 + 0.35;
  const camDist = 5.4 / camZoom;
  const depth = camDist - z2;
  if (depth <= 0.4) return null;
  const scale = Math.min(W, H) * 0.92 / depth;
  return {{
    sx: W * 0.5 + x2 * scale,
    sy: H * 0.52 - yOff * scale,
    z: z2,
    depth: depth,
    scale: scale,
  }};
}}

function vecSub(a, b) {{ return {{ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z }}; }}
function vecCross(a, b) {{
  return {{ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x }};
}}
function vecNorm(v) {{
  const l = Math.hypot(v.x, v.y, v.z) || 1;
  return {{ x: v.x / l, y: v.y / l, z: v.z / l }};
}}
function vecDot(a, b) {{ return a.x * b.x + a.y * b.y + a.z * b.z; }}

const LIGHT = vecNorm({{ x: 0.45, y: 0.72, z: 0.55 }});

function shadeColor(baseRgb, normal, ambient = 0.44) {{
  const n = vecNorm(normal);
  const d = Math.max(0, Math.abs(vecDot(n, LIGHT)));
  const k = Math.min(1.18, ambient + 0.62 * d);
  const r = Math.min(255, Math.round(baseRgb[0] * k));
  const g = Math.min(255, Math.round(baseRgb[1] * k));
  const b = Math.min(255, Math.round(baseRgb[2] * k));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function pushQuad(faces, pts, colorRgb, strokeColor = null, alpha = 1.0, glow = null) {{
  const pr = pts.map(project);
  if (pr.some(p => !p)) return;
  const avgZ = (pr[0].z + pr[1].z + pr[2].z + pr[3].z) * 0.25;
  const n = vecCross(vecSub(pts[1], pts[0]), vecSub(pts[2], pts[0]));
  faces.push({{
    type: 'poly',
    pts: pr,
    z: avgZ,
    fill: shadeColor(colorRgb, n),
    stroke: strokeColor,
    alpha: alpha,
    glow: glow,
  }});
}}

function pushBox(faces, cx, cy, cz, sx, sy, sz, colorRgb, strokeColor = 'rgba(15,23,42,0.35)', alpha = 1.0) {{
  const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
  const v = [
    {{ x: cx - hx, y: cy - hy, z: cz - hz }},
    {{ x: cx + hx, y: cy - hy, z: cz - hz }},
    {{ x: cx + hx, y: cy + hy, z: cz - hz }},
    {{ x: cx - hx, y: cy + hy, z: cz - hz }},
    {{ x: cx - hx, y: cy - hy, z: cz + hz }},
    {{ x: cx + hx, y: cy - hy, z: cz + hz }},
    {{ x: cx + hx, y: cy + hy, z: cz + hz }},
    {{ x: cx - hx, y: cy + hy, z: cz + hz }},
  ];
  const quads = [
    [0, 1, 2, 3], [4, 5, 6, 7],
    [0, 1, 5, 4], [2, 3, 7, 6],
    [0, 3, 7, 4], [1, 2, 6, 5],
  ];
  for (const q of quads) {{
    pushQuad(faces, [v[q[0]], v[q[1]], v[q[2]], v[q[3]]], colorRgb, strokeColor, alpha);
  }}
}}

function pushCylinderZ(faces, cx, cy, z0, z1, r0, r1, segs, colorRgb, strokeColor = null, angleOffset = 0, capFront = true, capBack = true, glow = null) {{
  for (let i = 0; i < segs; i++) {{
    const a0 = angleOffset + (i / segs) * Math.PI * 2;
    const a1 = angleOffset + ((i + 1) / segs) * Math.PI * 2;
    const p0 = {{ x: cx + Math.cos(a0) * r0, y: cy + Math.sin(a0) * r0, z: z0 }};
    const p1 = {{ x: cx + Math.cos(a1) * r0, y: cy + Math.sin(a1) * r0, z: z0 }};
    const p2 = {{ x: cx + Math.cos(a1) * r1, y: cy + Math.sin(a1) * r1, z: z1 }};
    const p3 = {{ x: cx + Math.cos(a0) * r1, y: cy + Math.sin(a0) * r1, z: z1 }};
    pushQuad(faces, [p0, p1, p2, p3], colorRgb, strokeColor, 1.0, glow);
  }}
  if (capFront) {{
    const pr = [];
    for (let i = 0; i < segs; i++) {{
      const a = angleOffset + (i / segs) * Math.PI * 2;
      const pt = project({{ x: cx + Math.cos(a) * r1, y: cy + Math.sin(a) * r1, z: z1 }});
      if (!pt) return;
      pr.push(pt);
    }}
    const avgZ = pr.reduce((s, p) => s + p.z, 0) / segs;
    faces.push({{ type: 'poly', pts: pr, z: avgZ, fill: shadeColor(colorRgb, {{ x: 0, y: 0, z: 1 }}, 0.52), stroke: strokeColor, alpha: 1.0, glow: glow }});
  }}
  if (capBack) {{
    const pr = [];
    for (let i = 0; i < segs; i++) {{
      const a = angleOffset + (i / segs) * Math.PI * 2;
      const pt = project({{ x: cx + Math.cos(a) * r0, y: cy + Math.sin(a) * r0, z: z0 }});
      if (!pt) return;
      pr.push(pt);
    }}
    const avgZ = pr.reduce((s, p) => s + p.z, 0) / segs;
    faces.push({{ type: 'poly', pts: pr, z: avgZ, fill: shadeColor(colorRgb, {{ x: 0, y: 0, z: -1 }}, 0.42), stroke: strokeColor, alpha: 1.0, glow: glow }});
  }}
}}

function pushTower(faces) {{
  const yBot = -2.25, yTop = -0.18;
  const rBot = 0.22, rTop = 0.115;
  const segs = 12;
  const zC = -0.45;
  for (let i = 0; i < segs; i++) {{
    const a0 = (i / segs) * Math.PI * 2;
    const a1 = ((i + 1) / segs) * Math.PI * 2;
    const p0 = {{ x: Math.cos(a0) * rBot, y: yBot, z: zC + Math.sin(a0) * rBot }};
    const p1 = {{ x: Math.cos(a1) * rBot, y: yBot, z: zC + Math.sin(a1) * rBot }};
    const p2 = {{ x: Math.cos(a1) * rTop, y: yTop, z: zC + Math.sin(a1) * rTop }};
    const p3 = {{ x: Math.cos(a0) * rTop, y: yTop, z: zC + Math.sin(a0) * rTop }};
    pushQuad(faces, [p0, p1, p2, p3], [218, 226, 236], 'rgba(100,116,139,0.18)');
  }}
  // Taban platformu
  pushBox(faces, 0, yBot - 0.05, zC, 0.92, 0.1, 0.92, [71, 85, 105], 'rgba(148,163,184,0.35)');
}}

function pushBlade(faces, azimAngle, betaRad) {{
  // Kanat yerel eksenleri: radial (u), teğet (t), ön eksen (+Z)
  // Kanat açısı (pitch/feather) betaRad: 0 -> geniş yüz rüzgâra (+Z) bakar; 90° -> ince kenar rüzgâra bakar
  const u = {{ x: Math.cos(azimAngle), y: Math.sin(azimAngle), z: 0 }};
  const t0 = {{ x: -Math.sin(azimAngle), y: Math.cos(azimAngle), z: 0 }};
  const n0 = {{ x: 0, y: 0, z: 1 }};

  const cb = Math.cos(betaRad), sb = Math.sin(betaRad);
  const chordDir = {{
    x: t0.x * cb + n0.x * sb,
    y: t0.y * cb + n0.y * sb,
    z: t0.z * cb + n0.z * sb,
  }};
  const thickDir = {{
    x: -t0.x * sb + n0.x * cb,
    y: -t0.y * sb + n0.y * cb,
    z: -t0.z * sb + n0.z * cb,
  }};

  // 5 kesitli konik 3B kanat (rüzgâr yönü yüzü açık, arka yüz mavi-gri, uç kısmı kırmızı uyarı şeritli)
  const stations = [
    {{ r: 0.16, c: 0.11, th: 0.042, colF: [203, 213, 225], colB: [100, 116, 139] }},
    {{ r: 0.42, c: 0.18, th: 0.036, colF: [236, 242, 248], colB: [94, 129, 172] }},
    {{ r: 0.88, c: 0.14, th: 0.026, colF: [241, 245, 249], colB: [94, 129, 172] }},
    {{ r: 1.32, c: 0.095, th: 0.019, colF: [244, 63, 94],  colB: [190, 18, 60] }},
    {{ r: 1.62, c: 0.048, th: 0.012, colF: [244, 63, 94],  colB: [159, 18, 57] }},
  ];

  const zHub = 0.24;
  function corner(st, cs, ts) {{
    return {{
      x: u.x * st.r + chordDir.x * (st.c * cs) + thickDir.x * (st.th * ts),
      y: u.y * st.r + chordDir.y * (st.c * cs) + thickDir.y * (st.th * ts),
      z: zHub + u.z * st.r + chordDir.z * (st.c * cs) + thickDir.z * (st.th * ts),
    }};
  }}

  for (let i = 0; i < stations.length - 1; i++) {{
    const s0 = stations[i], s1 = stations[i + 1];
    // Ön yüz (+thickDir): rüzgârı gören açık renk yüz
    pushQuad(faces, [
      corner(s0, -0.35, 1), corner(s0, 0.65, 1),
      corner(s1, 0.65, 1),  corner(s1, -0.35, 1),
    ], s1.colF, 'rgba(15,23,42,0.35)');
    // Arka yüz (-thickDir): kontrastlı koyu yüz (pitch açısını net görmek için)
    pushQuad(faces, [
      corner(s0, -0.35, -1), corner(s0, 0.65, -1),
      corner(s1, 0.65, -1),  corner(s1, -0.35, -1),
    ], s1.colB, 'rgba(15,23,42,0.40)');
    // Hücum kenarı (-0.35)
    pushQuad(faces, [
      corner(s0, -0.35, -1), corner(s0, -0.35, 1),
      corner(s1, -0.35, 1),  corner(s1, -0.35, -1),
    ], [226, 232, 240], 'rgba(15,23,42,0.3)');
    // Firar kenarı (+0.65)
    pushQuad(faces, [
      corner(s0, 0.65, -1), corner(s0, 0.65, 1),
      corner(s1, 0.65, 1),  corner(s1, 0.65, -1),
    ], [56, 189, 248], 'rgba(15,23,42,0.35)');
  }}
}}

function drawGrid() {{
  ctx.save();
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.14)';
  ctx.lineWidth = 1;
  const yG = -2.30;
  for (let i = -3; i <= 3; i++) {{
    const g = i * 0.75;
    let a = project({{ x: g, y: yG, z: -2.7 }}), b = project({{ x: g, y: yG, z: 1.8 }});
    if (a && b) {{
      ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
    }}
    a = project({{ x: -2.25, y: yG, z: -0.45 + g * 0.85 }});
    b = project({{ x: 2.25, y: yG, z: -0.45 + g * 0.85 }});
    if (a && b) {{
      ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
    }}
  }}
  ctx.restore();
}}

function drawWind(windSpeed, isGust, dtSec) {{
  const moveSpeed = (0.65 + windSpeed * 0.085) * dtSec;
  ctx.save();
  for (const p of particles) {{
    p.z -= moveSpeed;
    if (p.z < -2.6) {{
      p.z = 2.4;
      p.x = (Math.random() - 0.5) * 4.2;
      p.y = -0.9 + Math.random() * 3.0;
    }}
    const a = project({{ x: p.x, y: p.y, z: p.z }});
    const b = project({{ x: p.x, y: p.y, z: p.z + p.len * (0.6 + windSpeed / 40) }});
    if (!a || !b) continue;
    ctx.strokeStyle = isGust
      ? `rgba(251, 191, 36, ${{Math.min(0.95, p.alpha + 0.25)}})`
      : `rgba(56, 189, 248, ${{p.alpha}})`;
    ctx.lineWidth = isGust ? 2.1 : 1.3;
    ctx.beginPath();
    ctx.moveTo(a.sx, a.sy);
    ctx.lineTo(b.sx, b.sy);
    ctx.stroke();
  }}
  ctx.restore();
}}

function renderFrame(now) {{
  const dtReal = Math.min(0.05, Math.max(0.001, (now - lastFrame) / 1000.0));
  lastFrame = now;

  if (playing) {{
    simTime += dtReal * speedMult;
    if (simTime > T_END) {{
      simTime = 0.0;
      rotorAngle = 0.0;
    }}
    slider.value = Math.round((simTime / T_END) * 1000);
  }}

  const st = sampleSim(simTime);
  const omegaRad = st.rpm * (2 * Math.PI / 60);
  if (playing) {{
    rotorAngle += omegaRad * dtReal * speedMult * 0.9;
  }}

  const brakeFrac = SIM.t_brake_max_knm > 0 ? Math.max(0, Math.min(1, st.brake / SIM.t_brake_max_knm)) : 0;
  const isGust = SIM.apply_gust && st.t >= SIM.gust_start && st.t <= SIM.gust_end;
  const isOverspeed = st.rpm > SIM.rpm_emerg;

  // Arka plan (fırtına / aşırı hızda hafif atmosfer değişimi)
  const bg = ctx.createRadialGradient(W * 0.5, H * 0.35, 20, W * 0.5, H * 0.5, Math.max(W, H) * 0.8);
  if (isOverspeed) {{
    bg.addColorStop(0, '#2A121C');
    bg.addColorStop(1, '#0B1120');
  }} else if (isGust) {{
    bg.addColorStop(0, '#292011');
    bg.addColorStop(1, '#0B1120');
  }} else {{
    bg.addColorStop(0, '#162238');
    bg.addColorStop(1, '#0B1120');
  }}
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  drawGrid();

  const faces = [];
  pushTower(faces);

  // Nasel tabanı ve arka gövde (yarı saydam pencereden fren diski görünür)
  pushBox(faces, 0, -0.09, -0.45, 0.38, 0.14, 0.98, [51, 65, 85]);
  // Arka jeneratör muhafazası
  pushBox(faces, 0, 0.06, -0.78, 0.34, 0.24, 0.36, [100, 116, 139]);
  // Şeffaf kesit üst kapak
  pushBox(faces, 0, 0.19, -0.34, 0.36, 0.04, 0.58, [148, 163, 184], 'rgba(226,232,240,0.45)', 0.22);

  // Dönen ana mil
  pushCylinderZ(faces, 0, 0.02, -0.60, 0.24, 0.048, 0.048, 8, [148, 163, 184], null, rotorAngle, false, false);

  // Mekanik fren diski (fren yüküyle çelik grisinden turuncu-kırmızıya ısınır!)
  const discRgb = [
    Math.round(135 + 120 * brakeFrac),
    Math.round(145 - 88 * brakeFrac),
    Math.round(158 - 125 * brakeFrac),
  ];
  const discGlow = brakeFrac > 0.08 ? `rgba(249,115,22,${{brakeFrac * 0.85}})` : null;
  pushCylinderZ(faces, 0, 0.02, -0.27, -0.20, 0.175, 0.175, 16, discRgb, 'rgba(15,23,42,0.5)', rotorAngle, true, true, discGlow);

  // Fren kaliperleri (fren torku arttıkça diske sıkışır)
  const clampGap = 0.045 * (1.0 - brakeFrac);
  const calColor = brakeFrac > 0.15 ? [239, 68, 68] : [71, 85, 105];
  pushBox(faces, 0.16 + clampGap, 0.02, -0.235, 0.09, 0.15, 0.12, calColor);
  pushBox(faces, -0.16 - clampGap, 0.02, -0.235, 0.09, 0.15, 0.12, calColor);

  // Göbek (hub) ve burun konisi (spinner)
  const hubRgb = isOverspeed ? [244, 63, 94] : [226, 232, 240];
  pushCylinderZ(faces, 0, 0.0, 0.12, 0.30, 0.15, 0.145, 12, hubRgb, 'rgba(15,23,42,0.35)', rotorAngle, true, true);
  pushCylinderZ(faces, 0, 0.0, 0.30, 0.49, 0.145, 0.02, 12, [203, 213, 225], 'rgba(15,23,42,0.28)', rotorAngle, true, false);

  // 3 Kanat (gerçek pitch/feather eksen dönüşlü)
  const betaRad = st.beta * Math.PI / 180.0;
  for (let b = 0; b < 3; b++) {{
    pushBlade(faces, rotorAngle + (b * 2 * Math.PI / 3), betaRad);
  }}

  // Derinliğe göre sırala (uzaktan yakına)
  faces.sort((a, b) => a.z - b.z);

  for (const f of faces) {{
    ctx.save();
    ctx.globalAlpha = f.alpha;
    ctx.beginPath();
    ctx.moveTo(f.pts[0].sx, f.pts[0].sy);
    for (let i = 1; i < f.pts.length; i++) ctx.lineTo(f.pts[i].sx, f.pts[i].sy);
    ctx.closePath();
    if (f.glow) {{
      ctx.shadowColor = f.glow;
      ctx.shadowBlur = 14;
    }}
    ctx.fillStyle = f.fill;
    ctx.fill();
    if (f.stroke) {{
      ctx.shadowBlur = 0;
      ctx.strokeStyle = f.stroke;
      ctx.lineWidth = 0.8;
      ctx.stroke();
    }}
    ctx.restore();
  }}

  // Rüzgâr akış çizgileri
  drawWind(st.wind, isGust, playing ? dtReal * speedMult : 0.0);

  // HUD Güncelle
  document.getElementById('hudT').textContent = st.t.toFixed(2) + ' s';
  document.getElementById('hudRpm').textContent = st.rpm.toFixed(2) + ' RPM';
  document.getElementById('hudWind').textContent = st.wind.toFixed(1) + ' m/s';
  document.getElementById('hudAero').textContent = st.aero.toFixed(1) + ' kN·m';
  document.getElementById('lblTime').textContent = st.t.toFixed(1) + ' / ' + T_END.toFixed(1) + ' s';
  document.getElementById('lblBeta').textContent = st.beta.toFixed(1) + '°';
  document.getElementById('lblBrake').textContent = st.brake.toFixed(1) + ' kN·m';
  document.getElementById('barBeta').style.width = Math.min(100, Math.max(0, st.beta / 90 * 100)).toFixed(1) + '%';
  document.getElementById('barBrake').style.width = (brakeFrac * 100).toFixed(1) + '%';

  const statusEl = document.getElementById('hudStatus');
  if (isOverspeed) {{
    statusEl.textContent = '⚠ AŞIRI HIZ (>' + SIM.rpm_emerg + ' RPM)';
    statusEl.className = 'pill alert';
  }} else if (st.rpm < 0.15) {{
    statusEl.textContent = 'Durum: Durdu';
    statusEl.className = 'pill';
  }} else {{
    statusEl.textContent = 'Durum: Normal';
    statusEl.className = 'pill';
  }}
  document.getElementById('hudGust').style.display = isGust ? 'block' : 'none';

  requestAnimationFrame(renderFrame);
}}

requestAnimationFrame(renderFrame);
</script>
</body>
</html>
"""
    return html
