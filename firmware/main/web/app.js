/**
 * Fall detector dashboard: WebSocket client for ws://<device>/ws.
 * One JSON message per inference (1 Hz) or per second while the IMU is faulted.
 */
'use strict';

const CLASS_EMOJIS = ['🚶', '🧍', '🏃', '⚠️'];
const CLASS_NAMES = ['Walking', 'Standing', 'Activity', 'Fall'];
const HISTORY_MAX = 18;
const AUDIO_RETRIES = 3;

const $ = id => document.getElementById(id);
const el = {
  livePill: $('live-pill'), liveDot: $('live-dot'), connLabel: $('conn-label'),
  statusIcon: $('status-icon'), statusName: $('status-name'), confNum: $('conf-num'),
  voteVal: $('vote-val'), inferCount: $('infer-count'), inferMs: $('infer-ms'),
  imuState: $('imu-state'), micState: $('mic-state'),
  cardAlert: $('card-alert'), cardSafe: $('card-safe'), alertDesc: $('alert-desc'),
  safeIcon: $('safe-icon'), safeTitle: $('safe-title'), safeDesc: $('safe-desc'),
  chips: $('chips'),
  audioStatus: $('audio-status'), audioBtn: $('audio-play-btn'), btnIcon: $('btn-icon'),
  btnLabel: $('btn-label'), audioMeta: $('audio-meta'), audioPlayer: $('audio-player'),
};

const history = [];
let lastCount = -1;
let audioReady = false;
let audioPlaying = false;

/* ---------------------------------------------------------------- WebSocket */
function connect() {
  const ws = new WebSocket(`ws://${window.location.hostname}/ws`);

  ws.addEventListener('open', () => {
    el.liveDot.classList.add('on');
    el.livePill.classList.add('connected');
    el.connLabel.textContent = 'Live';
  });
  ws.addEventListener('message', evt => {
    try {
      updateUI(JSON.parse(evt.data));
    } catch (e) {
      console.warn('bad message', e);
    }
  });
  ws.addEventListener('close', () => {
    el.liveDot.classList.remove('on');
    el.livePill.classList.remove('connected');
    el.connLabel.textContent = 'Disconnected, retrying…';
    setTimeout(connect, 2000);
  });
  ws.addEventListener('error', () => ws.close());
}

/* ---------------------------------------------------------------- audio */
function setAudioStatus(icon, text, ready) {
  el.audioStatus.innerHTML = `<span class="audio-icon${ready ? ' audio-ready' : ''}">${icon}</span>` +
                             `<span class="audio-text">${text}</span>`;
}

function setButton(icon, label) {
  el.btnIcon.textContent = icon;
  el.btnLabel.textContent = label;
}

function enableAudio() {
  audioReady = true;
  el.audioBtn.disabled = false;
  el.audioBtn.classList.remove('disabled');
  setAudioStatus('🔊', 'Recording available', true);
}

function stopAudio() {
  el.audioPlayer.pause();
  el.audioPlayer.currentTime = 0;
  audioPlaying = false;
  setButton('▶', 'Play');
  el.audioBtn.classList.remove('playing');
}

async function playAudio() {
  if (audioPlaying) {
    stopAudio();
    return;
  }
  setButton('⏳', 'Loading…');
  for (let attempt = 1; attempt <= AUDIO_RETRIES; attempt++) {
    try {
      const res = await fetch(`/audio?t=${Date.now()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      el.audioPlayer.src = URL.createObjectURL(await res.blob());
      await el.audioPlayer.play();
      audioPlaying = true;
      setButton('⏹', 'Stop');
      el.audioBtn.classList.add('playing');
      setAudioStatus('🔊', 'Playing…', true);
      return;
    } catch (err) {
      console.warn(`audio attempt ${attempt} failed`, err);
      await new Promise(r => setTimeout(r, 1000));   // the clip may still be building
    }
  }
  setButton('▶', 'Play');
  setAudioStatus('❌', 'Could not load the recording', false);
}

el.audioBtn.addEventListener('click', playAudio);
el.audioPlayer.addEventListener('ended', stopAudio);

/* ---------------------------------------------------------------- UI */
function showHealth(d) {
  el.imuState.textContent = `IMU: ${d.imu_ok ? 'OK' : 'FAULT'}`;
  el.micState.textContent = `Mic: ${d.mic_ok ? 'OK' : 'unavailable'}`;
  if (!d.imu_ok) {
    el.cardAlert.classList.add('hidden');
    el.cardSafe.classList.remove('hidden');
    el.safeIcon.textContent = '🔌';
    el.safeTitle.textContent = 'Sensor fault';
    el.safeDesc.textContent = 'MPU-6050 not responding, detection paused';
  }
}

function updateUI(d) {
  showHealth(d);
  if (d.count === lastCount || d.i_idx < 0) return;   // health-only message
  lastCount = d.count;

  const idx = d.i_idx;
  const prob = d.i_prob.toFixed(1);
  el.statusIcon.textContent = CLASS_EMOJIS[idx] ?? '❓';
  el.statusName.textContent = CLASS_NAMES[idx] ?? d.i_name;
  el.statusName.className = `status-name cls-${idx}`;
  el.confNum.textContent = prob;
  el.voteVal.textContent = CLASS_NAMES[d.v_idx] ?? d.v_name;
  el.inferCount.textContent = `${d.count} runs`;
  el.inferMs.textContent = `${d.ms.toFixed(1)} ms`;

  if (d.fall) {
    el.cardAlert.classList.remove('hidden');
    el.cardSafe.classList.add('hidden');
    el.alertDesc.textContent = `Probability: ${prob}%`;
    document.body.style.setProperty('--glow-c', 'rgba(239,68,68,0.2)');
    el.audioMeta.textContent = `Last fall: ${new Date().toLocaleTimeString()}`;
  } else if (d.imu_ok) {
    el.cardAlert.classList.add('hidden');
    el.cardSafe.classList.remove('hidden');
    el.safeIcon.textContent = '✅';
    el.safeTitle.textContent = 'Safe';
    el.safeDesc.textContent = 'No fall detected';
    document.body.style.setProperty('--glow-c', 'rgba(6,182,212,0.15)');
  }

  if (d.has_audio && !audioReady) enableAudio();

  [d.p0, d.p1, d.p2, d.p3].forEach((v = 0, i) => {
    $(`pb-${i}`).style.width = `${Math.min(v, 100)}%`;
    $(`pv-${i}`).textContent = `${v.toFixed(1)}%`;
  });

  history.unshift(idx);
  if (history.length > HISTORY_MAX) history.length = HISTORY_MAX;
  el.chips.innerHTML = history
    .map(c => `<span class="chip chip-${c}">${CLASS_NAMES[c] ?? '?'}</span>`)
    .join('');
}

document.addEventListener('DOMContentLoaded', connect);
