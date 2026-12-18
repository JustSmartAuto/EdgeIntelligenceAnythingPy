import { RegionEditor, validateLayout } from './roi-editor.js';
import { stationState, channelState, csvHistory, STALE_MS, RuntimeCadence, formatInspectionRatio } from './operator.js?v=3';
const $ = id => document.getElementById(id);
const colors = { ink: '#304c33', grid: '#afbea5', orange: '#d14e25' };
const streams = { vision: null, audio: null };
const channels = Object.fromEntries(['vision', 'audio'].map(c => [c, { active: false, busy: false, trained: false, hasBank: false, phase: 'idle', count: 0, threshold: 0, history: [], readings: [], epoch: 0, lastResult: 0, interrupted: false }]));
const cadence = { vision: new RuntimeCadence(), audio: new RuntimeCadence(500, 500) };
const inputCanvas = document.createElement('canvas'), inputContext = inputCanvas.getContext('2d', { willReadFrequently: true });
let worker, ready = false, side = 128, audioContext, audioNode, audioSource, synthetic = false, fault = false, tick = 0, total = 0, multiplier = 1, heatmap = false;
let cameraPending = false, micPending = false;
let connectPending = false, connectRevision = 0;
const inputErrors = { vision: '', audio: '' };
let engineFailed = false, captureRevision = { vision: 0, audio: 0 }, wakeLock, wakePending = false, awakeWanted = false;
let lastCameraTime = -1;
let sampling = { vision: [], audio: {}, pending: [] }, reviewKey = '', pendingSignature = '';
let reviewPending = null, reviewSequence = 0;
let noticeHoldUntil = 0, noticePinned = false;
const previews = new Map();
// One stable control rail serves both signals in either display mode.
const resumeButton = document.createElement('button');
resumeButton.id = 'resume-button'; resumeButton.className = 'button'; resumeButton.dataset.icon = 'play'; resumeButton.textContent = 'Resume monitoring'; resumeButton.hidden = true;
$('learn-button').after(resumeButton);
function preference(key, value) {
    try { if (value !== undefined) localStorage.setItem('patchcore.' + key, value); return localStorage.getItem('patchcore.' + key); } catch { return null; }
}
function setOperator(enabled) {
    document.body.classList.toggle('operator-mode', enabled);
    $('operator-button').textContent = enabled ? 'Exit operator view' : 'Operator view';
    $('operator-button').setAttribute('aria-pressed', String(enabled));
    preference('operator', enabled ? '1' : '0');
}
const query = new URLSearchParams(location.search);
setOperator(query.has('operator') ? query.get('operator') !== '0' : preference('operator') === '1');
$('station-name').value = preference('station') || '';
if ($('station-name').value) $('instrument-title').textContent = $('station-name').value;
let actionCallback;
function confirmAction(title, detail, label, action) {
    $('action-title').textContent = title; $('action-detail').textContent = detail; $('action-confirm').textContent = label;
    actionCallback = action; $('action-dialog').returnValue = ''; $('action-dialog').showModal();
}
$('action-dialog').addEventListener('close', () => { const action = actionCallback; actionCallback = null; if ($('action-dialog').returnValue === 'confirm') action?.(); });
function downloadText(text, filename, type) {
    const url = URL.createObjectURL(new Blob([text], { type })), link = document.createElement('a');
    link.href = url; link.download = filename; link.click(); setTimeout(() => URL.revokeObjectURL(url), 3000);
}
function referenceBlocker(entries = Object.entries(channels).filter(([, s]) => s.active)) {
    if (engineFailed) return 'Reload the station to restart the inspection engine before learning or resuming.';
    if (!ready) return 'Wait for the detector to be ready.';
    if (!entries.length) return 'Connect an input to begin.';
    if (document.hidden) return 'Keep this page visible and wait for fresh input before learning or resuming.';
    if (entries.some(([, s]) => s.importing)) return 'Wait for the reference to finish loading. Keep the process normal for the alert-limit check.';
    const unavailable = entries.filter(([, s]) => s.interrupted || !Number.isFinite(s.lastResult) || performance.now() < s.lastResult || performance.now() - s.lastResult > STALE_MS);
    if (!unavailable.length) return '';
    const names = unavailable.map(([c]) => c === 'vision' ? 'camera' : 'microphone').join(' and ');
    return `Wait for fresh ${names} input. Check the device connection; disable and enable the input if readings do not return.`;
}
function refreshReferenceControls() {
    const active = Object.values(channels).filter(s => s.active), learning = active.some(s => s.phase === 'learn' || s.phase === 'calibrate');
    $('learn-button').disabled = Boolean(referenceBlocker()) || learning;
    $('learn-button').textContent = learning ? 'Learning…' : active.some(s => s.hasBank) ? 'Learn again' : 'Learn normal';
    const retained = Object.entries(channels).filter(([, s]) => s.active && s.hasBank && s.phase === 'idle');
    $('resume-button').hidden = !retained.length;
    $('resume-button').disabled = Boolean(referenceBlocker(retained)) || regionEditor.editing;
}
function clearLiveReadouts(c) {
    $(c + '-score').textContent = '—';
    if (c === 'vision') {
        $('heatmap').hidden = true; $('heatmap').getContext('2d').clearRect(0, 0, 640, 480);
        $('region-readouts').replaceChildren(); regionEditor.scores = []; regionEditor.draw();
    } else { drawAudio({}); $('audio-level').textContent = '— dBFS'; }
}
function refreshStation() {
    const now = performance.now();
    const status = stationState({ ready, engineFailed, hidden: document.hidden, synthetic, editing: regionEditor.editing, channels, now, multiplier });
    $('station-status').dataset.tone = status.tone;
    for (const [id, value] of [['station-title', status.title], ['station-detail', status.detail]]) if ($(id).textContent !== value) $(id).textContent = value;
    const symbol = { idle: '○', ready: '○', working: '◌', normal: '✓', alarm: '!', warning: '!', error: '×' }[status.tone];
    $('status-symbol').textContent = symbol;
    $('learning-progress').hidden = status.progress === null; $('learning-meter').value = status.progress || 0;
    const active = Object.values(channels).filter(s => s.active), last = active.length ? Math.min(...active.map(s => s.lastResult)) : 0;
    const age = active.length && Number.isFinite(last) ? Math.max(0, Math.floor((now - last) / 1000)) : null;
    $('reading-age').textContent = !active.length ? 'Inputs off' : age === null ? 'Waiting for input' : age <= 1 ? synthetic ? 'Sample input' : 'Live input' : `Last input ${age}s ago`;
    for (const [c, s] of Object.entries(channels)) {
        const state = channelState({ channel: s, kind: c, ready, engineFailed, hidden: document.hidden, synthetic, editing: regionEditor.editing, now, multiplier });
        document.querySelector('.channel.' + c).dataset.tone = state.tone;
        $(c + '-dot').dataset.tone = state.tone;
        $(c + '-verdict').textContent = state.title;
        $(c + '-verdict').classList.toggle('alarm', state.tone === 'alarm');
        $(c + '-phase').textContent = s.active ? state.live ? synthetic ? 'Sample input' : 'Live input' : state.tone === 'warning' ? state.title : phaseText({ ...s, channel: c }) : 'Input off';
        const ratio = state.ratio, gauge = $(c + '-gauge');
        const reading = formatInspectionRatio(ratio);
        if ($(c + '-ratio').firstChild.textContent !== reading) $(c + '-ratio').firstChild.textContent = reading;
        gauge.style.setProperty('--level', ratio === null ? '0%' : Math.min(100, ratio * 50) + '%');
        gauge.setAttribute('aria-valuetext', ratio === null ? state.title + '. No live reading.' : `${ratio.toFixed(2)} times the alarm limit. ${state.title}.`);
        if (ratio === null) gauge.removeAttribute('aria-valuenow'); else gauge.setAttribute('aria-valuenow', Math.min(2, ratio).toFixed(3));
        if (!s.active || !ready || engineFailed || document.hidden || s.interrupted || s.importing || !Number.isFinite(s.lastResult) || now < s.lastResult || now - s.lastResult > STALE_MS || c === 'vision' && regionEditor.editing) clearLiveReadouts(c);
    }
    const stages = ['connect', 'learn', 'monitor'], stage = stages.indexOf(status.stage);
    for (const [i, name] of stages.entries()) {
        const step = $('step-' + name);
        step.classList.toggle('complete', i < stage);
        if (i === stage) step.setAttribute('aria-current', 'step'); else step.removeAttribute('aria-current');
    }
    $('input-summary').textContent = synthetic ? 'Two practice inputs' : active.length === 2 ? 'Camera + microphone connected' : active.length === 1 ? `${channels.vision.active ? 'Camera' : 'Microphone'} connected` : 'No inputs connected';
    $('learn-guidance').textContent = referenceBlocker() || (active.some(s => s.phase === 'learn' || s.phase === 'calibrate') ? 'Keep the process normal. Monitoring starts next.' : active.every(s => s.phase === 'monitor') ? 'Learn again only when the process is normal.' : 'Run the process normally, then press Learn normal.');
    $('demo-button').textContent = synthetic ? 'Restart demo' : 'Try a demo';
    refreshReferenceControls();
    refreshReviewControls();
    $('history-save').disabled = !Object.values(channels).some(s => s.readings.length);
}
async function requestAwake() {
    if (!awakeWanted || wakePending || wakeLock || document.hidden) return;
    if (!navigator.wakeLock?.request) { $('display-status').textContent = 'Screen wake control is unavailable. Set the device display to stay on while inspecting.'; return; }
    wakePending = true;
    try {
        const lock = await navigator.wakeLock.request('screen');
        if (!awakeWanted || document.hidden) { await lock.release(); return; }
        wakeLock = lock; $('awake-button').textContent = 'Screen awake · turn off'; $('awake-button').setAttribute('aria-pressed', 'true');
        $('display-status').textContent = 'Screen wake lock active. Keep this page visible for live inspection.';
        lock.addEventListener('release', () => { if (wakeLock === lock) wakeLock = null; $('awake-button').textContent = awakeWanted ? 'Keep awake · retry' : 'Keep screen awake'; $('awake-button').setAttribute('aria-pressed', 'false'); });
    } catch { $('display-status').textContent = 'The device did not allow the screen wake lock. Check power settings or tap Keep screen awake to retry.'; }
    finally { wakePending = false; }
}
function modelGeometry() { return { size: 480, x: 80, y: 0 }; }
const regionEditor = new RegionEditor($('roi-canvas'), modelGeometry, crops => {
    resetView('vision'); send({ type: 'regions', channel: 'vision', crops, epoch: channels.vision.epoch }); updateRegionControls();
    notice('Regions changed. Press Learn normal to learn this camera view.');
}, () => updateRegionControls());
function updateRegionControls() {
    const selected = regionEditor.selected, current = $('roi-select').value;
    if ($('roi-select').options.length !== Math.max(1, regionEditor.crops.length)) $('roi-select').replaceChildren();
    if (!regionEditor.crops.length) $('roi-select').replaceChildren(new Option('No region selected', '-1'));
    else { const labels = [...$('roi-select').options].map(o => o.textContent).join(); if (labels !== regionEditor.crops.map((_, i) => `Region ${i + 1}`).join()) $('roi-select').replaceChildren(...regionEditor.crops.map((_, i) => new Option(`Region ${i + 1}`, String(i)))); }
    $('roi-select').value = String(selected); $('roi-delete').disabled = selected < 0;
    $('roi-add').disabled = !ready || regionEditor.crops.length >= 8;
    $('roi-edit').setAttribute('aria-pressed', String(regionEditor.editing)); $('roi-edit').textContent = regionEditor.editing ? 'Finish editing' : 'Edit regions';
    $('roi-summary').textContent = regionEditor.crops.length ? `Detection regions · ${regionEditor.crops.length} ${regionEditor.crops.length === 1 ? 'box' : 'boxes'}` : 'Detection regions · full frame';
}
function updateSampling(data) {
    sampling = data;
    $('review-count').textContent = data.pending.length ? `· ${data.pending.length} to review` : '';
    const live = new Set(data.pending.map(c => c.key));
    for (const key of previews.keys()) if (!live.has(key)) previews.delete(key);
    for (const p of data.previews || []) previews.set(p.key, p);
    for (const c of ['vision', 'audio']) {
        const statuses = c === 'vision' ? data.vision : [data.audio], enabled = statuses.some(s => s.enabled);
        $(c + '-arm').setAttribute('aria-pressed', String(enabled)); $(c + '-arm').textContent = `${c === 'vision' ? 'Camera' : 'Sound'} suggestions ${enabled ? 'on' : 'off'}`;
    }
    const statuses = [...data.vision, data.audio], accepted = statuses.reduce((n, s) => n + (s.accepted || 0), 0), rejected = statuses.reduce((n, s) => n + (s.rejected || 0), 0), dropped = statuses.reduce((n, s) => n + (s.dropped || 0), 0), coverage = statuses.length ? statuses.reduce((n, s) => n + (s.coverage || 0), 0) / statuses.length : 0;
    $('sampling-status').textContent = `${data.pending.length} to review · ${accepted} approved · ${rejected} rejected · ${dropped} skipped. Sample variety: ${(coverage * 100).toFixed(0)}% (not accuracy). Up to four examples per input or region.`;
    const signature = data.pending.map(c => c.key).join('|');
    if (signature !== pendingSignature) {
        pendingSignature = signature; if (!live.has(reviewKey)) reviewKey = '';
        $('review-select').replaceChildren(new Option(data.pending.length ? 'Choose a captured example' : 'No suggestions', ''), ...data.pending.map(c => new Option(`${c.channel === 'vision' ? 'Region ' + (c.region + 1) : 'Sound'} · distance ${c.score.toFixed(3)} · novelty ${c.novelty.toFixed(3)}`, c.key)));
        $('review-select').value = reviewKey;
    }
    renderReview(); updateControls();
}
function renderReview() {
    const candidate = sampling.pending.find(c => c.key === reviewKey), preview = previews.get(reviewKey);
    refreshReviewControls();
    $('review-detail').hidden = !candidate; $('review-preview').hidden = !preview || preview.channel !== 'vision'; $('review-wave').hidden = !preview || preview.channel !== 'audio'; $('review-play').hidden = !preview || preview.channel !== 'audio';
    if (!candidate) return;
    if (preview?.channel === 'vision') {
        const canvas = document.createElement('canvas'); canvas.width = side; canvas.height = side; const ctx = canvas.getContext('2d'), pixels = ctx.createImageData(side, side);
        for (let i = 0, j = 0; i < preview.values.length; i += 3, j += 4) { pixels.data[j] = preview.values[i]; pixels.data[j + 1] = preview.values[i + 1]; pixels.data[j + 2] = preview.values[i + 2]; pixels.data[j + 3] = 255; }
        ctx.putImageData(pixels, 0, 0); const target = $('review-preview').getContext('2d'); target.imageSmoothingEnabled = false; target.drawImage(canvas, 0, 0, 256, 256);
    } else if (preview?.channel === 'audio') {
        const ctx = $('review-wave').getContext('2d'); ctx.clearRect(0, 0, 512, 96); ctx.strokeStyle = colors.ink; ctx.beginPath();
        for (let x = 0; x < 512; x++) { const y = 48 - preview.values[Math.floor(x / 512 * preview.values.length)] * 44; if (x) ctx.lineTo(x, y); else ctx.moveTo(x, y); } ctx.stroke();
    }
}
function reviewAcceptanceBlocker(candidate) {
    const kind = candidate.channel, channel = channels[kind];
    const state = channelState({ channel, kind, ready, engineFailed, hidden: document.hidden, synthetic, editing: regionEditor.editing, now: performance.now(), multiplier });
    return state.live ? '' : `${state.detail} Approval waits for fresh ${kind === 'vision' ? 'camera' : 'microphone'} monitoring.`;
}
function refreshReviewControls() {
    const candidate = sampling.pending.find(c => c.key === reviewKey), blocked = candidate ? reviewAcceptanceBlocker(candidate) : '';
    $('review-select').disabled = !ready || engineFailed || Boolean(reviewPending) || !sampling.pending.length;
    $('review-accept').disabled = !candidate || Boolean(reviewPending) || Boolean(blocked);
    $('review-reject').disabled = !ready || engineFailed || Boolean(reviewPending) || !candidate;
    $('review-accept').textContent = reviewPending?.accept ? 'Approving…' : 'Approve as normal';
    $('review-reject').textContent = reviewPending && !reviewPending.accept ? 'Rejecting…' : 'Reject';
    if (!candidate) return;
    let detail = `${candidate.channel === 'vision' ? 'Region ' + (candidate.region + 1) : 'Sound'} at ${(candidate.elapsed_ms / 1000).toFixed(1)} seconds. Change score ${candidate.score.toFixed(3)}. Review this example. Approve only if it is normal; this updates the reference and checks the alert limit again.`;
    if (reviewPending?.key === candidate.key) detail = `Submitting this decision… ${detail}`;
    else if (blocked) detail = `${blocked}${ready && !engineFailed ? ' You can still reject this captured sample.' : ''} ${detail}`;
    if ($('review-metadata').textContent !== detail) $('review-metadata').textContent = detail;
}

function notice(message, error = false, routine = false) {
    // Results arrive several times per second. Do not let one erase an action
    // confirmation or error before the operator has a chance to read it.
    if (routine && (noticePinned || performance.now() < noticeHoldUntil)) return;
    const recovery = Object.entries(inputErrors).filter(([c, detail]) => !channels[c].active && detail);
    const additional = recovery.map(([, detail]) => detail).filter(detail => !message.includes(detail));
    $('notice').textContent = [message, ...additional].join(' ');
    $('notice').classList.toggle('error', error || recovery.length > 0);
    const visible = !routine || error || recovery.length > 0;
    $('notice').hidden = !visible;
    $('notice-panel').hidden = !visible;
    if (!routine) {
        noticePinned = error;
        noticeHoldUntil = performance.now() + 6000;
    }
}
function send(message, transfer = []) { if (message.channel && message.epoch === undefined) message.epoch = channels[message.channel].epoch; worker?.postMessage(message, transfer); }
function phaseText(data) {
    if (data.phase === 'learn') return `Learning ${data.count} / 24`;
    if (data.phase === 'calibrate') return `Checking ${data.count} / 8`;
    if (data.phase === 'monitor') return 'Monitoring';
    return channels[data.channel]?.active ? 'Ready to learn' : 'Input off';
}
function updateControls() {
    const active = Object.values(channels).filter(s => s.active), any = active.length > 0;
    $('stop-button').disabled = !any && !cameraPending && !micPending && !connectPending;
    $('camera-button').disabled = !ready || engineFailed || cameraPending;
    $('mic-button').disabled = !ready || engineFailed || micPending;
    $('connect-button').disabled = !ready || engineFailed || connectPending || cameraPending || micPending || !synthetic && channels.vision.active && channels.audio.active;
    $('connect-button').textContent = connectPending ? 'Connecting inputs…' : !synthetic && channels.vision.active && channels.audio.active ? 'Both inputs connected' : !synthetic && any ? `Add ${channels.vision.active ? 'microphone' : 'camera'}` : 'Enable both inputs';
    $('demo-button').disabled = !ready || engineFailed;
    $('camera-button').textContent = cameraPending ? 'Connecting…' : channels.vision.active && !synthetic ? 'Disable camera' : 'Enable camera';
    $('mic-button').textContent = micPending ? 'Connecting…' : channels.audio.active && !synthetic ? 'Disable microphone' : 'Enable microphone';
    $('camera-button').setAttribute('aria-pressed', String(channels.vision.active && !synthetic));
    $('mic-button').setAttribute('aria-pressed', String(channels.audio.active && !synthetic));
    for (const c of ['vision', 'audio']) {
        $(c + '-load').disabled = !ready || !channels[c].active || channels[c].importing;
        $(c + '-save').disabled = !(channels[c].trained || channels[c].hasBank && channels[c].phase === 'idle') || channels[c].importing;
    }
    $('anomaly-button').hidden = !synthetic;
    $('anomaly-button').disabled = !fault && Object.values(channels).some(s => s.active && s.phase !== 'monitor');
    $('heatmap-button').disabled = !channels.vision.active;
    for (const c of ['vision', 'audio']) $(c + '-arm').disabled = !ready || !channels[c].active || channels[c].phase !== 'monitor' && $(c + '-arm').getAttribute('aria-pressed') !== 'true';
    $('roi-edit').disabled = !ready; $('roi-add').disabled = !ready || regionEditor.crops.length >= 8; $('roi-clear').disabled = !ready;
    updateRegionControls();
    refreshStation();
}
function resetView(c, preserveBank = false, startingInput = false) {
    const s = channels[c]; s.busy = false; s.importing = false; s.phase = 'idle'; s.count = 0; s.threshold = 0; s.history = []; s.regions = null; s.epoch++;
    s.trained = false;
    // Only a new connection gets time for its first capture. Changing regions
    // must not make an interrupted or frozen input appear available again.
    if (startingInput) { s.interrupted = false; s.lastResult = performance.now(); }
    else if (!s.active) { s.interrupted = false; s.lastResult = -Infinity; }
    if (!preserveBank) s.hasBank = false;
    $(c + '-score').textContent = '—'; $(c + '-verdict').textContent = s.active ? 'Ready to learn' : 'Awaiting input';
    $(c + '-verdict').classList.remove('alarm'); $(c + '-phase').textContent = s.active ? 'Ready to learn' : 'Input off';
    clearLiveReadouts(c);
    if (c === 'vision') { $('region-readouts').replaceChildren(); $('vision-meter-label').textContent = 'Visual distance'; }
    drawChart(c); send({ type: 'idle', channel: c });
}
function permissionMessage(e, kind) {
    if (e.name === 'NotAllowedError' || e.name === 'SecurityError') return `${kind} permission is blocked. Allow it in your browser’s site settings, then enable the input again. You can also try sample signals.`;
    if (e.name === 'NotFoundError' || e.name === 'OverconstrainedError') return `No usable ${kind.toLowerCase()} was found. Connect one, select another device, or try sample signals.`;
    if (e.name === 'NotReadableError' || e.name === 'AbortError') return `${kind} could not start. Close other apps using it and try again, or choose another device.`;
    return `${kind} could not start: ${e.message || e}. Try sample signals without device access.`;
}
function requireMedia() {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) throw new Error('Device access needs HTTPS or localhost and a browser with camera and microphone support. Try sample signals instead.');
}
async function enumerate() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        for (const [kind, id, fallback] of [['videoinput', 'camera-select', 'Camera'], ['audioinput', 'mic-select', 'Microphone']]) {
            const select = $(id), selected = select.value;
            select.replaceChildren(new Option(`Default ${fallback.toLowerCase()}`, ''));
            devices.filter(d => d.kind === kind && d.deviceId).forEach((d, n) => select.add(new Option(d.label || `${fallback} ${n + 1}`, d.deviceId)));
            select.value = selected;
        }
    } catch { /* Device labels are optional until permission is granted. */ }
}
async function stopChannel(c) {
    captureRevision[c]++;
    if (c === 'vision') cameraPending = false; else micPending = false;
    if (streams[c]) { streams[c].getTracks().forEach(t => t.stop()); streams[c] = null; }
    if (c === 'audio') {
        audioNode?.disconnect(); audioSource?.disconnect(); audioNode = null; audioSource = null;
        if (audioContext) { const closing = audioContext; audioContext = null; await closing.close().catch(() => {}); }
        drawAudio({}); $('audio-level').textContent = '— dBFS';
    } else { lastCameraTime = -1; $('video').srcObject = null; $('preview').getContext('2d').clearRect(0, 0, 640, 480); $('heatmap').hidden = true; }
    channels[c].active = false; resetView(c, true); $(c + '-empty').hidden = false;
    $(c + '-source-label').textContent = `No ${c === 'vision' ? 'camera' : 'microphone'} connected`;
    updateControls();
}
async function stopAll(cancelConnect = true) {
    if (cancelConnect) { connectRevision++; connectPending = false; }
    const practice = synthetic;
    synthetic = false; fault = false; $('anomaly-button').textContent = 'Add a test fault'; $('anomaly-button').setAttribute('aria-pressed', 'false');
    await stopChannel('vision'); await stopChannel('audio');
    if (practice) { for (const s of Object.values(channels)) s.hasBank = false; updateControls(); }
}
function setInterrupted(c, interrupted) {
    const s = channels[c];
    if (interrupted && !s.interrupted) { s.lastResult = -Infinity; if (!s.importing) s.epoch++; s.busy = false; }
    s.interrupted = interrupted; refreshStation();
}
function watchEnded(stream, c) {
    stream.getTracks().forEach(t => {
        t.addEventListener('mute', () => { if (streams[c] === stream) setInterrupted(c, true); });
        t.addEventListener('unmute', () => { if (streams[c] === stream) setInterrupted(c, false); });
        t.addEventListener('ended', () => {
        if (streams[c] === stream) { inputErrors[c] = `${c === 'vision' ? 'Camera' : 'Microphone'} disconnected. Reconnect it and enable the input to continue.`; stopChannel(c); notice(inputErrors[c], true); }
        });
    });
}
async function startCamera() {
    if (cameraPending) return;
    if (synthetic) await stopAll();
    if (channels.vision.active) { await stopChannel('vision'); notice('Camera released. Other active inputs continue.'); return; }
    const request = ++captureRevision.vision;
    inputErrors.vision = '';
    cameraPending = true; updateControls();
    try {
        requireMedia();
        const device = $('camera-select').value;
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, ...(device ? { deviceId: { exact: device } } : { facingMode: { ideal: 'environment' } }) }, audio: false });
        if (request !== captureRevision.vision) { stream.getTracks().forEach(t => t.stop()); return; }
        streams.vision = stream; $('video').srcObject = stream; await $('video').play(); watchEnded(stream, 'vision');
        if (request !== captureRevision.vision) { stream.getTracks().forEach(t => t.stop()); return; }
        channels.vision.active = true; resetView('vision', true, true); $('vision-empty').hidden = true;
        $('vision-source-label').textContent = stream.getVideoTracks()[0].label || 'Camera input';
        notice('Camera ready. Keep the scene normal, then press Learn normal.'); await enumerate();
    } catch (e) { if (request === captureRevision.vision) { inputErrors.vision = permissionMessage(e, 'Camera'); await stopChannel('vision'); notice(inputErrors.vision, true); } }
    finally { if (request === captureRevision.vision) cameraPending = false; updateControls(); }
}
async function startMic() {
    if (micPending) return;
    if (synthetic) await stopAll();
    if (channels.audio.active) { await stopChannel('audio'); notice('Microphone released. Other active inputs continue.'); return; }
    const request = ++captureRevision.audio;
    inputErrors.audio = '';
    micPending = true; updateControls();
    try {
        requireMedia();
        if (!window.AudioContext || !window.AudioWorkletNode) throw new Error('This browser does not support AudioWorklet. Use a current browser or try sample signals.');
        const device = $('mic-select').value;
        const stream = await navigator.mediaDevices.getUserMedia({ video: false, audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, ...(device ? { deviceId: { exact: device } } : {}) } });
        if (request !== captureRevision.audio) { stream.getTracks().forEach(t => t.stop()); return; }
        streams.audio = stream; watchEnded(stream, 'audio');
        // Request 16 kHz; the worklet uses the actual context rate if the browser
        // chooses another rate. Connected output is always digital silence.
        const context = new AudioContext({ sampleRate: 16000, latencyHint: 'interactive' }); audioContext = context;
        await context.audioWorklet.addModule('./audio-capture.js');
        if (request !== captureRevision.audio) { stream.getTracks().forEach(t => t.stop()); if (context.state !== 'closed') await context.close().catch(() => {}); return; }
        audioSource = context.createMediaStreamSource(stream);
        audioNode = new AudioWorkletNode(context, 'patchcore-capture');
        audioNode.port.onmessage = e => { if (request === captureRevision.audio && audioContext === context) sample('audio', e.data); };
        audioSource.connect(audioNode); audioNode.connect(context.destination); await context.resume();
        if (request !== captureRevision.audio) return;
        context.addEventListener('statechange', () => { if (audioContext === context && channels.audio.active) setInterrupted('audio', context.state !== 'running'); });
        channels.audio.active = true; resetView('audio', true, true); $('audio-empty').hidden = true;
        $('audio-source-label').textContent = stream.getAudioTracks()[0].label || 'Microphone input';
        notice('Microphone ready. Keep the sound normal, then press Learn normal.'); await enumerate();
    } catch (e) { if (request === captureRevision.audio) { inputErrors.audio = permissionMessage(e, 'Microphone'); await stopChannel('audio'); notice(inputErrors.audio, true); } }
    finally { if (request === captureRevision.audio) micPending = false; updateControls(); }
}
async function connectInputs() {
    if (connectPending || cameraPending || micPending) return;
    const revision = ++connectRevision;
    connectPending = true; updateControls();
    try {
        // Release practice inputs once before asking either real device to start.
        if (synthetic) await stopAll(false);
        if (revision !== connectRevision) return;
        const requests = [];
        if (!channels.vision.active) requests.push(startCamera());
        if (!channels.audio.active) requests.push(startMic());
        await Promise.all(requests);
        if (revision !== connectRevision) return;
        const errors = Object.entries(inputErrors).filter(([c, error]) => !channels[c].active && error).map(([, error]) => error);
        const connected = Object.entries(channels).filter(([, s]) => s.active);
        const result = connected.length === 2 ? 'Camera and microphone ready. Press Learn normal once to build their independent references.'
            : connected.length === 1 ? `${connected[0][0] === 'vision' ? 'Camera' : 'Microphone'} ready. Enable the other input to pair them, or learn normal with this input.`
            : 'Inputs are off. Enable a camera or microphone to begin.';
        notice(errors.length ? `${result} ${errors.join(' ')}` : result, errors.length > 0);
    } finally {
        if (revision === connectRevision) connectPending = false;
        updateControls();
    }
}
function learn() {
    const blocked = referenceBlocker();
    if (blocked || Object.values(channels).some(s => s.active && (s.phase === 'learn' || s.phase === 'calibrate'))) { if (blocked) notice(blocked, true); updateControls(); return; }
    regionEditor.edit(false); updateRegionControls();
    for (const c of ['vision', 'audio']) if (channels[c].active) {
        const s = channels[c]; s.epoch++; s.busy = false; s.trained = false; s.hasBank = false; s.history = []; s.phase = 'learn'; s.count = 0; s.threshold = 0; s.regions = null;
        send({ type: 'learn', channel: c });
        $(c + '-verdict').textContent = 'Learning normal'; $(c + '-score').textContent = '—'; $(c + '-verdict').classList.remove('alarm'); clearLiveReadouts(c); drawChart(c);
    }
    fault = false; $('anomaly-button').textContent = 'Add a test fault'; $('anomaly-button').setAttribute('aria-pressed', 'false');
    notice('Learning normal. Keep the process normal until monitoring starts.'); updateControls();
}
function resume() {
    const blocked = referenceBlocker(Object.entries(channels).filter(([, s]) => s.active && s.hasBank && s.phase === 'idle'));
    if (blocked || regionEditor.editing) { if (blocked) notice(blocked, true); updateControls(); return; }
    for (const [c, s] of Object.entries(channels)) if (s.active && s.hasBank && s.phase === 'idle') {
        s.epoch++; s.busy = false; s.trained = false; s.phase = 'calibrate'; s.count = 0; s.history = []; s.threshold = 0; s.regions = null;
        send({ type: 'resume', channel: c });
    }
    notice('Checking the saved reference. Keep the process normal while the alert limit is set.'); updateControls();
}
function sample(c, samples) {
    const s = channels[c], now = performance.now(); if (!ready || engineFailed || document.hidden || s.interrupted || !s.active || s.busy || s.importing || !cadence[c].due(now) || c === 'vision' && regionEditor.editing) return;
    cadence[c].sent(now); s.busy = true; s.busyEpoch = s.epoch; send({ type: 'sample', channel: c, samples, epoch: s.epoch, capturedAt: now }, [samples.buffer]);
}
function cameraFrame() {
    if (!cadence.vision.due(performance.now()) || channels.vision.importing) return;
    if (!$('video').videoWidth) return;
    // A frozen capture track may retain its last image. Rescoring that same
    // frame must not keep the station's input freshness indicator alive.
    if ($('video').currentTime === lastCameraTime) return;
    lastCameraTime = $('video').currentTime;
    const context = $('preview').getContext('2d'), width = 640, height = 480;
    context.fillStyle = '#202522'; context.fillRect(0, 0, width, height);
    const v = $('video'), scale = Math.min(480 / v.videoWidth, 480 / v.videoHeight);
    context.drawImage(v, 80 + (480 - v.videoWidth * scale) / 2, (480 - v.videoHeight * scale) / 2, v.videoWidth * scale, v.videoHeight * scale);
    // Preserve aspect with the same centered black letterbox used by FFmpeg.
    inputContext.fillStyle = '#000'; inputContext.fillRect(0, 0, side, side);
    const ratio = Math.min(side / v.videoWidth, side / v.videoHeight);
    inputContext.drawImage(v, (side - v.videoWidth * ratio) / 2, (side - v.videoHeight * ratio) / 2, v.videoWidth * ratio, v.videoHeight * ratio);
    const rgba = inputContext.getImageData(0, 0, side, side).data, rgb = new Uint8Array(side * side * 3);
    for (let p = 0, q = 0; p < rgba.length; p += 4) { rgb[q++] = rgba[p]; rgb[q++] = rgba[p + 1]; rgb[q++] = rgba[p + 2]; }
    regionEditor.draw(); sample('vision', rgb);
}
function syntheticSignals() {
    const context = inputContext;
    context.fillStyle = '#8c9991'; context.fillRect(0, 0, side, side);
    context.fillStyle = '#29342e'; context.fillRect(0, side * .3, side, side * .43);
    context.strokeStyle = '#778278'; context.lineWidth = 1;
    for (let y = side * .35; y < side * .72; y += side / 9) { context.beginPath(); context.moveTo(0, y); context.lineTo(side, y); context.stroke(); }
    const offset = Math.sin(tick * .17) * 1.7;
    for (const x of [.17, .44, .71]) { context.fillStyle = '#cdd3bf'; context.fillRect(side * x + offset, side * .42, side * .16, side * .16); context.fillStyle = '#a9b09b'; context.fillRect(side * x + offset + 3, side * .44, side * .11, side * .03); }
    if (fault) { context.fillStyle = '#ed6234'; context.beginPath(); context.arc(side * .53, side * .48, side * .12, 0, Math.PI * 2); context.fill(); }
    const preview = $('preview').getContext('2d'); preview.imageSmoothingEnabled = false; preview.fillStyle = '#202522'; preview.fillRect(0, 0, 640, 480); preview.drawImage(inputCanvas, 80, 0, 480, 480);
    const rgba = context.getImageData(0, 0, side, side).data, rgb = new Uint8Array(side * side * 3);
    for (let p = 0, q = 0; p < rgba.length; p += 4) { rgb[q++] = rgba[p]; rgb[q++] = rgba[p + 1]; rgb[q++] = rgba[p + 2]; }
    regionEditor.draw(); sample('vision', rgb);
    const pcm = new Float32Array(8000);
    for (let n = 0; n < pcm.length; n++) { const t = (tick * 8000 + n) / 16000; pcm[n] = .13 * Math.sin(2 * Math.PI * 120 * t) + .035 * Math.sin(2 * Math.PI * 360 * t) + .006 * Math.sin(2 * Math.PI * 51 * t); if (fault) pcm[n] += .25 * Math.sin(2 * Math.PI * 1500 * t) * (.6 + .4 * Math.sin(2 * Math.PI * 17 * t)); }
    sample('audio', pcm); tick++;
}
function drawChart(c) {
    const canvas = $(c + '-chart'), ctx = canvas.getContext('2d'), w = canvas.width, h = canvas.height, s = channels[c];
    ctx.clearRect(0, 0, w, h); ctx.strokeStyle = '#b8c3af'; ctx.lineWidth = 1;
    for (let y = 24; y < h; y += 24) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
    if (!s.history.length) return;
    const threshold = s.threshold * multiplier, max = Math.max(threshold * 1.25, ...s.history, .001), y = v => h - 9 - v / max * (h - 18);
    if (threshold > 0) { ctx.strokeStyle = colors.orange; ctx.setLineDash([5, 5]); ctx.beginPath(); ctx.moveTo(0, y(threshold)); ctx.lineTo(w, y(threshold)); ctx.stroke(); ctx.setLineDash([]); }
    ctx.strokeStyle = colors.ink; ctx.lineWidth = 2; ctx.beginPath();
    s.history.forEach((v, i) => { const x = 5 + i / 299 * (w - 10); if (i) ctx.lineTo(x, y(v)); else ctx.moveTo(x, y(v)); }); ctx.stroke();
}
function drawAudio(data) {
    const ctx = $('spectrum').getContext('2d'), w = 640, h = 205; ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = '#adbf9e'; ctx.lineWidth = 1;
    for (let y = 40; y < h; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
    if (data.spectrum) { ctx.fillStyle = colors.ink; const bw = w / data.spectrum.length; data.spectrum.forEach((v, n) => ctx.fillRect(n * bw + 2, h - v * (h - 10), bw - 5, Math.max(2, v * (h - 10)))); }
    const wave = $('waveform').getContext('2d'); wave.clearRect(0, 0, 640, 62); wave.strokeStyle = colors.ink; wave.lineWidth = 1.3; wave.beginPath();
    (data.waveform || []).forEach((v, n, all) => { const x = n / (all.length - 1) * 640, y = 31 - v * 29; if (n) wave.lineTo(x, y); else wave.moveTo(x, y); }); wave.stroke();
    if (Number.isFinite(data.rms)) $('audio-level').textContent = `${Math.max(-120, 20 * Math.log10(Math.max(data.rms, 1e-6))).toFixed(0)} dBFS`;
}
function drawHeatmap(data) {
    const ctx = $('heatmap').getContext('2d'); ctx.clearRect(0, 0, 640, 480);
    if (!data.patches || !data.width) return;
    const g = modelGeometry(), regions = data.regions || [{ crop: null, score: data.score, threshold: data.threshold, patches: data.patches }];
    channels.vision.regions = regions;
    for (const r of regions) {
        const c = r.crop || { x: 0, y: 0, width: 1, height: 1 }, max = Math.max(r.threshold * multiplier, r.score, .001);
        r.patches.forEach((p, i) => { const strength = Math.max(0, Math.min(1, p / max)); ctx.fillStyle = `rgba(237,${Math.round(190 - strength * 100)},45,${strength * .8})`; ctx.fillRect(g.x + (c.x + i % data.width / data.width * c.width) * g.size, g.y + (c.y + Math.floor(i / data.width) / data.height * c.height) * g.size, c.width * g.size / data.width + 1, c.height * g.size / data.height + 1); });
    }
    $('heatmap').hidden = !heatmap;
}
function refreshRegionReadouts() {
    const s = channels.vision;
    const current = channelState({ channel: s, kind: 'vision', ready, engineFailed, hidden: document.hidden, synthetic, editing: regionEditor.editing, now: performance.now(), multiplier });
    const regions = current.live ? s.regions || [] : [];
    regionEditor.scores = regions.map(r => ({ alarm: r.score > r.threshold * multiplier })); regionEditor.draw();
    $('region-readouts').replaceChildren(...(regionEditor.crops.length ? regions.map((r, index) => {
        const el = document.createElement('span'); el.textContent = `Region ${(r.index ?? index) + 1}: ${r.score.toFixed(2)} / ${(r.threshold * multiplier).toFixed(2)}`;
        el.classList.toggle('alarm', r.score > r.threshold * multiplier); return el;
    }) : []));
}
function updateVerdict(c) {
    const s = channels[c], v = $(c + '-verdict');
    if (s.phase !== 'monitor' || !s.active) return;
    if (document.hidden || s.interrupted || performance.now() - s.lastResult > STALE_MS || c === 'vision' && regionEditor.editing) { v.textContent = 'No live inspection'; v.classList.remove('alarm'); return; }
    const alarm = c === 'vision' && s.regions ? s.regions.some(r => r.score > r.threshold * multiplier) : s.history.length && s.history[s.history.length - 1] > s.threshold * multiplier;
    v.textContent = alarm ? 'Change detected' : 'Within normal range'; v.classList.toggle('alarm', Boolean(alarm));
}
function message(data) {
    if (data.type === 'reviewed' || data.type === 'error' && data.request === 'review') {
        // A decision owns one captured example and reply token, even if input
        // freshness changes while the worker completes the operation.
        const pending = reviewPending;
        if (!pending || data.reviewId !== pending.reviewId || data.channel !== pending.channel || data.epoch !== pending.epoch) return;
        reviewPending = null;
        if (data.type === 'reviewed') {
            reviewKey = ''; $('review-select').value = '';
            if (!pending.accept) notice('Example rejected. Choose another captured example to review.');
        } else {
            reviewKey = sampling.pending.some(c => c.key === pending.key) ? pending.key : '';
            $('review-select').value = reviewKey; notice(`${data.message} Review the captured example and try again.`, true);
        }
        renderReview(); updateControls(); return;
    }
    if (data.channel && data.epoch !== undefined && data.epoch !== channels[data.channel]?.epoch) return;
    if (data.type === 'gpu') {
        $('compute-backend').querySelector('option[value=gpu]').disabled = !data.available;
        $('gpu-status').textContent = Number.isFinite(data.gpuMs) ? `${data.active ? 'WebGPU active' : 'Rust CPU active'} · CPU ${data.cpuMs.toFixed(1)} ms / GPU ${data.gpuMs.toFixed(1)} ms · max feature error ${data.maxError.toExponential(1)}. ${data.reason}` : `Rust CPU active · ${data.reason}`;
        return;
    }
    if (data.type === 'tuning') { $('engine-status').textContent = 'Checking this device…'; $('runtime-status').textContent = `Measuring MobileNetV4 ${data.modelId || 'small'} at ${data.side} × ${data.side}.`; return; }
    if (data.type === 'geometry') {
        side = data.side; inputCanvas.width = side; inputCanvas.height = side;
        for (const [key, preview] of previews) if (preview.channel === 'vision') previews.delete(key);
        $('engine-status').textContent = 'Detector ready'; $('runtime-status').textContent = `MobileNetV4 ${data.modelId || 'small'}, ${side} × ${side} input, matching the saved reference.`; return;
    }
    if (data.type === 'sampling') { updateSampling(data); return; }
    if (data.type === 'regions') {
        // The detector echoes f32 coordinates. Acknowledging the committed
        // layout must not reset selection or cancel a newer pointer gesture.
        const committed = regionEditor.committed;
        const unchanged = committed.length === data.crops.length && committed.every((crop, index) => ['x', 'y', 'width', 'height'].every(key => Math.fround(crop[key]) === Math.fround(data.crops[index][key])));
        if (unchanged || regionEditor.drag) return;
        const selected = regionEditor.selected; regionEditor.set(data.crops, false); regionEditor.select(Math.min(selected, data.crops.length - 1)); updateRegionControls(); return;
    }
    if (data.type === 'accepted') { const s = channels[data.channel]; s.trained = false; s.history = []; s.threshold = 0; s.regions = null; drawChart(data.channel); notice('Example added. Keep the process normal while the alert limit is checked. Suggestions are now off for this input.'); updateControls(); return; }
    if (data.type === 'recalibrate') { const s = channels[data.channel]; s.hasBank = true; s.trained = false; s.history = []; s.threshold = 0; s.regions = null; $(data.channel + '-verdict').classList.remove('alarm'); $(data.channel + '-verdict').textContent = 'Calibrating'; $(data.channel + '-score').textContent = '—'; drawChart(data.channel); notice(`${data.reason}. Keep the process normal for eight fresh calibration samples; alarms resume afterward.`); updateControls(); return; }
    if (data.type === 'ready') {
        ready = true; side = data.side; inputCanvas.width = side; inputCanvas.height = side;
        cadence.vision = new RuntimeCadence(data.interval);
        $('ready-led').classList.add('green'); $('engine-status').textContent = 'Detector ready';
        $('runtime-status').textContent = `MobileNetV4 ${data.modelId || 'small'}, ${side} × ${side} input; up to ${(1000 / cadence.vision.interval).toFixed(1)} visual samples per second. ${data.withinBudget ? 'Performance checked on this device.' : 'Capture rate adjusted to give inspection enough processing time.'}`;
        notice('Ready. Enable a camera or microphone, then Learn normal. Or try the demo.', false, true); updateControls(); enumerate();
        if (query.get('demo') === '1' && !Object.values(channels).some(s => s.active)) startDemo();
        return;
    }
    if (data.type === 'error') {
        if (data.channel) { channels[data.channel].busy = false; if (data.request === 'import') channels[data.channel].importing = false; if (data.request === 'sample') channels[data.channel].lastResult = -Infinity; }
        notice(data.message, true);
        if (data.request === 'init') { $('engine-status').textContent = 'Engine unavailable'; $('ready-led').classList.remove('green'); }
        if (data.request === 'init') engineFailed = true;
        updateControls();
        return;
    }
    if (data.type === 'export') {
        const url = URL.createObjectURL(new Blob([data.bytes], { type: 'application/octet-stream' })), link = document.createElement('a'); link.href = url; link.download = `patchcore-${data.channel}-normal.${data.bundle ? 'pcbundle' : 'pcb'}`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 3000); notice(`${data.channel === 'vision' ? 'Camera' : 'Sound'} reference downloaded. Load this file to use it again.`); return;
    }
    const c = data.channel, s = channels[c]; if (!s) return;
    if (data.type === 'result') {
        // Even a discarded old result completes its one outstanding sample.
        if (s.busyEpoch === data.epoch) s.busy = false; if (!s.active || data.epoch !== s.epoch) return;
        s.lastResult = data.capturedAt ?? performance.now();
        cadence[c].observe(Math.max(data.elapsed, performance.now() - s.lastResult));
        total++; $('sample-count').textContent = `${total.toLocaleString()} readings · not saved`;
        s.phase = data.phase; s.count = data.count;
        if (Number.isFinite(data.threshold) && data.threshold > 0) s.threshold = data.threshold;
        $(c + '-phase').textContent = phaseText(data); $(c + '-latency').textContent = `${data.elapsed.toFixed(0)} ms / ${(1000 / cadence[c].interval).toFixed(1)} Hz / ${c === 'vision' ? data.backend || 'Rust WASM' : 'Rust WASM'}`;
        if (c === 'audio') drawAudio(data); else drawHeatmap(data);
        if (Number.isFinite(data.score)) {
            let displayed = data.score;
            const regions = c === 'vision' && regionEditor.crops.length && data.regions;
            if (regions && s.phase === 'monitor') { displayed = Math.max(...regions.map(r => r.score / Math.max(.001, r.threshold))); s.threshold = 1; }
            if (c === 'vision') {
                $('vision-meter-label').textContent = regions && s.phase === 'monitor' ? 'Highest region distance / threshold' : 'Visual distance';
            }
            $(c + '-score').textContent = displayed.toFixed(regions && s.phase === 'monitor' ? 2 : 3) + (regions && s.phase === 'monitor' ? '×' : '');
            if (s.phase === 'monitor') {
                s.history.push(displayed); if (s.history.length > 300) s.history.shift();
                s.readings.push({ at: new Date().toISOString(), score: displayed, threshold: s.threshold, multiplier, synthetic }); if (s.readings.length > 300) s.readings.shift();
            } drawChart(c);
        }
        if (c === 'vision') refreshRegionReadouts();
        if (s.phase === 'monitor') { s.trained = true; s.hasBank = true; updateVerdict(c); if (['vision', 'audio'].every(k => !channels[k].active || channels[k].phase === 'monitor')) notice(synthetic ? 'Demo ready. Add a test fault, or enable a real input.' : 'Monitoring. Check any change detected. Learn again only when the process is normal.', false, true); }
        else $(c + '-verdict').textContent = s.phase === 'learn' ? 'Learning normal' : s.phase === 'calibrate' ? 'Calibrating' : 'Ready to learn';
        updateControls();
    } else if (data.type === 'state') { s.importing = false; s.phase = data.phase; if (s.phase === 'monitor') s.trained = true; else if (s.phase === 'learn' || s.phase === 'calibrate') { s.trained = false; $(c + '-verdict').classList.remove('alarm'); $(c + '-verdict').textContent = s.phase === 'calibrate' ? 'Calibrating' : 'Learning normal'; $(c + '-score').textContent = '—'; } $(c + '-phase').textContent = phaseText(data); updateControls(); }
}

$('compute-backend').addEventListener('change', e => send({ type: 'gpu-policy', policy: e.target.value }));
$('roi-edit').addEventListener('click', () => { regionEditor.edit(!regionEditor.editing); $('vision-phase').textContent = regionEditor.editing ? 'Editing regions · paused' : phaseText({ channel: 'vision', ...channels.vision }); updateRegionControls(); });
$('roi-add').addEventListener('click', () => { regionEditor.add(); updateRegionControls(); });
$('roi-delete').addEventListener('click', () => regionEditor.remove());
$('roi-clear').addEventListener('click', () => { regionEditor.set([]); regionEditor.edit(false); updateRegionControls(); });
$('roi-select').addEventListener('change', e => regionEditor.select(Number(e.target.value)));
$('roi-save').addEventListener('click', () => { const url = URL.createObjectURL(new Blob([JSON.stringify({ version: 1, crops: regionEditor.crops }, null, 2) + '\n'], { type: 'application/json' })); const a = document.createElement('a'); a.href = url; a.download = 'patchcore.regions.json'; a.click(); setTimeout(() => URL.revokeObjectURL(url), 3000); });
async function loadLayout(file) { if (!file) return; if (file.size > 65536) { notice('A region layout must be smaller than 64 KiB.', true); return; } try { regionEditor.set(validateLayout(JSON.parse(await file.text()))); regionEditor.edit(true); updateRegionControls(); } catch (e) { notice(`Region layout rejected: ${e.message}`, true); } }
$('roi-load').addEventListener('change', e => { loadLayout(e.target.files[0]); e.target.value = ''; });
$('roi-canvas').parentElement.addEventListener('dragover', e => { e.preventDefault(); });
$('roi-canvas').parentElement.addEventListener('drop', e => { e.preventDefault(); loadLayout(e.dataTransfer.files[0]); });
for (const c of ['vision', 'audio']) $(c + '-arm').addEventListener('click', () => { const armed = $(c + '-arm').getAttribute('aria-pressed') === 'true'; send({ type: 'arm', channel: c, enabled: !armed }); });
$('review-select').addEventListener('change', e => { if (reviewPending) { e.target.value = reviewKey; return; } reviewKey = e.target.value; renderReview(); updateControls(); });
for (const [id, accept] of [['review-accept', true], ['review-reject', false]]) $(id).addEventListener('click', () => {
    if (!ready || engineFailed || reviewPending) return;
    const candidate = sampling.pending.find(c => c.key === reviewKey); if (!candidate) return;
    const s = channels[candidate.channel], blocked = accept && reviewAcceptanceBlocker(candidate);
    if (blocked) { notice(blocked, true); refreshReviewControls(); return; }
    reviewPending = { key: candidate.key, channel: candidate.channel, region: candidate.region, id: candidate.id, accept, epoch: s.epoch, reviewId: ++reviewSequence };
    send({ type: 'review', ...reviewPending }); renderReview(); updateControls();
});
$('review-play').addEventListener('click', async () => { const p = previews.get(reviewKey); if (p?.channel !== 'audio') return; const context = new AudioContext({ sampleRate: 16000 }); const buffer = context.createBuffer(1, p.values.length, 16000); buffer.copyToChannel(p.values, 0); const source = context.createBufferSource(); source.buffer = buffer; source.connect(context.destination); source.onended = () => context.close(); await context.resume(); source.start(); });
$('camera-button').addEventListener('click', startCamera);
$('mic-button').addEventListener('click', startMic);
$('connect-button').addEventListener('click', connectInputs);
$('camera-select').addEventListener('change', async () => { if (channels.vision.active && !synthetic) { await stopChannel('vision'); await startCamera(); } });
$('mic-select').addEventListener('change', async () => { if (channels.audio.active && !synthetic) { await stopChannel('audio'); await startMic(); } });
$('learn-button').addEventListener('click', () => {
    const blocked = referenceBlocker(); if (blocked) { notice(blocked, true); updateControls(); return; }
    if (Object.values(channels).some(s => s.active && s.hasBank)) confirmAction('Replace the normal reference?', 'Save each reference below its preview first if you need it. This replaces learning for every enabled input. Keep the process normal until monitoring starts.', 'Replace & learn normal', learn);
    else learn();
});
$('resume-button').addEventListener('click', () => confirmAction('Use the retained normal reference?', 'Use the same camera view and sound setup as before. Keep the process normal while the alert limit is checked. Monitoring then resumes.', 'Check reference & resume', resume));
$('stop-button').addEventListener('click', async () => {
    const wasDemo = synthetic;
    await stopAll();
    notice(wasDemo ? 'Inputs stopped. Demo learning cleared. Try a new demo, or enable a real input.'
        : Object.values(channels).some(s => s.hasBank) ? 'Inputs stopped. Save each reference below its preview to keep it after closing this page.'
        : 'Inputs stopped. Camera and microphone are off. Enable an input to start again.');
});
$('notice-dismiss').addEventListener('click', () => {
    noticePinned = false; noticeHoldUntil = 0;
    $('notice').hidden = true; $('notice-panel').hidden = true;
});
async function startDemo() { await stopAll(); synthetic = true; tick = 0; for (const c of ['vision', 'audio']) { channels[c].active = true; resetView(c, false, true); $(c + '-empty').hidden = true; $(c + '-source-label').textContent = 'Demo signal · not a live input'; } updateControls(); learn(); }
$('demo-button').addEventListener('click', () => {
    if (Object.values(channels).some(s => s.hasBank || s.active)) confirmAction('Switch to practice signals?', 'This turns off real inputs and replaces learning in this page. Save each reference first if you need it. The demo uses sample camera images and sound.', 'Start demo', startDemo);
    else startDemo();
});
$('anomaly-button').addEventListener('click', () => { fault = !fault; $('anomaly-button').textContent = fault ? 'Restore normal' : 'Add a test fault'; $('anomaly-button').setAttribute('aria-pressed', String(fault)); if (Object.values(channels).some(s => s.active && s.phase !== 'monitor')) notice('For a useful baseline, restore normal and let learning and calibration finish before introducing a fault.'); });
function setSensitivity(value) {
    if (!Number.isFinite(value)) return;
    multiplier = Math.max(.5, Math.min(2, Math.round(value * 20) / 20));
    $('sensitivity').value = String(multiplier);
    $('sensitivity-value').textContent = multiplier.toFixed(2) + '×';
    $('sensitivity-more').disabled = multiplier <= .5;
    $('sensitivity-less').disabled = multiplier >= 2;
    for (const c of ['vision', 'audio']) { drawChart(c); updateVerdict(c); }
    refreshRegionReadouts();
    refreshStation();
}
$('sensitivity').addEventListener('input', e => setSensitivity(Number(e.target.value)));
$('sensitivity-more').addEventListener('click', () => setSensitivity(multiplier - .05));
$('sensitivity-less').addEventListener('click', () => setSensitivity(multiplier + .05));
$('heatmap-button').addEventListener('click', () => { heatmap = !heatmap; $('heatmap').hidden = !heatmap; $('heatmap-button').textContent = 'Change map ' + (heatmap ? 'on' : 'off'); $('heatmap-button').setAttribute('aria-pressed', String(heatmap)); refreshStation(); });
for (const c of ['vision', 'audio']) {
    $(c + '-save').addEventListener('click', () => send({ type: 'export', channel: c }));
    $(c + '-load').addEventListener('change', async e => {
        const file = e.target.files[0]; e.target.value = ''; if (!file) return;
        if (file.size > 128 * 1024 * 1024 + 64) { notice('This reference is too large. Choose a file smaller than 128 MiB.', true); return; }
        const s = channels[c]; if (!s.active || s.importing) return;
        const epoch = ++s.epoch; s.busy = false; s.importing = true; s.lastResult = -Infinity;
        notice(`Loading ${c === 'vision' ? 'camera' : 'sound'} reference. Use the same view and sound setup as before.`); updateControls();
        try {
            const bytes = new Uint8Array(await file.arrayBuffer());
            if (s.epoch !== epoch || !s.active || !s.importing) return;
            send({ type: 'import', channel: c, bytes }, [bytes.buffer]);
        } catch { if (s.epoch === epoch && s.importing) { s.importing = false; notice('This reference could not be read. Select the saved file again.', true); updateControls(); } }
    });
    drawChart(c);
}
drawAudio({});
$('operator-button').addEventListener('click', () => { const enabled = !document.body.classList.contains('operator-mode'); setOperator(enabled); if (enabled) { awakeWanted = true; requestAwake(); $('instrument').scrollIntoView({ block: 'start' }); } });
$('station-name').addEventListener('input', e => { const value = e.target.value.trim(); $('instrument-title').textContent = value || 'Local inspection station'; preference('station', value); });
$('awake-button').addEventListener('click', async () => { if (wakeLock) { awakeWanted = false; await wakeLock.release(); } else { awakeWanted = true; await requestAwake(); } });
$('fullscreen-button').addEventListener('click', async () => {
    try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else if (document.documentElement.requestFullscreen) await document.documentElement.requestFullscreen();
        else $('display-status').textContent = 'Use Safari’s Share menu → Add to Home Screen for an app-style display on iPad. Operator view is ready in this browser.';
    } catch { $('display-status').textContent = 'Full screen is unavailable in this browser. Use operator view or add the page to your Home Screen.'; }
});
document.addEventListener('fullscreenchange', () => { $('fullscreen-button').textContent = document.fullscreenElement ? 'Exit full screen' : 'Full screen'; });
$('history-save').addEventListener('click', () => downloadText(csvHistory(channels, multiplier), 'patchcore-readings.csv', 'text/csv;charset=utf-8'));
document.addEventListener('visibilitychange', () => {
    // Imports already disarm capture and own their epoch until completion.
    // Keep that reply address stable while invalidating every live reading.
    for (const s of Object.values(channels)) if (s.active) { s.lastResult = -Infinity; if (!s.importing) s.epoch++; s.busy = false; }
    if (!document.hidden) { requestAwake(); if (audioContext?.state === 'suspended') audioContext.resume().catch(() => {}); }
    refreshStation();
});
setInterval(() => {
    if (!document.hidden && ready) {
        if (synthetic && ['vision', 'audio'].some(c => channels[c].active && !channels[c].busy && cadence[c].due(performance.now()))) syntheticSignals();
        else if (!synthetic && channels.vision.active && !channels.vision.busy) cameraFrame();
    }
}, 50);
setInterval(refreshStation, 500);
window.addEventListener('pagehide', e => {
    connectRevision++; connectPending = false;
    for (const c of ['vision', 'audio']) { captureRevision[c]++; streams[c]?.getTracks().forEach(t => t.stop()); streams[c] = null; channels[c].active = false; resetView(c, true); }
    audioNode?.disconnect(); audioSource?.disconnect(); audioNode = null; audioSource = null; audioContext?.close().catch(() => {}); audioContext = null;
    if (synthetic) for (const s of Object.values(channels)) s.hasBank = false;
    synthetic = false; cameraPending = false; micPending = false;
    if (!e.persisted) worker?.terminate();
});
window.addEventListener('pageshow', e => { if (e.persisted) { $('video').srcObject = null; for (const c of ['vision', 'audio']) { $(c + '-empty').hidden = false; $(c + '-source-label').textContent = 'Input released'; } updateControls(); notice('Inputs were released while away. Enable an input, then resume its retained reference or learn normal.'); } });
try {
    if (!window.WebAssembly || !window.Worker) throw new Error('This browser needs WebAssembly and module workers. Open this page in a current Safari, Chrome, Edge, or Firefox browser.');
    worker = new Worker('./detector-worker.js', { type: 'module' }); worker.onmessage = e => message(e.data);
    worker.onerror = e => { engineFailed = true; ready = false; $('ready-led').classList.remove('green'); stopAll(); notice(`The inspection engine stopped. Reload the page to retry. ${e.message || ''}`, true); $('engine-status').textContent = 'Engine unavailable'; updateControls(); };
    send({ type: 'init' });
} catch (e) { engineFailed = true; notice(e.message, true); $('engine-status').textContent = 'Engine unavailable'; updateControls(); }
