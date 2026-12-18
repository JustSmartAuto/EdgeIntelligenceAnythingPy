// Pure presentation rules: a retained score must never imply a live inspection.
export const STALE_MS = 4000;

// Beyond this range the operator decision is already clear. Keep the live
// reading short; exact distances remain available in details and CSV readings.
export function formatInspectionRatio(ratio) {
    if (!Number.isFinite(ratio) || ratio < 0) return '—';
    return ratio > 100 ? '>100×' : ratio.toFixed(2) + '×';
}

// Keep a rolling service-time estimate. React quickly to sustained overload,
// recover gradually, and never change the model behind a learned reference.
export class RuntimeCadence {
    constructor(initial = 200, minimum = 200) { this.minimum = minimum; this.interval = Math.max(minimum, Math.min(60000, Number.isFinite(initial) ? initial : minimum)); this.timings = []; this.lastSent = -Infinity; }
    due(now) { return now - this.lastSent >= this.interval; }
    sent(now) { this.lastSent = now; }
    observe(elapsed) {
        if (!Number.isFinite(elapsed) || elapsed <= 0) return;
        this.timings.push(elapsed); if (this.timings.length > 7) this.timings.shift();
        if (this.timings.length < 3) return;
        const sorted = this.timings.slice().sort((a, b) => a - b), estimate = sorted[Math.floor(sorted.length / 2)];
        const target = Math.max(this.minimum, Math.min(60000, Math.round(estimate / .7)));
        this.interval = target > this.interval ? target : Math.max(target, this.interval * .95);
    }
}

const inputName = kind => kind === 'audio' ? 'Microphone' : 'Camera';
const signalName = kind => kind === 'audio' ? 'Audio' : 'Visual';
const isFresh = (channel, now) => Number.isFinite(channel.lastResult) && Number.isFinite(now)
    && now >= channel.lastResult && now - channel.lastResult <= STALE_MS;
const learningProgress = channel => {
    const count = Number.isFinite(channel.count) ? Math.max(0, channel.count) : 0;
    return channel.phase === 'learn' ? Math.min(count / 24, 1) * .75 : .75 + Math.min(count / 8, 1) * .25;
};

function inspectionRatio(channel, multiplier) {
    if (!(Number.isFinite(multiplier) && multiplier > 0)) return null;
    const measurements = channel.regions?.length ? channel.regions : [{
        score: channel.history?.at(-1), threshold: channel.threshold,
    }];
    if (measurements.some(({ score, threshold }) => !Number.isFinite(score) || score < 0
        || !Number.isFinite(threshold) || threshold <= 0)) return null;
    const ratio = Math.max(...measurements.map(({ score, threshold }) => score / (threshold * multiplier)));
    return Number.isFinite(ratio) ? ratio : null;
}

// Ratios compare each input with its own calibrated reference. Never compare
// raw camera and microphone distances, or retain a live meter after an input stops.
export function channelState({ channel, kind = 'vision', ready, engineFailed = false, hidden = false, synthetic = false, editing = false, now, multiplier = 1 }) {
    const input = inputName(kind), signal = signalName(kind);
    const state = (tone, title, detail, { ratio = null, progress = null, live = false } = {}) => ({
        tone, title: synthetic ? `Sample · ${title}` : title, detail, ratio, progress, live,
    });
    if (engineFailed) return state('error', 'Inspection unavailable', 'Reload the station to restart the engine.');
    if (!ready) return state('working', 'Engine starting', `Getting ${input.toLowerCase()} inspection ready.`);
    if (!channel.active) return state('idle', `${input} off`, `Enable ${input.toLowerCase()} to start.`);
    if (hidden) return state('warning', 'Inspection paused', 'Keep this page visible to receive fresh readings.');
    if (channel.importing) return state('working', 'Loading reference', `Loading the saved ${signal.toLowerCase()} reference. Wait for loading and calibration to finish before inspection resumes.`);
    if (channel.interrupted) return state('warning', `${input} interrupted`, 'Check the device connection and enable the input again.');
    if (editing && kind === 'vision') return state('warning', 'Editing regions', 'Finish editing, then learn normal for the new camera view.');
    if (!isFresh(channel, now)) return state('warning', 'Waiting for input', `No fresh ${input.toLowerCase()} reading. Check the input and reconnect it if needed.`);
    if (channel.phase === 'learn') return state('working', 'Learning normal', `Keep the process normal while ${input.toLowerCase()} learns.`, { progress: learningProgress(channel) });
    if (channel.phase === 'calibrate') return state('working', 'Checking reference', `Setting the alert limit. Monitoring starts automatically.`, { progress: learningProgress(channel) });
    if (channel.phase !== 'monitor') return state('ready', 'Ready to learn', `Run the process normally, then press Learn normal.`);
    const ratio = inspectionRatio(channel, multiplier);
    if (ratio === null) return state('working', 'Waiting for a reading', `Waiting for a calibrated ${signal.toLowerCase()} measurement.`);
    return ratio > 1
        ? state('alarm', `${signal} change detected`, `Above the alert limit. Check the process.`, { ratio, live: true })
        : state('normal', 'Within normal range', synthetic ? 'Demo signal. Enable a real input to inspect your process.' : `${input} is monitoring for changes.`, { ratio, live: true });
}

export function stationState({ ready, engineFailed = false, hidden = false, synthetic = false, editing = false, channels, now, multiplier = 1 }) {
    const entries = Object.entries(channels).filter(([, channel]) => channel.active);
    const active = entries.map(([, channel]) => channel);
    const stage = !ready || !active.length ? 'connect' : active.every(s => s.phase === 'monitor' && !s.importing) ? 'monitor' : 'learn';
    const state = (tone, title, detail, progress = null) => ({ tone, title: synthetic ? `Sample · ${title}` : title, detail, progress, stage });
    if (engineFailed) return state('error', 'Inspection unavailable', 'Reload the station to restart the engine.');
    if (!ready) return state('working', 'Starting the inspection engine', 'Inputs stay off until you enable them.');
    if (!active.length) return state('idle', 'Connect your process', 'Enable camera, microphone, or both. Or try the demo.');
    if (hidden) return state('warning', 'Inspection suspended', 'Keep this page visible. Check both inputs when you return.');
    // One input's setup, interruption, or camera editing must never hide a
    // fresh alarm from the other input. Reuse the individual live guards so
    // retained scores from unavailable inputs cannot raise a station alarm.
    const summaries = entries.map(([kind, channel]) => [kind, channelState({ channel, kind, ready, engineFailed, hidden, synthetic, editing, now, multiplier })]);
    const alarms = summaries.filter(([, summary]) => summary.live && summary.tone === 'alarm');
    if (alarms.length) {
        const unavailable = summaries.filter(([, summary]) => !summary.live).map(([kind, summary]) =>
            editing && kind === 'vision'
                ? 'Camera inspection is paused while regions are edited.'
                : `${inputName(kind)} is not monitoring: ${summary.title.replace(/^Sample · /, '').toLowerCase()}.`);
        const detail = ['Check the highlighted input and the process. Learn again only when the process is normal.', ...unavailable].join(' ');
        return state('alarm', alarms.length > 1 ? 'Visual + audio changes' : `${signalName(alarms[0][0])} change detected`, detail);
    }
    const importing = entries.filter(([, channel]) => channel.importing);
    if (importing.length) {
        const inputs = importing.map(([kind]) => inputName(kind).toLowerCase()).join(' + ');
        return state('working', importing.length > 1 ? 'Loading references' : 'Loading reference', `Loading the saved reference for ${inputs}. Wait for loading and calibration to finish before inspection resumes.`);
    }
    if (active.some(s => s.interrupted)) return state('warning', 'Input interrupted', 'Check the device connection and enable the input again.');
    if (editing && channels.vision?.active) return state('warning', 'Editing detection regions', 'Finish editing, then learn normal for the new view. Camera inspection is paused.');
    if (active.some(s => !isFresh(s, now))) return state('warning', 'Waiting for a fresh input', 'Readings have stopped. Check the device and reconnect if needed.');
    const learning = active.filter(s => s.phase === 'learn' || s.phase === 'calibrate');
    if (learning.length) {
        const calibrating = learning.every(s => s.phase === 'calibrate');
        const progress = Math.min(...learning.map(learningProgress));
        const subject = entries.filter(([, s]) => learning.includes(s)).map(([kind]) => inputName(kind).toLowerCase()).join(' + ');
        return state('working', calibrating ? 'Checking the normal reference' : 'Learning normal operation', `Keep ${subject} on the normal process. Monitoring starts automatically after the alert-limit check.`, progress);
    }
    if (active.some(s => s.phase !== 'monitor')) return state('ready', 'Ready to learn', 'Run the process normally, then press Learn normal. Or load a saved reference.');
    if (active.some(s => inspectionRatio(s, multiplier) === null)) return state('working', 'Waiting for a calibrated reading', 'The normal reference is being checked.');
    const inputs = entries.map(([kind]) => inputName(kind)).join(' + ');
    return state('normal', 'Within normal range', synthetic ? 'Demo signals. Enable a real input to inspect your process.' : `${inputs} ${active.length > 1 ? 'are' : 'is'} monitoring. Check the process if a change is detected.`);
}

export function csvHistory(channels, multiplier = 1) {
    const rows = ['recorded_at,channel,score,threshold,above_threshold,source'];
    for (const [channel, state] of Object.entries(channels)) for (const sample of state.readings || []) {
        const threshold = sample.threshold * (sample.multiplier ?? multiplier);
        rows.push([sample.at, channel, sample.score, threshold, sample.score > threshold, sample.synthetic ? 'sample' : 'device'].join(','));
    }
    return rows.join('\r\n') + '\r\n';
}
