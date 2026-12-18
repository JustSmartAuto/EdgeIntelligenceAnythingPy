import init, { Detector } from './wasm/patchcore_web.js';
import { benchmarkGpu, loadModelBundle, medianTiming, runtimeCandidates, selectRuntime } from './webgpu.js';

// The promise chain serializes GPU readbacks, bank changes, and review actions.
// Main submits at most one outstanding sample per channel; no frame backlog.
let detector, modelBytes, selectedModel, bundledModels = [], crops = [], queue = Promise.resolve();
let gpu = { policy: 'auto', active: false, engine: null, reason: 'Checking acceleration' };
const channels = { vision: state(), audio: state() };
const LEARN = 24, CALIBRATE = 8;
let previewKeys = new Set();
function state(epoch = 0) { return { phase: 'idle', count: 0, calibration: [], threshold: 0, epoch }; }
function reply(data, transfer = []) { self.postMessage(data, transfer); }
function channelState(channel) { const s = channels[channel]; reply({ type: 'state', channel, epoch: s.epoch, phase: s.phase, count: s.count, total: s.phase === 'learn' ? LEARN : CALIBRATE, threshold: s.threshold }); }
function samplingStatus(channel, samples) {
    const status = JSON.parse(detector.sampling_status()), previews = [], transfer = [];
    for (const candidate of status.pending) if (candidate.channel === channel && !previewKeys.has(candidate.key) && samples) {
        const values = channel === 'vision' ? detector.prepare_image(samples, candidate.region) : samples.slice();
        previews.push({ key: candidate.key, channel, values }); transfer.push(values.buffer);
    }
    previewKeys = new Set(status.pending.map(candidate => candidate.key));
    reply({ type: 'sampling', ...status, previews }, transfer);
}
function gpuStatus() {
    const { policy, active, reason, cpuMs, gpuMs, maxError, maxRelative } = gpu;
    reply({ type: 'gpu', policy, active, available: Boolean(gpu.engine && !gpu.engine.lost), reason, cpuMs, gpuMs, maxError, maxRelative });
}
function modelAtSize(bytes, side) {
    const variant = bytes.slice(); new DataView(variant.buffer).setUint32(12, side, true); return variant;
}
async function measureGpu(bytes, candidate, score = () => {}) {
    let measured;
    measured = await benchmarkGpu(bytes, rgb => candidate.reference_features(rgb), reason => {
        if (gpu.engine !== measured?.engine) return;
        gpu.active = false; gpu.reason = reason; recalibrateVision('WebGPU became unavailable; CPU fallback'); gpuStatus();
    }, score);
    return measured;
}
export function singleRegionBenchmark(model, side, bankBytes) {
    // GPU parity compares one crop at a time. Retain the first saved region's
    // real bank and fingerprint in an isolated detector so the scoring shape
    // matches that crop without altering the deployed multi-region baseline.
    const bundle = JSON.parse(new TextDecoder().decode(bankBytes));
    const first = { format: 'patchcore-roi-banks-v1', crops: [bundle.crops[0]], banks: [bundle.banks[0]] };
    const candidate = Detector.with_input_size(model, side);
    try {
        candidate.set_regions(JSON.stringify(first.crops));
        candidate.import_bank('vision', new TextEncoder().encode(JSON.stringify(first)));
        return candidate;
    } catch (error) { candidate.free(); throw error; }
}
async function tune(models) {
    const started = performance.now(), exhausted = new Set(), evaluations = []; let selected;
    for (const { model, side } of runtimeCandidates(models)) {
        // Bound both the candidate count and startup work. One in-flight
        // inference cannot be preempted. Every architecture receives its 32px
        // probe before the soft budget may stop the interleaved size search.
        if (side > 32 && performance.now() - started > 4000) break;
        if (exhausted.has(model.id)) continue;
        const bytes = model.bytes;
        reply({ type: 'tuning', side, modelId: model.id });
        let candidate, measured;
        try {
            candidate = Detector.with_input_size(bytes, side);
            const info = JSON.parse(candidate.info());
            if (info.workingMemoryBytes > 128 * 1024 * 1024) { exhausted.add(model.id); continue; }
            const inputs = Array.from({ length: 3 }, (_, image) => Uint8Array.from({ length: side * side * 3 }, (_, i) => (i * 13 + Math.floor(i / (side * 3)) * 7 + image * 31) % 256));
            const seed = candidate.reference_features(inputs[0]);
            // Match the deployed 128-vector bank; never put these synthetic
            // benchmark features into the operator's normal reference.
            const patches = seed.length / info.dim;
            for (let n = 0; n < Math.ceil(128 / patches); n++) {
                const varied = seed.slice();
                // Repeating identical patches would collapse the coreset and
                // understate scoring cost at the smaller image resolutions.
                for (let patch = 0; patch < patches; patch++) varied[patch * info.dim] += (n * patches + patch + 1) * .001;
                candidate.learn_features(varied);
            }
            candidate.finalize('vision');
            const bankVectors = JSON.parse(candidate.info()).bankVectors[0];
            if (bankVectors !== 128) throw new Error('Benchmark did not populate the deployed bank capacity');
            const score = features => candidate.score_features(features);
            score(candidate.reference_features(inputs[0])); // Discard warmup.
            const timings = inputs.map(input => { const start = performance.now(); score(candidate.reference_features(input)); return performance.now() - start; });
            measured = globalThis.navigator?.gpu ? await measureGpu(modelAtSize(bytes, side), candidate, score) : { reason: 'WebGPU unavailable' };
            const cpuMs = Math.max(1, medianTiming(timings)), active = Boolean(measured.engine && measured.gpuMs < cpuMs * .85);
            const current = { side, model, capacity_rank: model.capacity_rank, ...measured, cpuMs, active, bankVectors, elapsed: active ? measured.gpuMs : cpuMs };
            evaluations.push({ modelId: model.id, side, elapsed: current.elapsed });
            const best = selectRuntime(selected ? [selected, current] : [current]);
            // Retain only the winner's GPU resources between evaluations.
            if (best === current) { selected?.engine?.destroy(); selected = current; }
            else current.engine?.destroy();
            // Both CPU and validated GPU paths have been measured. Larger
            // tensors only increase work once neither fits the latency goal.
            if (current.elapsed > 175) exhausted.add(model.id);
        } catch { measured?.engine?.destroy(); }
        finally { candidate?.free(); }
    }
    if (!selected) throw new Error('No model configuration completed its benchmark');
    return { ...selected, evaluations };
}
function recalibrateVision(reason) {
    const s = channels.vision;
    if (s.phase === 'monitor' || s.phase === 'calibrate') {
        detector.threshold('vision', 0); Object.assign(s, { phase: 'calibrate', count: 0, calibration: [], threshold: 0 });
        channelState('vision'); reply({ type: 'recalibrate', channel: 'vision', epoch: s.epoch, reason });
    }
}
async function features(rgb) {
    if (gpu.active && (!gpu.engine || gpu.engine.lost)) {
        gpu.active = false; gpu.reason = 'WebGPU unavailable; using Rust CPU'; recalibrateVision('Compute backend changed to CPU'); gpuStatus();
    }
    if (gpu.active && gpu.engine && !gpu.engine.lost) {
        try {
            const results = [];
            for (let region = 0; region < Math.max(1, crops.length); region++) results.push(await gpu.engine.features(detector.prepare_image(rgb, region)));
            const all = new Float32Array(results.reduce((sum, result) => sum + result.length, 0)); let offset = 0;
            for (const result of results) { all.set(result, offset); offset += result.length; } return all;
        } catch (e) { gpu.active = false; gpu.reason = 'WebGPU failed; using Rust CPU'; gpu.engine.destroy(); gpu.engine = null; recalibrateVision('Compute backend changed to CPU'); gpuStatus(); }
    }
    return detector.image_features(rgb);
}
self.onmessage = ({ data }) => { queue = queue.then(() => handle(data)).catch(e => reply({ type: 'error', channel: data.channel, epoch: data.epoch, reviewId: data.reviewId, message: String(e?.message || e), request: data.type })); };
async function handle(data) {
    if (data.type === 'init') {
        await init();
        bundledModels = await loadModelBundle();
        const measured = await tune(bundledModels); selectedModel = measured.model; modelBytes = selectedModel.bytes;
        detector = Detector.with_input_size(modelBytes, measured.side);
        gpu = { ...gpu, ...measured };
        gpu.reason = measured.engine ? gpu.active ? 'MobileNetV4 convolutions on WebGPU' : 'Rust CPU is faster on this device' : measured.reason;
        reply({ type: 'ready', ...JSON.parse(detector.info()), modelId: selectedModel.id, qualityBasis: 'spatial-capacity-proxy', evaluations: measured.evaluations, benchmarkBankVectors: measured.bankVectors, interval: Math.max(200, Math.min(60000, measured.elapsed / .7)), latency: measured.elapsed, withinBudget: measured.elapsed <= 175 });
        gpuStatus(); return;
    }
    if (!detector) throw new Error('The detector is still loading.');
    const { channel } = data;
    if (data.type === 'gpu-policy') {
        if (!['auto', 'cpu', 'gpu'].includes(data.policy)) throw new Error('Unknown compute backend');
        const wasActive = gpu.active;
        gpu.policy = data.policy; gpu.active = Boolean(gpu.engine && !gpu.engine.lost && (data.policy === 'gpu' || data.policy === 'auto' && gpu.gpuMs < gpu.cpuMs * .85));
        if (wasActive !== gpu.active) recalibrateVision('Compute backend changed');
        gpu.reason = gpu.active ? 'MobileNetV4 convolutions on WebGPU' : gpu.engine ? 'Rust CPU selected' : gpu.reason; gpuStatus(); return;
    }
    if (data.type === 'regions') {
        detector.set_regions(JSON.stringify(data.crops)); crops = JSON.parse(detector.info()).crops;
        channels.vision = state(data.epoch); reply({ type: 'regions', channel: 'vision', epoch: data.epoch, crops }); channelState('vision'); samplingStatus(); return;
    }
    if (data.type === 'arm') { detector.sampling_enabled(channel, data.enabled); samplingStatus(); return; }
    if (data.type === 'review') {
        detector.review(channel, data.region, data.id, data.accept);
        if (data.accept) {
            detector.sampling_enabled(channel, false); channels[channel] = { ...state(data.epoch), phase: 'calibrate' }; channelState(channel);
            reply({ type: 'accepted', channel, epoch: data.epoch });
        }
        samplingStatus(); reply({ type: 'reviewed', channel, epoch: data.epoch, reviewId: data.reviewId, id: data.id, accept: data.accept }); return;
    }
    if (data.type === 'idle') { detector.sampling_enabled(channel, false); channels[channel] = state(data.epoch); channelState(channel); samplingStatus(); return; }
    if (data.type === 'learn') {
        detector.reset(channel); channels[channel] = { ...state(data.epoch), phase: 'learn' }; channelState(channel); samplingStatus(); return;
    }
    if (data.type === 'export') {
        const bytes = detector.export_bank(channel);
        reply({ type: 'export', channel, bundle: channel === 'vision' && crops.length > 0, bytes }, [bytes.buffer]); return;
    }
    if (data.type === 'import') {
        if (channel === 'vision') {
            const previous = JSON.parse(detector.info()).side, previousModel = selectedModel;
            let matched;
            for (const model of [selectedModel, ...bundledModels.filter(model => model !== selectedModel)]) {
                // Rust validates bank checksums, exact graph fingerprint,
                // original resolution and layout before replacing anything.
                try { detector.import_visual_bank(model.bytes, data.bytes); matched = model; break; } catch {}
            }
            if (!matched) throw new Error('No bundled model matches this saved bank and region layout');
            selectedModel = matched; modelBytes = matched.bytes;
            const info = JSON.parse(detector.info());
            if (info.side !== previous || selectedModel !== previousModel) {
                const engine = gpu.engine; gpu.engine = null; gpu.active = false; engine?.destroy();
                let benchmark, measured;
                try {
                    benchmark = crops.length > 1 ? singleRegionBenchmark(modelBytes, info.side, data.bytes) : detector;
                    measured = await measureGpu(modelAtSize(modelBytes, info.side), benchmark, features => benchmark.score_features(features));
                } catch { measured = { reason: 'WebGPU benchmark unavailable; using Rust CPU' }; }
                finally { if (benchmark && benchmark !== detector) benchmark.free(); }
                gpu = { policy: gpu.policy, active: false, ...measured, engine: measured.engine || null };
                gpu.active = Boolean(gpu.engine && (gpu.policy === 'gpu' || gpu.policy === 'auto' && gpu.gpuMs < gpu.cpuMs * .85));
                gpu.reason = gpu.active ? 'MobileNetV4 convolutions on WebGPU' : measured.reason || 'Rust CPU selected'; gpuStatus();
                reply({ type: 'geometry', ...info, modelId: selectedModel.id });
            }
        } else detector.import_bank(channel, data.bytes);
        detector.threshold(channel, 0); channels[channel] = { ...state(data.epoch), phase: 'calibrate' }; channelState(channel);
        reply({ type: 'recalibrate', channel, epoch: data.epoch, reason: 'Imported bank: calibrate on this input and compute backend' }); samplingStatus(); return;
    }
    if (data.type === 'resume') {
        // Validate that a real retained bank exists before entering calibration.
        detector.export_bank(channel);
        detector.threshold(channel, 0); channels[channel] = { ...state(data.epoch), phase: 'calibrate' }; channelState(channel);
        reply({ type: 'recalibrate', channel, epoch: data.epoch, reason: 'Retained bank: checking the selected input' }); return;
    }
    if (data.type !== 'sample') return;
    const start = performance.now(), s = channels[channel]; s.epoch = data.epoch; let result = {}, imageFeatures;
    if (channel === 'vision' && s.phase !== 'idle') imageFeatures = await features(data.samples);
    if (s.phase === 'learn') {
        if (channel === 'vision') detector.learn_features(imageFeatures); else result = JSON.parse(detector.learn_audio(data.samples));
        if (++s.count >= LEARN) { detector.finalize(channel); s.phase = 'calibrate'; s.count = 0; }
    } else if (s.phase === 'calibrate' || s.phase === 'monitor') {
        result = JSON.parse(channel === 'vision' ? detector.score_features(imageFeatures) : detector.score_audio(data.samples));
        if (s.phase === 'calibrate') {
            if (channel === 'vision') {
                if (!s.calibration.length) s.calibration = result.regions.map(() => []);
                result.regions.forEach((r, i) => s.calibration[i].push(r.score));
            } else s.calibration.push(result.score);
            if (++s.count >= CALIBRATE) {
                const threshold = values => { const sorted = values.slice().sort((a, b) => a - b); return Math.max(.001, sorted[Math.ceil((sorted.length - 1) * .99)] * 1.05); };
                if (channel === 'vision') { s.calibration.forEach((values, i) => detector.region_threshold(i, threshold(values))); result = JSON.parse(detector.score_features(imageFeatures)); }
                else { s.threshold = threshold(s.calibration); detector.threshold(channel, s.threshold); result.threshold = s.threshold; }
                s.phase = 'monitor'; s.count = 0;
            }
        } else {
            s.threshold = result.threshold;
            const elapsed = Math.min(0xffffffff, Math.floor(performance.now()));
            if (channel === 'vision') detector.offer_image(data.samples, imageFeatures, Float32Array.from(result.regions.map(r => r.score)), elapsed);
            else detector.offer_audio(data.samples, result.score, elapsed);
            samplingStatus(channel, data.samples);
        }
    } else if (channel === 'audio') result = JSON.parse(detector.analyze_audio(data.samples));
    reply({ type: 'result', channel, epoch: data.epoch, capturedAt: data.capturedAt, phase: s.phase, count: s.count, total: s.phase === 'learn' ? LEARN : CALIBRATE, elapsed: performance.now() - start, backend: gpu.active ? 'WebGPU' : 'Rust WASM', ...result });
}
