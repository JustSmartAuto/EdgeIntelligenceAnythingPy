// MobileNetV4 HWC convolutions on WebGPU. Rust remains the model validator,
// reference implementation, crop sampler, and PatchCore bank implementation.
// APIs and WGSL layouts follow https://gpuweb.github.io/gpuweb/ and
// https://www.w3.org/TR/WGSL/ . No device identifiers leave this worker.
const shader = `
struct Params { op:u32, ih:u32, iw:u32, ic:u32, oh:u32, ow:u32, oc:u32, k:u32, stride:u32, pad:u32, act:u32, count:u32 };
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> b:array<f32>;
@group(0) @binding(2) var<storage,read> weights:array<f32>;
@group(0) @binding(3) var<storage,read> bias:array<f32>;
@group(0) @binding(4) var<storage,read_write> out:array<f32>;
@group(0) @binding(5) var<uniform> p:Params;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
 let i=id.x; if(i>=p.count){return;}
 if(p.op==3u){out[i]=a[i]+b[i];return;}
 let c=i%p.oc; let x=(i/p.oc)%p.ow; let y=i/(p.oc*p.ow); var value=bias[c];
 for(var ky=0u;ky<p.k;ky=ky+1u){
  let iy=i32(y*p.stride+ky)-i32(p.pad); if(iy<0 || iy>=i32(p.ih)){continue;}
  for(var kx=0u;kx<p.k;kx=kx+1u){
   let ix=i32(x*p.stride+kx)-i32(p.pad); if(ix<0 || ix>=i32(p.iw)){continue;}
   let pixel=(u32(iy)*p.iw+u32(ix))*p.ic;
   if(p.op==2u){value=value+a[pixel+c]*weights[(ky*p.k+kx)*p.oc+c];}
   else{for(var ci=0u;ci<p.ic;ci=ci+1u){value=value+a[pixel+ci]*weights[((ky*p.k+kx)*p.ic+ci)*p.oc+c];}}
  }
 }
 if(p.act>0u){value=max(0.0,value);} if(p.act==2u){value=min(6.0,value);} out[i]=value;
}`;
async function timed(promise, milliseconds, message) {
    let timer;
    try { return await Promise.race([promise, new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(message)), milliseconds); })]); }
    finally { clearTimeout(timer); }
}

export function parseModel(bytes) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength); let offset = 0;
    const u32 = () => { if (offset + 4 > view.byteLength) throw new Error('Truncated GPU model'); const v = view.getUint32(offset, true); offset += 4; return v; };
    const floats = count => { if (count < 0 || offset + count * 4 > view.byteLength) throw new Error('Truncated GPU weights'); const result = new Float32Array(count); for (let n = 0; n < count; n++) result[n] = view.getFloat32(offset + n * 4, true); offset += count * 4; return result; };
    if (new TextDecoder().decode(bytes.slice(0, 8)) !== 'PCMNET4\0') throw new Error('Invalid GPU model'); offset = 8;
    const version = u32(); if (![1, 2].includes(version)) throw new Error('Unsupported GPU graph version');
    const side = u32(), count = u32(), fa = u32(), fb = u32(), mean = floats(3), std = floats(3);
    if (side < 32 || side > 512 || side % 32 || count < 1 || count > 512 || fa === fb) throw new Error('Invalid GPU graph header');
    const layers = [{ h: side, w: side, c: 3, count: side * side * 3 }];
    for (let index = 1; index <= count; index++) {
        const layer = { op: u32(), a: u32(), b: u32(), c: u32(), k: u32(), stride: u32(), pad: u32(), act: u32() }, nw = u32(), a = layers[layer.a];
        if (!a || ![1, 2, 3].includes(layer.op) || layer.c < 1 || layer.c > 2048) throw new Error('Invalid GPU graph');
        layer.h = layer.op === 3 ? a.h : Math.floor((a.h + 2 * layer.pad - layer.k) / layer.stride) + 1;
        layer.w = layer.op === 3 ? a.w : Math.floor((a.w + 2 * layer.pad - layer.k) / layer.stride) + 1;
        layer.count = layer.h * layer.w * layer.c;
        layer.weights = floats(nw); layer.bias = layer.op === 3 ? new Float32Array(0) : floats(layer.c); layers.push(layer);
    }
    if (offset !== bytes.length || !layers[fa] || !layers[fb] || layers[fa].h !== side / 8 || layers[fb].h !== side / 16) throw new Error('Invalid GPU graph length or feature taps');
    if (version === 1 && (layers[fa].c !== 64 || layers[fb].c !== 96)) throw new Error('Invalid legacy GPU feature channels');
    return { version, side, fa, fb, dim: layers[fa].c + layers[fb].c, mean, std, layers };
}
function pool(input, { h, w, c }) {
    const result = new Float32Array(input.length);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let channel = 0; channel < c; channel++) {
        let sum = 0;
        for (let iy = Math.max(0, y - 1); iy <= Math.min(h - 1, y + 1); iy++) for (let ix = Math.max(0, x - 1); ix <= Math.min(w - 1, x + 1); ix++) sum = Math.fround(sum + input[(iy * w + ix) * c + channel]);
        result[(y * w + x) * c + channel] = sum / 9;
    }
    return result;
}
export function mergeTaps(a, b, fa, fb) {
    const dim = fa.c + fb.c, pa = pool(a, fa), pb = pool(b, fb), features = new Float32Array(fa.h * fa.w * dim);
    for (let y = 0; y < fa.h; y++) for (let x = 0; x < fa.w; x++) {
        const dst = (y * fa.w + x) * dim; features.set(pa.subarray((y * fa.w + x) * fa.c, (y * fa.w + x + 1) * fa.c), dst);
        const sy = Math.max(0, (y + .5) * fb.h / fa.h - .5), sx = Math.max(0, (x + .5) * fb.w / fa.w - .5), y0 = Math.floor(sy), x0 = Math.floor(sx), y1 = Math.min(y0 + 1, fb.h - 1), x1 = Math.min(x0 + 1, fb.w - 1), wy = sy - y0, wx = sx - x0;
        for (let c = 0; c < fb.c; c++) { const v00 = pb[(y0 * fb.w + x0) * fb.c + c], v01 = pb[(y0 * fb.w + x1) * fb.c + c], v10 = pb[(y1 * fb.w + x0) * fb.c + c], v11 = pb[(y1 * fb.w + x1) * fb.c + c]; features[dst + fa.c + c] = (v00 + wx * (v01 - v00)) * (1 - wy) + (v10 + wx * (v11 - v10)) * wy; }
    }
    return features;
}
export function gpuWorkingMemory(model) {
    const parameters = model.layers.reduce((sum, layer) => sum + (layer.weights?.byteLength || 0) + (layer.bias?.byteLength || 0), 0);
    const tensors = model.layers.reduce((sum, layer) => sum + layer.count * 4 + 48, 0);
    const taps = (model.layers[model.fa].count + model.layers[model.fb].count) * 4;
    const merged = model.layers[model.fa].h * model.layers[model.fa].w * model.dim * 4;
    // Parsed and uploaded weights, inference tensors, GPU readbacks, pooled
    // copies, merged features, normalized input, and the CPU scoring bank.
    return parameters * 2 + tensors + taps * 2 + merged + model.side ** 2 * 3 * 4 + model.dim * 512 * 4;
}

export function validateModelBundle(manifest) {
    if (manifest?.format_version !== 1 || !Array.isArray(manifest.models) || manifest.models.length < 1 || manifest.models.length > 3) throw new Error('Invalid pretrained model bundle manifest');
    const seen = new Set(), ranks = { small: 1, medium: 2, large: 3 };
    const models = manifest.models.map(model => {
        if (!Object.hasOwn(ranks, model.id) || seen.has(model.id) || model.file !== `mobilenetv4-${model.id}-128.pcm` || model.capacity_rank !== ranks[model.id] || !/^[a-f0-9]{64}$/i.test(model.sha256)) throw new Error('Invalid pretrained model bundle entry');
        seen.add(model.id); return { id: model.id, file: model.file, capacity_rank: model.capacity_rank, sha256: model.sha256.toLowerCase() };
    });
    if (!models.some(model => model.file === manifest.default_model)) throw new Error('Invalid default pretrained model');
    return models.sort((a, b) => a.capacity_rank - b.capacity_rank);
}

export async function loadModelBundle(fetcher = globalThis.fetch, subtle = globalThis.crypto?.subtle) {
    const fetchBytes = async (file, limit, optional = false) => {
        const controller = new AbortController(), timer = setTimeout(() => controller.abort(), 15000);
        try {
            const response = await fetcher(`./downloads/${file}`, { signal: controller.signal });
            if (optional && response.status === 404) return null;
            if (!response.ok) throw new Error(`Download failed for ${file} (${response.status}). Reload to retry.`);
            if (Number(response.headers.get('Content-Length')) > limit) throw new Error(`Download exceeds the size limit for ${file}`);
            const reader = response.body?.getReader();
            if (!reader) throw new Error(`Empty download for ${file}`);
            const chunks = []; let total = 0;
            try {
                for (;;) {
                    const { done, value } = await reader.read(); if (done) break;
                    total += value.byteLength;
                    if (total > limit) { await reader.cancel(); throw new Error(`Download exceeds the size limit for ${file}`); }
                    chunks.push(value);
                }
            } finally { reader.releaseLock(); }
            const bytes = new Uint8Array(total); let offset = 0;
            for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
            return bytes;
        } catch (error) {
            if (controller.signal.aborted) throw new Error(`Download timed out for ${file}. Reload to retry.`);
            throw error;
        } finally { clearTimeout(timer); controller.abort(); }
    };
    const manifestBytes = await fetchBytes('mobilenetv4-bundle.json', 64 * 1024, true);
    // Old published sites may contain only the original graph. Failures of an
    // advertised bundle never silently downgrade to a different model set.
    const models = manifestBytes ? validateModelBundle(JSON.parse(new TextDecoder().decode(manifestBytes)))
        : [{ id: 'small', file: 'mobilenetv4-small-128.pcm', capacity_rank: 1 }];
    let remaining = 50 * 1024 * 1024;
    for (const model of models) {
        model.bytes = await fetchBytes(model.file, Math.min(remaining, 32 * 1024 * 1024)); remaining -= model.bytes.length;
        if (model.sha256) {
            if (!subtle) throw new Error('This browser cannot verify pretrained model downloads');
            const digest = new Uint8Array(await subtle.digest('SHA-256', model.bytes));
            const actual = Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('');
            if (actual !== model.sha256) throw new Error(`Checksum mismatch for ${model.file}. Reload to retry.`);
        }
    }
    return models;
}

export function runtimeCandidates(models) {
    return [32, 64, 96, 128, 192, 256].flatMap(side => models.map(model => ({ model, side })));
}
export class GpuBackbone {
    static async create(bytes, onLost) {
        if (!globalThis.navigator?.gpu) throw new Error('WebGPU unavailable');
        const model = parseModel(bytes), workingMemoryBytes = gpuWorkingMemory(model);
        if (workingMemoryBytes > 128 * 1024 * 1024) throw new Error('WebGPU configuration exceeds the 128 MiB working-memory budget');
        const adapter = await timed(navigator.gpu.requestAdapter({ powerPreference: 'low-power' }), 5000, 'WebGPU adapter timed out');
        if (!adapter) throw new Error('No WebGPU adapter');
        const requested = adapter.requestDevice(); let device;
        try { device = await timed(requested, 5000, 'WebGPU device timed out'); }
        catch (error) { requested.then(late => late.destroy()).catch(() => {}); throw error; }
        const engine = new GpuBackbone(device, model); engine.workingMemoryBytes = workingMemoryBytes;
        device.lost.then(info => { engine.lost = true; onLost?.(info.reason === 'destroyed' ? 'WebGPU stopped' : 'WebGPU device lost; using CPU'); });
        device.addEventListener('uncapturederror', e => { engine.lost = true; onLost?.('WebGPU error; using CPU'); e.preventDefault(); });
        try { await engine.prepare(); return engine; } catch (e) { device.destroy(); throw e; }
    }
    constructor(device, model) { this.device = device; this.model = model; this.buffers = []; this.resources = []; this.groups = []; this.lost = false; }
    buffer(data, usage) {
        const size = typeof data === 'number' ? data : data.byteLength;
        const buffer = this.device.createBuffer({ size: Math.max(4, size), usage, mappedAtCreation: typeof data !== 'number' });
        if (typeof data !== 'number') { new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)); buffer.unmap(); }
        this.resources.push(buffer); return buffer;
    }
    async prepare() {
        const d = this.device, m = this.model;
        d.pushErrorScope('validation');
        this.pipeline = await timed(d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code: shader }), entryPoint: 'main' } }), 10000, 'WebGPU compilation timed out');
        const empty = this.buffer(new Float32Array([0]), GPUBufferUsage.STORAGE);
        this.buffers = m.layers.map(l => this.buffer(l.count * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST));
        for (let i = 1; i < m.layers.length; i++) {
            const l = m.layers[i], a = m.layers[l.a];
            const weights = l.weights.length ? this.buffer(l.weights, GPUBufferUsage.STORAGE) : empty, bias = l.bias.length ? this.buffer(l.bias, GPUBufferUsage.STORAGE) : empty;
            const params = this.buffer(new Uint32Array([l.op, a.h, a.w, a.c, l.h, l.w, l.c, l.k, l.stride, l.pad, l.act, l.count]), GPUBufferUsage.UNIFORM);
            this.groups[i] = d.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [this.buffers[l.a], this.buffers[l.b || 0], weights, bias, this.buffers[i], params].map((buffer, binding) => ({ binding, resource: { buffer } })) });
        }
        this.readA = this.buffer(m.layers[m.fa].count * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        this.readB = this.buffer(m.layers[m.fb].count * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        const issue = await d.popErrorScope(); if (issue) throw new Error(issue.message);
    }
    async features(rgb) {
        if (this.lost) throw new Error('WebGPU device unavailable');
        const d = this.device, m = this.model, values = new Float32Array(rgb.length);
        for (let i = 0; i < rgb.length; i++) values[i] = (Math.fround(rgb[i] / 255) - m.mean[i % 3]) / m.std[i % 3];
        d.queue.writeBuffer(this.buffers[0], 0, values);
        const commands = d.createCommandEncoder();
        for (let i = 1; i < m.layers.length; i++) { const pass = commands.beginComputePass(); pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.groups[i]); pass.dispatchWorkgroups(Math.ceil(m.layers[i].count / 64)); pass.end(); }
        commands.copyBufferToBuffer(this.buffers[m.fa], 0, this.readA, 0, m.layers[m.fa].count * 4);
        commands.copyBufferToBuffer(this.buffers[m.fb], 0, this.readB, 0, m.layers[m.fb].count * 4); d.queue.submit([commands.finish()]);
        await timed(Promise.all([this.readA.mapAsync(GPUMapMode.READ), this.readB.mapAsync(GPUMapMode.READ)]), 5000, 'WebGPU readback timed out');
        try { return mergeTaps(new Float32Array(this.readA.getMappedRange()), new Float32Array(this.readB.getMappedRange()), m.layers[m.fa], m.layers[m.fb]); }
        finally { this.readA.unmap(); this.readB.unmap(); }
    }
    destroy() { for (const buffer of this.resources) buffer.destroy(); this.resources = []; this.device.destroy(); }
}
export function medianTiming(values) {
    if (values.length < 3 || values.some(value => !Number.isFinite(value) || value < 0)) return Infinity;
    return values.slice().sort((a, b) => a - b)[Math.floor(values.length / 2)];
}

// Spatial detail times pretrained architecture capacity is a quality proxy,
// not measured detection accuracy. Only
// timings from completed inference and bank scoring enter this selection.
export function selectRuntime(candidates, latencyBudget = 175) {
    const valid = candidates.filter(candidate => Number.isFinite(candidate.elapsed) && candidate.elapsed > 0);
    if (!valid.length) throw new Error('No model configuration completed its benchmark');
    const feasible = valid.filter(candidate => candidate.elapsed <= latencyBudget);
    const quality = candidate => candidate.side ** 2 * (candidate.capacity_rank ?? 1);
    return (feasible.length ? feasible : valid).slice().sort((a, b) => feasible.length
        ? quality(b) - quality(a) || a.elapsed - b.elapsed : a.elapsed - b.elapsed || quality(b) - quality(a))[0];
}

export async function benchmarkGpu(bytes, cpu, onLost, score = () => {}) {
    let engine;
    try {
        engine = await GpuBackbone.create(bytes, onLost);
        const side = engine.model.side;
        const inputs = Array.from({ length: 3 }, (_, image) => Uint8Array.from({ length: side * side * 3 }, (_, i) => image === 0 ? 127 : image === 1 ? (i * 13 + Math.floor(i / (side * 3)) * 7) % 256 : ((Math.floor(i / 3) % side < side / 2) === (Math.floor(i / (side * 3)) < side / 2) ? 25 : 220)));
        await engine.features(inputs[0]); // Warm caches and pipelines before timing.
        score(cpu(inputs[0])); // CPU compilation and caches get the same warmup.
        const cpuTimes = [], gpuTimes = []; let maxError = 0, maxRelative = 0;
        for (const input of inputs) {
            let start = performance.now(); const reference = cpu(input); score(reference); cpuTimes.push(performance.now() - start);
            start = performance.now(); const actual = await engine.features(input); score(actual); gpuTimes.push(performance.now() - start);
            if (reference.length !== actual.length) throw new Error('GPU feature shape mismatch');
            let square = 0, referenceSquare = 0;
            for (let i = 0; i < actual.length; i++) { if (!Number.isFinite(actual[i])) throw new Error('GPU returned non-finite features'); const delta = Math.abs(actual[i] - reference[i]); maxError = Math.max(maxError, delta); square += delta * delta; referenceSquare += reference[i] ** 2; }
            maxRelative = Math.max(maxRelative, Math.sqrt(square / Math.max(referenceSquare, .001)));
        }
        if (maxError > .015 || maxRelative > .001) throw new Error(`GPU parity failed (${maxError.toFixed(4)})`);
        return { engine, cpuMs: medianTiming(cpuTimes), gpuMs: medianTiming(gpuTimes), maxError, maxRelative };
    } catch (e) { engine?.destroy(); return { reason: String(e.message || e) }; }
}
