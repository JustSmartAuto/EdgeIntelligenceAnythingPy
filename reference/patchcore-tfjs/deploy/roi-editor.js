// Region coordinates are normalized in the letterboxed square model input.
// Touch targets remain 56 CSS pixels at every display size. A small motion
// threshold lets a firm tap select a region without replacing its reference.
const HANDLE_TARGET = 56, HANDLE_SIZE = 28, DRAG_SLOP = 6;
const copyLayout = crops => crops.map(c => ({ ...c }));
const sameCrop = (a, b) => a && b && ['x', 'y', 'width', 'height'].every(key => Math.abs(a[key] - b[key]) < 1e-10);
const sameLayout = (a, b) => a.length === b.length && a.every((c, i) => sameCrop(c, b[i]));
export function validateLayout(input) {
    const crops = Array.isArray(input) ? input : input?.crops;
    if (!Array.isArray(crops) || crops.length > 8) throw new Error('Use an array of at most eight normalized regions.');
    return crops.map((c, i) => {
        const values = ['x', 'y', 'width', 'height'].map(k => c[k]);
        if (!values.every(Number.isFinite) || c.x < 0 || c.y < 0 || c.width < .02 || c.height < .02 || c.x + c.width > 1.00000001 || c.y + c.height > 1.00000001) throw new Error(`Region ${i + 1} must fit the frame and measure at least 2% in each dimension.`);
        return { x: c.x, y: c.y, width: c.width, height: c.height };
    });
}
export class RegionEditor {
    constructor(canvas, geometry, changed, selected) {
        this.canvas = canvas; this.geometry = geometry; this.changed = changed; this.onSelect = selected;
        this.crops = []; this.committed = []; this.selected = -1; this.editing = false; this.drag = null; this.scores = [];
        const document = canvas.ownerDocument;
        this.coordinateForm = document?.getElementById('roi-coordinate-form');
        this.coordinateFields = document?.getElementById('roi-coordinate-fields');
        this.coordinateFeedback = document?.getElementById('roi-coordinate-feedback');
        this.coordinateInputs = Object.fromEntries(['x', 'y', 'width', 'height'].map(key => [key, document?.getElementById('roi-' + key)]));
        this.coordinateForm?.addEventListener('submit', e => {
            e.preventDefault();
            if (!this.editing || this.selected < 0 || this.drag) return;
            const candidate = Object.fromEntries(Object.entries(this.coordinateInputs).map(([key, input]) => [key, input.value.trim() === '' ? NaN : Number(input.value) / 100]));
            try {
                const [crop] = validateLayout([candidate]);
                const changed = !sameCrop(crop, this.committed[this.selected]);
                this.crops[this.selected] = crop; this.commit();
                this.coordinateFeedback.textContent = changed ? 'Region applied. Learn normal again for this camera view.' : 'Coordinates unchanged. The normal reference is preserved.';
            } catch {
                this.coordinateFeedback.textContent = 'Keep the region inside the image. Left + width and top + height must each be 100% or less; width and height must be at least 2%.';
            }
        });
        canvas.addEventListener('pointerdown', e => this.down(e));
        canvas.addEventListener('pointermove', e => this.move(e));
        canvas.addEventListener('pointerup', e => this.up(e));
        canvas.addEventListener('pointercancel', e => this.cancel(e));
        canvas.addEventListener('lostpointercapture', e => this.cancel(e));
        canvas.addEventListener('keydown', e => {
            if (e.key === 'Escape' && this.drag) { e.preventDefault(); this.cancel(); return; }
            if (!this.editing || this.selected < 0 || this.drag) return;
            if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); this.remove(); return; }
            const delta = (e.shiftKey ? .05 : .005), c = this.crops[this.selected]; let x = c.x, y = c.y;
            if (e.key === 'ArrowLeft') x -= delta; else if (e.key === 'ArrowRight') x += delta; else if (e.key === 'ArrowUp') y -= delta; else if (e.key === 'ArrowDown') y += delta; else return;
            e.preventDefault(); c.x = Math.max(0, Math.min(1 - c.width, x)); c.y = Math.max(0, Math.min(1 - c.height, y)); this.commit();
        });
        new ResizeObserver(() => this.draw()).observe(canvas);
    }
    set(crops, notify = true) { this.cancel(); const next = validateLayout(crops), changed = !sameLayout(next, this.committed); this.crops = next; this.committed = copyLayout(next); this.selected = this.crops.length ? 0 : -1; if (changed) this.scores = []; this.draw(); this.syncCoordinates(); if (notify && changed) this.changed(this.crops); this.onSelect?.(this.selected); }
    edit(value) { if (!value) this.cancel(); this.editing = value; this.canvas.style.pointerEvents = value ? 'auto' : 'none'; this.canvas.tabIndex = value ? 0 : -1; this.syncCoordinates(); this.draw(); }
    add() { this.cancel(); if (this.crops.length >= 8) return; this.crops.push({ x: .2, y: .2, width: .6, height: .6 }); this.selected = this.crops.length - 1; this.edit(true); this.commit(); }
    remove() { this.cancel(); if (this.selected < 0) return; this.crops.splice(this.selected, 1); this.selected = Math.min(this.selected, this.crops.length - 1); this.commit(); }
    select(index) { this.cancel(); this.selected = Math.max(-1, Math.min(index, this.crops.length - 1)); this.draw(); this.syncCoordinates(); this.onSelect?.(this.selected); }
    syncCoordinates() {
        if (!this.coordinateFields) return;
        const crop = this.crops[this.selected];
        this.coordinateFields.disabled = !this.editing || !crop || Boolean(this.drag);
        for (const [key, input] of Object.entries(this.coordinateInputs)) input.value = crop ? (crop[key] * 100).toFixed(2) : '';
        this.coordinateFeedback.textContent = !this.editing ? 'Choose Edit regions and select a region to enter coordinates.' : !crop ? 'Add or select a region to enter coordinates.' : '';
    }
    point(e) { const r = this.canvas.getBoundingClientRect(), g = this.geometry(); return { x: Math.max(0, Math.min(1, ((e.clientX - r.left) * 640 / r.width - g.x) / g.size)), y: Math.max(0, Math.min(1, ((e.clientY - r.top) * 480 / r.height - g.y) / g.size)) }; }
    down(e) {
        if (!this.editing || this.drag || e.isPrimary === false || e.button !== undefined && e.button !== 0) return;
        e.preventDefault();
        const p = this.point(e), g = this.geometry(), rect = this.canvas.getBoundingClientRect();
        let index = -1, corner = null;
        const order = [...this.crops.keys()].reverse().filter(i => i !== this.selected); if (this.selected >= 0) order.unshift(this.selected);
        for (const i of order) {
            const c = this.crops[i], targets = [];
            for (const [name, x, y] of [['nw', c.x, c.y], ['ne', c.x + c.width, c.y], ['sw', c.x, c.y + c.height], ['se', c.x + c.width, c.y + c.height]]) {
                const cx = (g.x + x * g.size) * rect.width / 640, cy = (g.y + y * g.size) * rect.height / 480;
                // Keep the entire hit area usable even when a corner touches
                // the image edge. Choose the nearest corner if targets overlap.
                const left = Math.max(0, Math.min(rect.width - HANDLE_TARGET, cx - HANDLE_TARGET / 2));
                const top = Math.max(0, Math.min(rect.height - HANDLE_TARGET, cy - HANDLE_TARGET / 2));
                const ex = e.clientX - rect.left, ey = e.clientY - rect.top;
                if (ex >= left && ex <= left + HANDLE_TARGET && ey >= top && ey <= top + HANDLE_TARGET) targets.push({ name, distance: Math.hypot(ex - cx, ey - cy) });
            }
            if (targets.length) { index = i; corner = targets.sort((a, b) => a.distance - b.distance)[0].name; break; }
        }
        if (index < 0) for (const i of order) { const c = this.crops[i]; if (p.x >= c.x && p.x <= c.x + c.width && p.y >= c.y && p.y <= c.y + c.height) { index = i; break; } }
        const before = copyLayout(this.crops), previousSelected = this.selected;
        if (index < 0) { if (this.crops.length >= 8) return; index = this.crops.length; corner = 'create'; }
        this.canvas.setPointerCapture(e.pointerId);
        this.selected = corner === 'create' ? -1 : index;
        this.drag = { pointerId: e.pointerId, index, start: p, clientX: e.clientX, clientY: e.clientY, original: corner === 'create' ? { x: p.x, y: p.y, width: .02, height: .02 } : { ...this.crops[index] }, corner, before, previousSelected, moved: false };
        this.syncCoordinates(); this.onSelect?.(this.selected); this.draw();
    }
    move(e) {
        if (!this.drag || e.pointerId !== this.drag.pointerId) return; e.preventDefault();
        const d = this.drag;
        if (!d.moved) {
            if (Math.hypot(e.clientX - d.clientX, e.clientY - d.clientY) < DRAG_SLOP) return;
            d.moved = true;
            if (d.corner === 'create') { this.crops.push({ ...d.original }); this.selected = d.index; this.onSelect?.(this.selected); }
        }
        const p = this.point(e), c = this.crops[d.index], o = d.original;
        if (!d.corner) { c.x = Math.max(0, Math.min(1 - o.width, o.x + p.x - d.start.x)); c.y = Math.max(0, Math.min(1 - o.height, o.y + p.y - d.start.y)); }
        else {
            let left = o.x, top = o.y, right = o.x + o.width, bottom = o.y + o.height;
            if (d.corner === 'create') { left = Math.min(d.start.x, p.x); right = Math.max(d.start.x, p.x); top = Math.min(d.start.y, p.y); bottom = Math.max(d.start.y, p.y); }
            else {
                // Preserve where the handle was grabbed. A press in its padded
                // target must resize by the drag distance, without a first-move jump.
                const dx = p.x - d.start.x, dy = p.y - d.start.y;
                if (d.corner.includes('w')) left = Math.min(o.x + dx, right - .02);
                if (d.corner.includes('e')) right = Math.max(o.x + o.width + dx, left + .02);
                if (d.corner.includes('n')) top = Math.min(o.y + dy, bottom - .02);
                if (d.corner.includes('s')) bottom = Math.max(o.y + o.height + dy, top + .02);
            }
            c.x = Math.max(0, Math.min(.98, left)); c.y = Math.max(0, Math.min(.98, top)); c.width = Math.max(.02, Math.min(1 - c.x, right - c.x)); c.height = Math.max(.02, Math.min(1 - c.y, bottom - c.y));
        }
        this.draw();
    }
    release(pointerId) { try { this.canvas.releasePointerCapture?.(pointerId); } catch { /* Capture may already have been released by the browser. */ } }
    cancel(e) { const d = this.drag; if (!d || e && e.pointerId !== d.pointerId) return; this.drag = null; this.crops = d.before; this.selected = d.previousSelected; this.release(d.pointerId); this.draw(); this.syncCoordinates(); this.onSelect?.(this.selected); }
    up(e) {
        if (!this.drag || e.pointerId !== this.drag.pointerId) return;
        e.preventDefault(); this.move(e); const d = this.drag; this.drag = null; this.release(d.pointerId);
        if (d.moved) this.commit();
        else { this.crops = d.before; if (d.corner === 'create') this.selected = d.previousSelected; this.draw(); this.syncCoordinates(); this.onSelect?.(this.selected); }
    }
    commit() {
        this.crops = this.crops.map((c, i) => {
            if (sameCrop(c, this.committed[i])) return { ...this.committed[i] };
            const x = Math.floor(c.x * 10000) / 10000, y = Math.floor(c.y * 10000) / 10000;
            return { x, y, width: Math.max(.02, Math.min(.9999 - x, Math.floor(c.width * 10000) / 10000)), height: Math.max(.02, Math.min(.9999 - y, Math.floor(c.height * 10000) / 10000)) };
        });
        const changed = !sameLayout(this.crops, this.committed);
        if (changed) { this.committed = copyLayout(this.crops); this.scores = []; }
        this.draw(); this.syncCoordinates(); if (changed) this.changed(this.crops); this.onSelect?.(this.selected);
    }
    draw() {
        const ctx = this.canvas.getContext('2d'), g = this.geometry(); ctx.clearRect(0, 0, 640, 480);
        const css = this.canvas.getBoundingClientRect().width || 640, handle = HANDLE_SIZE * 640 / css;
        for (let i = 0; i < this.crops.length; i++) {
            const c = this.crops[i], x = g.x + c.x * g.size, y = g.y + c.y * g.size, w = c.width * g.size, h = c.height * g.size, selected = i === this.selected;
            ctx.strokeStyle = this.scores[i]?.alarm ? '#ed6234' : selected ? '#fff9ca' : '#c7dcbd'; ctx.lineWidth = (selected ? 3 : 2) * 640 / css;
            ctx.strokeRect(x, y, w, h); ctx.fillStyle = '#202522e8'; ctx.fillRect(x, y, Math.min(w, 100), 24 * 640 / css); ctx.fillStyle = '#f0f1e4'; ctx.font = `${12 * 640 / css}px sans-serif`; ctx.fillText(`Region ${i + 1}`, x + 6, y + 16 * 640 / css);
            if (this.editing && selected) for (const [hx, hy] of [[x, y], [x + w, y], [x, y + h], [x + w, y + h]]) { ctx.fillStyle = '#ed6234'; ctx.fillRect(hx - handle / 2, hy - handle / 2, handle, handle); ctx.strokeStyle = '#202522'; ctx.lineWidth = 1; ctx.strokeRect(hx - handle / 2, hy - handle / 2, handle, handle); }
        }
    }
}
