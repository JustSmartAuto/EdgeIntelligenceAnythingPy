const zlib = require('zlib');

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length, 0);
  const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([len, body, crc]);
}

function encodePNG(w, h, rgb) {
  const raw = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y++) {
    raw[y * (w * 3 + 1)] = 0;
    Buffer.from(rgb.buffer, rgb.byteOffset + y * w * 3, w * 3).copy(raw, y * (w * 3 + 1) + 1);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))
  ]);
}

class Surface {
  constructor(w, h, bg = [14, 22, 32]) {
    this.w = w; this.h = h;
    this.data = new Uint8Array(w * h * 3);
    for (let i = 0; i < w * h; i++) { this.data[i * 3] = bg[0]; this.data[i * 3 + 1] = bg[1]; this.data[i * 3 + 2] = bg[2]; }
  }
  pixel(x, y, color, alpha = 1) {
    x = Math.round(x); y = Math.round(y);
    if (x < 0 || y < 0 || x >= this.w || y >= this.h) return;
    const i = (y * this.w + x) * 3;
    for (let c = 0; c < 3; c++) this.data[i + c] = Math.round(this.data[i + c] * (1 - alpha) + color[c] * alpha);
  }
  disc(cx, cy, r, color) {
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) if (dx * dx + dy * dy <= r * r) this.pixel(cx + dx, cy + dy, color);
  }
  line(x0, y0, x1, y1, color, width = 2, alpha = 1) {
    const len = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0), 1), steps = Math.ceil(len * 2);
    const r = Math.max(0, width - 1) * 0.5;
    for (let s = 0; s <= steps; s++) {
      const x = x0 + (x1 - x0) * s / steps, y = y0 + (y1 - y0) * s / steps;
      if (r < 0.6) { const ix = Math.round(x), iy = Math.round(y); this.pixel(ix, iy, color, alpha); }
      else {
        for (let dy = -Math.ceil(r); dy <= Math.ceil(r); dy++) for (let dx = -Math.ceil(r); dx <= Math.ceil(r); dx++) {
          if (dx * dx + dy * dy <= r * r + 0.3) this.pixel(x + dx, y + dy, color, alpha);
        }
      }
    }
  }
  polyline(pts, color, width = 2, closed = false, dashed = false) {
    for (let i = 0; i < pts.length - (closed ? 0 : 1); i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      if (dashed) {
        const segLen = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.max(1, Math.ceil(segLen / 8));
        for (let k = 0; k < n; k += 2) {
          const t0 = k / n, t1 = Math.min(1, (k + 1) / n);
          this.line(a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0, a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1, color, width, 0.85);
        }
      } else this.line(a[0], a[1], b[0], b[1], color, width);
    }
  }
  pasteTensor(tensorData, tw, th, ox, oy, dw, dh) {
    for (let y = 0; y < dh; y++) {
      const sy = Math.min(th - 1, Math.max(0, (y + 0.5) * th / dh - 0.5));
      const y0 = Math.floor(sy), y1 = Math.min(th - 1, y0 + 1), fy = sy - y0;
      for (let x = 0; x < dw; x++) {
        const sx = Math.min(tw - 1, Math.max(0, (x + 0.5) * tw / dw - 0.5));
        const x0 = Math.floor(sx), x1 = Math.min(tw - 1, x0 + 1), fx = sx - x0;
        const idx00 = (y0 * tw + x0) * 3, idx10 = (y0 * tw + x1) * 3, idx01 = (y1 * tw + x0) * 3, idx11 = (y1 * tw + x1) * 3;
        const px = Math.round(ox) + x, py = Math.round(oy) + y;
        if (px < 0 || py < 0 || px >= this.w || py >= this.h) continue;
        const i = (py * this.w + px) * 3;
        for (let c = 0; c < 3; c++) {
          const top = tensorData[idx00 + c] * (1 - fx) + tensorData[idx10 + c] * fx;
          const bot = tensorData[idx01 + c] * (1 - fx) + tensorData[idx11 + c] * fx;
          this.data[i + c] = Math.max(0, Math.min(255, Math.round(top * (1 - fy) + bot * fy)));
        }
      }
    }
  }
  save(file) {
    require('fs').writeFileSync(file, encodePNG(this.w, this.h, this.data));
  }
}

module.exports = { Surface, encodePNG };
