import type { Track } from "./track";

type Ctx = CanvasRenderingContext2D;
const tau = 2 * Math.PI;

function random(seed: number) {
  let state = seed + 7;
  return () =>
    (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 4294967296;
}

// A tile is generated once. Low-frequency flecks plus fine grain survive camera zoom.
function grain(c: Ctx, strength: number, seed: number) {
  const texture = document.createElement("canvas");
  texture.width = texture.height = 192;
  const ctx = texture.getContext("2d")!;
  const rnd = random(seed);
  const image = ctx.createImageData(192, 192);
  for (let i = 0; i < image.data.length; i += 4) {
    const level = rnd();
    const tone = level < 0.5 ? 0 : 245;
    image.data[i] = image.data[i + 1] = image.data[i + 2] = tone;
    image.data[i + 3] = Math.abs(level - 0.5) * strength;
  }
  ctx.putImageData(image, 0, 0);
  c.save();
  c.scale(0.29, 0.29);
  c.fillStyle = c.createPattern(texture, "repeat")!;
  c.fillRect(-6000, -6000, 12000, 12000);
  c.restore();
}

function canopy(seed: number) {
  const rnd = random(seed);
  const tree = document.createElement("canvas");
  tree.width = tree.height = 112;
  const c = tree.getContext("2d")!;
  const hue = 94 + rnd() * 40;
  c.translate(51, 51);
  const disc = (
    x: number,
    y: number,
    r: number,
    fill: string | CanvasGradient,
  ) => {
    c.fillStyle = fill;
    c.beginPath();
    c.arc(x, y, r, 0, tau);
    c.fill();
  };
  const shadow = c.createRadialGradient(14, 16, 19, 14, 16, 45);
  shadow.addColorStop(0, "#02130bea");
  shadow.addColorStop(1, "#03150700");
  disc(14, 16, 45, shadow);
  for (let i = 0; i < 52; i++) {
    const angle = i * 2.4,
      r = 34 * (1 - i / 52),
      x = Math.cos(angle) * r,
      y = Math.sin(angle) * r;
    const size = 8 + rnd() * 7;
    const lum = 18 + 6 * rnd() - (x + y) * 0.21;
    disc(x + 2, y + 4, size, "#0b241cca");
    for (let j = 0; j < 23; j++) {
      const a = tau * rnd(),
        d = Math.sqrt(rnd()) * size,
        dx = Math.cos(a) * d,
        dy = Math.sin(a) * d;
      disc(
        x + dx,
        y + dy,
        1 + rnd() * 3.7,
        `hsl(${hue + rnd() * 10},${25 + 30 * rnd()}%,${lum - (dx + dy) * 0.58 + rnd() * 7}%)`,
      );
    }
  }
  return tree;
}

export function landscape(
  c: Ctx,
  track: Track,
  seed: number,
  x: number,
  y: number,
  w: number,
  h: number,
  scale: number,
) {
  const rnd = random(seed);
  c.save();
  c.fillStyle = "#547636";
  c.fillRect(-x / scale, -y / scale, w / scale, h / scale);
  const extent = (w + h) / scale;
  c.save();
  c.rotate(-0.53);
  c.fillStyle = "#ccdb8c18";
  for (let i = -extent; i < extent; i += 20)
    c.fillRect(i, -extent, 10, extent * 2);
  c.restore();
  for (let i = 0; i < 750; i++) {
    const px = (w * rnd() - x) / scale,
      py = (h * rnd() - y) / scale;
    const r = 2 + 18 * rnd();
    const patch = c.createRadialGradient(px, py, 0, px, py, r);
    patch.addColorStop(0, i % 3 ? "#133e231a" : "#b6aa5c47");
    patch.addColorStop(1, "#31482800");
    c.fillStyle = patch;
    c.fillRect(px - r, py - r, 2 * r, 2 * r);
  }
  grain(c, 92, seed);
  const trees = Array.from({ length: 8 }, (_, i) => canopy(seed + i * 193));
  const n = track.radii.length;
  const forest = [];
  for (let i = 0; i < 320; i++) {
    const cx = (w * rnd() - x) / scale,
      cy = (h * rnd() - y) / scale;
    for (let j = 0; j < 7; j++) {
      const px = cx + 32 * rnd() - 16,
        py = cy + 32 * rnd() - 16;
      const idx =
        Math.round((Math.atan2(py, px / track.stretch) / tau + 1) * n) % n;
      const r = 4.5 + 7 * rnd();
      const clearance =
        Math.hypot(px / track.stretch, py) - track.radii[idx] - track.width;
      if (clearance < 14 + r) continue;
      forest.push({ px, py, r });
    }
  }
  for (const { px, py, r } of forest.sort((a, b) => b.py - a.py)) {
    c.drawImage(
      trees[Math.floor(rnd() * trees.length)],
      px - r,
      py - r,
      2 * r,
      2 * r,
    );
  }
  c.restore();
}

// Track coordinates come directly from the simulator's radial boundary samples.
export function raceway(c: Ctx, track: Track, seed: number) {
  const n = track.radii.length,
    w = track.width,
    rnd = random(seed);
  function point(i: number, offset = 0) {
    const angle = (tau * i) / n,
      r = track.radii[((i % n) + n) % n] + offset;
    return [r * Math.cos(angle) * track.stretch, r * Math.sin(angle)] as const;
  }
  function contour(offset: number) {
    const p = new Path2D();
    for (let i = 0; i < n; i++) p.lineTo(...point(i, offset));
    p.closePath();
    return p;
  }
  function lane(a: number, b: number) {
    const p = contour(a);
    p.addPath(contour(b));
    return p;
  }
  function stripe(
    p: Path2D,
    color: string,
    width: number,
    dash: number[] = [],
  ) {
    c.lineJoin = "round";
    c.lineWidth = width;
    c.strokeStyle = color;
    c.setLineDash(dash);
    c.stroke(p);
    c.setLineDash([]);
  }
  c.save();
  // Service strip, catch fence and steel guard rails with shadows on the runoff.
  for (const side of [-1, 1]) {
    const edge = contour(side * w),
      rail = contour(side * (w + 9));
    c.fillStyle = side > 0 ? "#bcab88" : "#71834e";
    c.fill(lane(side * w, side * (w + 9)), "evenodd");
    c.save();
    c.clip(lane(side * w, side * (w + 9)), "evenodd");
    grain(c, 130, seed + 354);
    c.restore();
    c.save();
    c.translate(1, 1.55);
    stripe(rail, "#18201b87", 1.8);
    stripe(rail, "#11191693", 3, [0.45, 3]);
    c.restore();
    stripe(rail, "#2c3435", 1.5);
    stripe(rail, "#c2c7c3", 0.76);
    stripe(rail, "#777f79", 1.9, [0.5, 3]);
    stripe(edge, "#29383b", 10);
    stripe(edge, "#366e61", 9.5);
    stripe(edge, "#d6ded8", 6.1);
    stripe(edge, "#c33a30", 6, [4.5, 4.5]);
    stripe(edge, "#22190040", 6, [0.25, 2]);
  }
  const road = lane(-w, w);
  const asphalt = c.createLinearGradient(-140, -90, 135, 70);
  asphalt.addColorStop(0, "#535859");
  asphalt.addColorStop(0.45, "#626568");
  asphalt.addColorStop(1, "#464d52");
  c.fillStyle = asphalt;
  c.fill(road, "evenodd");
  c.save();
  c.clip(road, "evenodd");
  for (const side of [-1, 1]) {
    stripe(contour(side * (w - 0.8)), "#272e32", 1.6);
    stripe(contour(side * (w - 0.95)), "#edece6", 0.87);
    stripe(contour(side * w * 0.37), "#24293128", w * 0.49);
    stripe(contour(side * w * 0.32), "#1e21241e", 0.35);
  }
  // Rubber accumulates in curved twin bands, with shorter braking marks.
  for (let k = 0; k < 95; k++) {
    const i0 = Math.floor(rnd() * n),
      len = 8 + Math.floor(rnd() * 45),
      offset = w * (rnd() - 0.5);
    for (const side of [-1, 1]) {
      const p = new Path2D();
      for (let j = 0; j < len; j++)
        p.lineTo(
          ...point(
            i0 + j,
            offset + side * 1.7 + Math.sin((i0 + j) * 0.057) * w * 0.24,
          ),
        );
      stripe(p, k % 5 === 0 ? "#0e111527" : "#0e111514", 0.26 + rnd() * 0.65);
    }
  }
  for (let i = 0; i < 6; i++) {
    const t = -6 - i * 7,
      off = (i % 2 ? 1 : -1) * w * 0.44;
    c.save();
    c.translate(...point(t, off));
    const [x1, y1] = point(t - 1, off),
      [x2, y2] = point(t + 1, off);
    c.rotate(Math.atan2(y2 - y1, x2 - x1));
    c.strokeStyle = "#f7f6e9a3";
    c.lineWidth = 0.48;
    c.beginPath();
    c.moveTo(-2, -3);
    c.lineTo(1, -3);
    c.lineTo(1, 3);
    c.lineTo(-2, 3);
    c.stroke();
    c.restore();
  }
  for (let k = 1; k < track.gates; k++) {
    const i = Math.round((k * n) / track.gates);
    const p = new Path2D();
    p.moveTo(...point(i, -w));
    p.lineTo(...point(i, w));
    stripe(p, "#f6f7ea52", 0.5, [1.4, 1.4]);
  }
  const start = point(0, -w)[0],
    d = (2 * w * track.stretch) / 18;
  for (let i = 0; i < 18; i++)
    for (let j = 0; j < 3; j++) {
      c.fillStyle = (i + j) % 2 ? "#f6f4eb" : "#171a1c";
      c.fillRect(start + i * d, (j - 1.5) * d, d + 0.1, d + 0.1);
    }
  grain(c, 103, seed + 234);
  c.restore();
  for (let k = 1; k < track.gates; k++) {
    const i = Math.round((k * n) / track.gates);
    const [gx, gy] = point(i, -w - 14);
    c.fillStyle = "#0f1d20c4";
    c.beginPath();
    c.arc(gx, gy, 3.75, 0, tau);
    c.fill();
    c.fillStyle = "#f7f7ea";
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.font = "bold 4.4px sans-serif";
    c.fillText(String(k), gx, gy + 0.22);
  }
  c.restore();
}

// Infield facilities are scaled to the innermost radius of each seeded circuit.
export function paddock(c: Ctx, track: Track, seed: number) {
  const rnd = random(seed);
  c.save();
  const scale = Math.min(
    1.1,
    (Math.min(...track.radii) - track.width - 19) / 52,
  );
  c.scale(scale, scale);
  c.rotate(-0.19);
  c.fillStyle = "#e3ecc9a1";
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.font = 'italic 800 25px "Barlow Condensed", sans-serif';
  c.fillText("AGON", 0, -17);
  c.fillStyle = "#f0f5dbcc";
  c.font = "bold 4px sans-serif";
  c.fillText("V E L O C I T Y", 0, -3);
  const rect = (x: number, y: number, w: number, h: number, fill: string) => {
    c.fillStyle = fill;
    c.fillRect(x, y, w, h);
  };
  rect(-42, 9, 84, 21, "#d8d6c1");
  rect(-41.6, 9.4, 83.2, 20.2, "#626964");
  rect(-39, 22, 78, 0.45, "#fff6bd");
  rect(-39, 25, 78, 0.4, "#fff6bd");
  for (let i = 0; i < 12; i++) {
    const x = i * 6.5 - 39;
    rect(x + 1.4, 13, 6.5, 8, "#182122c2");
    rect(x, 11, 6.5, 8, "#263640");
    rect(x + 0.1, 11, 6.2, 6.9, "#c1c7c5");
    rect(x + 0.1, 11, 6.2, 3.5, "#edf2f1");
    rect(x + 0.6, 11.5, 1.5, 2, "#557483");
    rect(x, 17, 6.5, 1, ["#0076c8", "#d64139", "#eee8c9", "#0b313d"][i % 4]);
    rect(x, 26, 5.7, 2.5, "#f2eee8");
    rect(x + 0.25, 26.3, 5.2, 1.9, "#54595d");
    if (rnd() > 0.3)
      rect(
        x + 0.8,
        26.6,
        3.4,
        1.25,
        ["#eee", "#d53b29", "#54a4ef", "#111"][i % 4],
      );
  }
  for (let i = 0; i < 8; i++) {
    const x = -35 + i * 9;
    rect(x + 1.6, 34, 7.8, 6.2, "#1325167d");
    rect(x, 32, 7.8, 6.2, i % 3 ? "#ccd6d2" : "#479ac2");
    c.fillStyle = i % 3 ? "#f4f8f6" : "#a6d4fe";
    c.beginPath();
    c.moveTo(x, 32);
    c.lineTo(x + 7.8, 32);
    c.lineTo(x + 4, 35);
    c.fill();
  }
  c.restore();
}

// Reuse high-resolution liveries at both camera scales.
const liveries = new Map<string, HTMLCanvasElement>();
export function racer(color: string, number: number) {
  const id = color + number;
  if (liveries.has(id)) return liveries.get(id)!;
  const el = document.createElement("canvas");
  el.width = 300;
  el.height = 180;
  const c = el.getContext("2d")!;
  c.translate(150, 90);
  c.scale(10, 10);
  const rect = (
    x: number,
    y: number,
    w: number,
    h: number,
    fill: string | CanvasGradient,
    r = 0.1,
  ) => {
    c.fillStyle = fill;
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fill();
  };
  function gloss(stops: string[], a: number, b: number) {
    const g = c.createLinearGradient(0, a, 0, b);
    stops.forEach((s, i) => g.addColorStop(i / (stops.length - 1), s));
    return g;
  }
  const black = "#0b0e14",
    carbon = gloss(["#111522", "#363e4a", "#14161b", "#08090c"], -4.7, 4.7);
  const paint = gloss(
    ["#182634", color, "#f2ffff", color, color, "#0c1724"],
    -3.45,
    3.45,
  );
  rect(-9, -2.95, 13, 5.9, black, 0.5);
  for (const end of [-1, 1]) {
    for (const sign of [-1, 1]) {
      const x = end < 0 ? -8.7 : 4.5,
        y = sign < 0 ? -5.1 : 2.9;
      c.strokeStyle = "#151821";
      c.lineWidth = 0.46;
      c.beginPath();
      c.moveTo(x - 0.8, 0);
      c.lineTo(x + 1.6, y + 1);
      c.lineTo(x + 4.1, 0);
      c.stroke();
      const rubber = gloss(
        ["#050506", "#39393c", "#222327", "#07080a"],
        y,
        y + 2.2,
      );
      rect(x, y, 4.1, 2.2, rubber, 0.45);
      rect(x + 0.28, y + 0.24, 3.54, 0.13, "#debd5e");
      rect(x + 0.28, y + 1.86, 3.54, 0.12, "#222");
      rect(x + 0.6, y + 0.56, 3, 0.1, "#18191b");
    }
  }
  rect(-10.5, -4.1, 2, 8.2, carbon);
  rect(-10.3, -3.95, 0.4, 7.9, color);
  rect(8.1, -4.7, 2.4, 9.4, carbon);
  for (const i of [-1, 1]) {
    rect(8, i * 4.55 - 0.24, 2.7, 0.48, color);
    rect(-10.6, i * 3.92 - 0.25, 2.36, 0.5, color);
    rect(8.78, i * 2.7 - 1.7, 0.42, 3.4, color);
  }
  c.fillStyle = paint;
  c.beginPath();
  c.moveTo(-9.5, -1);
  c.bezierCurveTo(-4, -1, -5, -3.3, -0.5, -3.3);
  c.lineTo(2, -3.1);
  c.lineTo(3.2, -1.25);
  c.lineTo(10.45, -0.5);
  c.lineTo(10.45, 0.5);
  c.lineTo(3.2, 1.25);
  c.lineTo(2, 3.1);
  c.lineTo(-0.5, 3.3);
  c.bezierCurveTo(-5, 3.3, -4, 1, -9.5, 1);
  c.closePath();
  c.fill();
  rect(-8.6, -0.38, 5.8, 0.76, black);
  rect(-10.8, -0.65, 0.55, 1.3, "#fa2725");
  rect(-1.6, -1.54, 4.64, 3.08, carbon, 1.45);
  rect(1.64, -1.1, 0.5, 2.2, "#a6c6d8");
  rect(-0.9, -0.92, 1.8, 1.84, "#faf4ca", 0.86);
  rect(0.23, -0.83, 0.52, 1.6, "#081526", 0.22);
  for (const s of [-1, 1]) rect(1.2, s * 3.6 - 0.31, 0.91, 0.62, color);
  rect(-5.9, -1.28, 3.8, 2.56, "#101522", 0.5);
  c.save();
  c.translate(-4, 0);
  c.rotate(Math.PI / 2);
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.font = "bold 3px sans-serif";
  c.fillStyle = "white";
  c.fillText(String(number), 0, 0.18);
  c.restore();
  liveries.set(id, el);
  return el;
}
