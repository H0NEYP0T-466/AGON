import { useEffect, useMemo, useRef } from "react";
import { colors } from "./track";

export type Frame = {
  guns: number[];
  closest: number;
  hit_range: number;
  direct: boolean;
  actors: number[][];
  shells: number[][];
  outcome: number;
  bounces: number;
};
type Pen = CanvasRenderingContext2D;
function disk(c: Pen, x: number, y: number, r: number, paint: string) {
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.fillStyle = paint;
  c.fill();
}
function block(
  c: Pen,
  x: number,
  y: number,
  w: number,
  h: number,
  paint: string,
  r = 0,
) {
  c.fillStyle = paint;
  if (!r) c.fillRect(x, y, w, h);
  else {
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fill();
  }
}
function ring(
  c: Pen,
  x: number,
  y: number,
  r: number,
  paint: string,
  width = 1,
) {
  c.strokeStyle = paint;
  c.lineWidth = width;
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.stroke();
}

// The concrete, painted lines, cover and shadows are static for a given layout.
function floor(walls: number[][]) {
  const map = document.createElement("canvas");
  map.width = 1080;
  map.height = 720;
  const c = map.getContext("2d")!;
  c.scale(3, 3);
  const wash = c.createRadialGradient(180, 115, 10, 180, 115, 227);
  wash.addColorStop(0, "#475759");
  wash.addColorStop(1, "#24343a");
  c.fillStyle = wash;
  c.fillRect(0, 0, 360, 240);
  let s = 1121;
  function rand() {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  }
  for (let y = 0; y < 240; y += 30)
    for (let x = 0; x < 360; x += 30) {
      block(c, x, y, 30, 30, rand() > 0.5 ? "#070c1020" : "#fff4d005");
      block(c, x, y, 30, 0.55, "#14202960");
      block(c, x, y, 0.55, 30, "#14202960");
      disk(c, x + 2, y + 2, 0.47, "#17232590");
    }
  for (let i = 0; i < 11000; i++)
    block(
      c,
      rand() * 360,
      rand() * 240,
      rand() * 1.1,
      0.55,
      rand() > 0.5 ? "#ffffff14" : "#00000025",
    );
  for (const x of [40, 320]) {
    for (let i = -1; i <= 1; i++)
      ring(c, x + rand() * 12, rand() * 240, 39 + i * 6, "#101c2012", 4);
    for (let y = 18; y < 225; y += 10) block(c, x - 1, y, 2, 5, "#f4ce782e");
  }
  c.setLineDash([5, 5]);
  ring(c, 180, 120, 36, "#dbc7994a", 1.4);
  c.setLineDash([]);
  for (let y = 5; y < 240; y += 11) block(c, 179.4, y, 1.2, 6, "#ffe3a84f");
  for (let i = 0; i < 4; i++) {
    c.save();
    c.translate(180, 120);
    c.rotate((i * Math.PI) / 2);
    block(c, 30, -1, 11, 2, "#ffe7ae80");
    block(c, 4, -0.6, 6, 1.2, "#ffe7ae90");
    c.restore();
  }
  for (const [x, y, w, h] of [
    [-7, -6, 374, 10],
    [-7, 236, 374, 12],
    [-6, 0, 10, 240],
    [356, 0, 10, 240],
    ...walls,
  ]) {
    block(c, x + 4, y + 6, w, h, "#0a151b75", 2);
    block(c, x - 1, y - 1, w + 2, h + 3, "#19252b", 1);
    block(c, x, y, w, h, "#536063");
    block(c, x, y, w - 1, h - 2, "#819094");
    block(c, x, y, w, 1.1, "#bfcbc7");
    block(c, x + 1, y + 1, 1, h - 3, "#a3acab");
    if (w < 14 || h < 14) continue;
    for (let j = 12; j < h - 8; j += 16) {
      block(c, x + 1, y + j, w - 2, 1, "#495558");
      disk(c, x + 3, y + j + 2, 0.8, "#4a595e");
      disk(c, x + w - 4, y + j + 2, 0.8, "#4a595e");
    }
    const edge = y === 0 ? y + h - 10 : y + 2;
    block(c, x + 2, edge, w - 4, 6, "#242e2f");
    for (let j = 3; j < w - 7; j += 6) {
      c.beginPath();
      c.moveTo(x + j, edge + 6);
      c.lineTo(x + j + 3, edge);
      c.lineTo(x + j + 6, edge);
      c.lineTo(x + j + 3, edge + 6);
      c.fillStyle = "#ffc55c";
      c.fill();
    }
  }
  for (const x of [2, 358])
    for (let y = 12; y < 235; y += 24) block(c, x - 1, y, 2, 8, "#ffd067");
  return map;
}
function tank(
  c: Pen,
  [x, y, a]: number[],
  gun: number,
  paint: string,
  flash: boolean,
  hit: boolean,
) {
  c.save();
  c.translate(x, y);
  disk(c, 2, 3, 13, "#00000060");
  c.rotate(a);
  block(c, -11, -10, 23, 20, "#0c161c", 3);
  for (const y of [-9, 6]) {
    for (let i = -10; i <= 10; i += 3) block(c, i, y, 1.8, 3, "#788089");
    block(c, -9, y + 1, 17, 1, paint);
  }
  block(c, -10, -6, 20, 12, paint, 2);
  block(c, -9, -5, 17, 10, "#0005", 1);
  for (let i = -9; i < -4; i += 2) block(c, i, -4, 1, 8, "#101b23");
  block(c, -10, -5, 1.5, 3, "#ea5847");
  block(c, -10, 2, 1.5, 3, "#ea5847");
  c.rotate(gun - a);
  block(c, 0, -2.5, 18, 5, "#0e171a");
  block(c, 3, -1.4, 15, 2.8, paint);
  block(c, 14, -2.6, 5, 5.2, "#162024", 0.7);
  block(c, 15, -1.7, 3, 3.4, "#a1abb0");
  disk(c, 0, 0, 7, "#11202a");
  disk(c, 0, -0.4, 5.8, paint);
  disk(c, -1, 0, 3.2, "#1e3239");
  disk(c, -1, -0.4, 2.3, "#67767b");
  block(c, 3, -2, 1.5, 4, "#ffffffbf");
  if (flash && !hit) {
    disk(c, 22, 0, 6, "#ff932f80");
    disk(c, 21, 0, 3, "#fffaac");
  }
  if (hit) {
    for (let i = 0; i < 15; i++) {
      c.rotate(2.4);
      block(c, 9 + (i % 5) * 2, 0, 3 + (i % 4), 1.6, "#ffcc66");
    }
    disk(c, 0, 0, 14, "#ff51288a");
    disk(c, 0, 0, 9, "#ffaf37");
    disk(c, 0, 0, 5, "#fff0be");
  }
  c.restore();
}

export function Field({
  walls,
  frame,
  prev,
  left,
  right,
  rays,
  past,
  point,
  trail,
  onAim,
}: {
  walls: number[][];
  frame: Frame;
  prev?: Frame;
  left: string;
  right?: string;
  rays?: number[];
  past?: number[][];
  point?: number[];
  trail?: Frame[];
  onAim?: (x: number, y: number) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const map = useMemo(() => floor(walls), [walls]);
  useEffect(() => {
    const c = canvas.current!.getContext("2d")!;
    c.setTransform(3, 0, 0, 3, 0, 0);
    c.drawImage(map, 0, 0, 360, 240);
    // Reconstruct visible shell positions solely from the observation window.
    // Associate no identities across time, just like the model input.
    past?.forEach((obs, index) => {
      c.globalAlpha = 0.2 + (0.7 * (index + 1)) / past.length;
      for (let j = 17; j < 35; j += 3) {
        if (obs[j + 2])
          disk(
            c,
            (obs[j] + obs[0]) * 360,
            (obs[j + 1] + obs[1]) * 240,
            1.7,
            "#fff2ab",
          );
      }
    });
    c.globalAlpha = 1;
    if (rays) {
      const [x, y, t] = frame.actors[0];
      c.strokeStyle = "#ebffacab";
      c.lineWidth = 1;
      c.setLineDash([2, 2]);
      rays.forEach((r, i) => {
        const a = t + (i * Math.PI) / 4;
        c.beginPath();
        c.moveTo(x, y);
        c.lineTo(x + 84 * r * Math.cos(a), y + 84 * r * Math.sin(a));
        c.stroke();
      });
      c.setLineDash([]);
    }
    if (trail) {
      c.save();
      c.lineWidth = 1.6;
      c.lineCap = "round";
      for (const side of [0, 1]) {
        c.strokeStyle = (side ? "#ff8f74" : colors[left]) + "ad";
        c.beginPath();
        trail.forEach((f) => c.lineTo(f.actors[side][0], f.actors[side][1]));
        c.stroke();
      }
      c.restore();
    }
    if (point) {
      const [x, y] = frame.actors[0],
        [tx, ty] = point;
      const gun = frame.guns[0];
      const length = Math.hypot(tx - x, ty - y);
      c.save();
      c.lineWidth = 1.25;
      c.setLineDash([4, 3]);
      c.strokeStyle = "#dfff8bd4";
      c.beginPath();
      c.moveTo(x, y);
      c.lineTo(x + Math.cos(gun) * length, y + Math.sin(gun) * length);
      c.stroke();
      c.setLineDash([]);
      c.restore();
    }
    frame.shells.forEach(([x, y, life, id]) => {
      const last = prev?.shells.find((b) => b[3] === id && b[2] === life + 1);
      if (last) {
        c.save();
        c.translate(x, y);
        c.rotate(Math.atan2(y - last[1], x - last[0]));
        const glow = c.createLinearGradient(-16, 0, 0, 0);
        glow.addColorStop(0, id ? "#ff480000" : "#189aff00");
        glow.addColorStop(1, id ? "#ffa029" : "#69f6ff");
        c.beginPath();
        c.moveTo(-16, 0);
        c.lineTo(0, -4);
        c.lineTo(0, 4);
        c.fillStyle = glow;
        c.fill();
        c.restore();
      }
      c.shadowColor = id ? "#ff8420" : "#4cdfff";
      c.shadowBlur = 17;
      disk(c, x, y, 5, id ? "#ff841a" : "#36caff");
      disk(c, x, y, 2.7, id ? "#fff1a1" : "#ecffff");
      c.shadowBlur = 0;
    });
    frame.actors.forEach((a, i) =>
      tank(
        c,
        a,
        frame.guns[i],
        i ? (right ? colors[right] : "#ff5960") : colors[left],
        !!prev && prev.actors[i][4] < a[4],
        i === 0
          ? frame.outcome === 2
          : frame.outcome === 1 && (!!right || frame.actors[0][5] > 0),
      ),
    );
    if (point) {
      const [tx, ty] = point;
      c.save();
      c.lineWidth = 1.25;
      c.strokeStyle = "#dfff8b";
      ring(c, tx, ty, 6, "#15221d", 2.6);
      ring(c, tx, ty, 6, "#d8ff72", 1.25);
      for (let j = 0; j < 4; j++) {
        const a = (j * Math.PI) / 2;
        c.beginPath();
        c.moveTo(tx + 4 * Math.cos(a), ty + 4 * Math.sin(a));
        c.lineTo(tx + 10 * Math.cos(a), ty + 10 * Math.sin(a));
        c.stroke();
      }
      disk(c, tx, ty, 1.3, "#edffb6");
      c.restore();
    }
  }, [frame, prev, map, left, right, rays, past, point, trail]);
  return (
    <canvas
      ref={canvas}
      style={onAim ? { cursor: "crosshair" } : undefined}
      onPointerMove={(e) => {
        if (!onAim) return;
        const r = e.currentTarget.getBoundingClientRect();
        const scale = Math.min(r.width / 360, r.height / 240);
        onAim(
          180 + (e.clientX - r.left - r.width / 2) / scale,
          120 + (e.clientY - r.top - r.height / 2) / scale,
        );
      }}
      className="battle-map"
      width={1080}
      height={720}
      aria-label={left + " against " + (right || "rival tank")}
    />
  );
}
