import { useLayoutEffect, useMemo, useRef } from "react";

export type Snapshot = {
  cells: string;
  seeker: number[];
  hider: number[];
  visible: boolean;
  seekerVisible?: boolean;
  bearing?: number[];
  evading: boolean;
  closed: boolean;
  returns: number;
  outcome: number;
};
type C = CanvasRenderingContext2D;
const W = 29,
  H = 19,
  MID = (H - 1) / 2,
  RANGE = 6,
  S = 40;
const ice = "#5eddff",
  amber = "#ff9768";
function path(
  c: C,
  x: number,
  y: number,
  w: number,
  h: number,
  color: string,
  r = 0,
) {
  c.fillStyle = color;
  if (!r) {
    c.fillRect(x, y, w, h);
    return;
  }
  c.beginPath();
  c.roundRect(x, y, w, h, r);
  c.fill();
}
function disc(c: C, x: number, y: number, r: number, color: string) {
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.fillStyle = color;
  c.fill();
}
function mapTexture(walls: string) {
  const el = document.createElement("canvas");
  el.width = W * S;
  el.height = H * S;
  const c = el.getContext("2d")!;
  path(c, 0, 0, el.width, el.height, "#0c141c");
  for (let j = 0; j < W * H; j++) {
    const i = j % W,
      k = Math.floor(j / W),
      x = i * S,
      y = k * S;
    const wall = walls[j] === "1";
    if (!wall) {
      const base = i < 5 ? "#213440" : i > 13 ? "#2a343c" : "#24313b";
      path(c, x + 0.6, y + 0.6, S - 1, S - 1, base);
      for (let a = 0; a < 11; a++)
        path(
          c,
          x + 2 + ((j * 37 + a * 107) % 36),
          y + 1 + ((a * j * 17) % 37),
          1.8,
          1.4,
          "#ffffff12",
        );
      if (i === 5 || i === 13) {
        path(c, x + 6, y, S - 12, S, "#131e26");
        for (let l = 0; l < 6; l++)
          path(c, x + 7, y + 1 + l * 7, S - 14, 3, "#4d5e66");
        for (let l = 0; l < 4; l++)
          path(c, x + 2, y + 1 + l * 10, 3, 5, "#edb65b");
      }
      continue;
    }
    const partition =
      i === 0 ||
      k === 0 ||
      i === W - 1 ||
      k === H - 1 ||
      i === 5 ||
      i === 13 ||
      k === MID;
    if (partition) {
      path(c, x + 1, y + 1, 38, 38, "#19252e", 3);
      path(c, x + 1, y + 1, 38, 32, "#52616c", 2);
      path(c, x + 1, y + 1, 38, 3, "#8898a1");
      path(c, x + 4, y + 6, 32, 23, "#495864", 2);
      for (const u of [6, 33]) disc(c, x + u, y + 8, 1.5, "#1c2a34");
      if (i === 0 || i === W - 1 || k === 0 || k === H - 1) {
        path(c, x + 2, y + 5, 36, 24, "#374652");
        if (j % 4 === 1) path(c, x + 11, y + 13, 18, 4, "#7e9fae");
      }
    } else {
      path(c, x + 1, y + 1, 38, 38, "#36281b", 4);
      path(c, x + 2, y, 36, 34, "#ad8556", 3);
      path(c, x + 6, y + 4, 28, 26, "#715339");
      c.strokeStyle = "#a07a50";
      c.lineWidth = 4;
      c.beginPath();
      c.moveTo(x + 6, y + 5);
      c.lineTo(x + 34, y + 28);
      c.moveTo(x + 34, y + 5);
      c.lineTo(x + 6, y + 28);
      c.stroke();
      path(c, x + 4, y + 3, 10, 6, "#ecc684");
    }
  }
  for (const [x, y, t] of [
    [3, MID, "01"],
    [9, MID, "02"],
    [21, 4, "A"],
    [21, 14, "B"],
  ] as const) {
    c.fillStyle = "#9cb1bb22";
    c.textAlign = "center";
    c.font = "bold 46px monospace";
    c.fillText(t, x * S + 20, y * S + 36);
  }
  return el;
}
function person(
  c: C,
  actor: number[],
  next: number[] | undefined,
  frac: number,
  color: string,
  hider = false,
  evading = false,
) {
  const [x, y, d] = actor;
  const u = next ? frac * (next[0] - x) : 0,
    v = next ? frac * (next[1] - y) : 0;
  c.save();
  c.translate((x + 0.5 + u) * S, (y + 0.5 + v) * S);
  c.rotate((d * Math.PI) / 2);
  if (evading) {
    c.strokeStyle = "#ffb384";
    c.lineWidth = 3.5;
    c.beginPath();
    c.arc(0, 0, 27, 0, Math.PI * 2);
    c.stroke();
  }
  c.shadowColor = color;
  c.shadowBlur = 16;
  disc(c, 0, 0, 19, "#0b151d");
  c.shadowBlur = 0;
  disc(c, 0, 0, 16.5, color);
  disc(c, 0, 0, 13, "#12212b");
  for (const sign of [-1, 1]) {
    path(c, -11, sign * 8 - 4, 15, 8, color, 4);
    path(c, 1, sign * 9 - 3, 9, 6, "#172832", 3);
  }
  disc(c, -1, 0, 10, color);
  if (hider) {
    path(c, 0, -8, 7, 16, "#452c25", 3);
    for (const s of [-1, 1]) disc(c, 4, 4 * s, 1.9, "#ffdcaf");
  } else {
    path(c, -6, -8, 9, 16, "#41b6d8", 3);
    path(c, 3, -7, 5, 14, "#f0fdff", 2);
  }
  c.beginPath();
  c.moveTo(18, -6);
  c.lineTo(25, 0);
  c.lineTo(18, 6);
  c.fillStyle = "white";
  c.fill();
  c.restore();
}
function vision(c: C, f: Snapshot, hiding: boolean) {
  const a = hiding ? f.hider : f.seeker,
    color = hiding ? amber : ice;
  c.save();
  c.beginPath();
  for (let j = 0; j < W * H; j++)
    if (+f.cells[j] & (hiding ? 4 : 2))
      c.rect((j % W) * S, Math.floor(j / W) * S, S, S);
  c.clip();
  const x = (a[0] + 0.5) * S,
    y = (a[1] + 0.5) * S,
    r = (a[2] * Math.PI) / 2;
  const gradient = c.createRadialGradient(x, y, 0, x, y, RANGE * S);
  gradient.addColorStop(0, color + "95");
  gradient.addColorStop(0.55, color + "3e");
  gradient.addColorStop(1, color + "10");
  c.beginPath();
  c.moveTo(x, y);
  c.arc(x, y, RANGE * S, r - Math.PI / 4, r + Math.PI / 4);
  c.closePath();
  c.fillStyle = gradient;
  c.fill();
  c.strokeStyle = color + "ba";
  c.lineWidth = 2;
  c.stroke();
  c.restore();
}
export function Board({
  frame: f,
  next,
  frac = 0,
  own,
  cones,
  color,
  trail = [],
}: {
  frame: Snapshot;
  next?: Snapshot;
  frac?: number;
  own: boolean;
  cones: boolean;
  color: string;
  trail?: Snapshot[];
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const hiding = f.seekerVisible !== undefined;
  const walls = f.cells.replace(/[^1]/g, "0");
  const map = useMemo(() => mapTexture(walls), [walls]);
  useLayoutEffect(() => {
    const c = ref.current!.getContext("2d")!;
    c.drawImage(map, 0, 0);
    if (f.closed) {
      for (let i = MID - 1; i <= MID + 1; i++) {
        path(c, 5 * S, i * S, 40, 40, "#815036");
        for (let j = 0; j < 4; j++)
          path(c, 5 * S + 1, i * S + j * 10, 38, 4, "#f9ac47");
      }
    }
    if (own) {
      for (let i = 0; i < W * H; i++)
        if (!(+f.cells[i] & (hiding ? 4 : 2)))
          path(c, (i % W) * S, Math.floor(i / W) * S, S, S, "#03090de6");
    }
    if (cones) {
      if (!own || !hiding) vision(c, f, false);
      if (hiding) vision(c, f, true);
    }
    if ((!own || hiding) && trail.length) {
      c.beginPath();
      for (const a of trail)
        c.lineTo((a.hider[0] + 0.5) * S, (a.hider[1] + 0.5) * S);
      c.strokeStyle = amber + "bb";
      c.lineWidth = 4;
      c.lineJoin = "round";
      c.stroke();
    }
    if ((!own || !hiding) && trail.length) {
      c.beginPath();
      for (const a of trail)
        c.lineTo((a.seeker[0] + 0.5) * S, (a.seeker[1] + 0.5) * S);
      c.strokeStyle = (hiding ? ice : color) + "bd";
      c.lineWidth = 4;
      c.lineJoin = "round";
      c.setLineDash([6, 5]);
      c.stroke();
      c.setLineDash([]);
    }
    if (!own || hiding || f.visible)
      person(
        c,
        f.hider,
        own && !hiding ? undefined : next?.hider,
        frac,
        amber,
        true,
        !own && f.evading && !f.outcome,
      );
    if (!own || !hiding || f.seekerVisible)
      person(c, f.seeker, own && hiding ? undefined : next?.seeker, frac, ice);
    if (
      own &&
      hiding &&
      !f.seekerVisible &&
      f.bearing?.some(Boolean) &&
      !f.outcome
    ) {
      // A bearing points to the sound. Never draw the actual hidden position.
      c.save();
      c.translate((f.hider[0] + 0.5) * S, (f.hider[1] + 0.5) * S);
      c.rotate(Math.atan2(f.bearing[1], f.bearing[0]));
      c.strokeStyle = ice;
      c.lineWidth = 4;
      c.beginPath();
      c.arc(0, 0, 32, -0.4, 0.4);
      c.stroke();
      c.restore();
    }
    if (f.outcome === 1) {
      c.beginPath();
      c.arc(
        ((hiding ? f.hider : f.seeker)[0] + 0.5) * S,
        ((hiding ? f.hider : f.seeker)[1] + 0.5) * S,
        26,
        0,
        Math.PI * 2,
      );
      c.strokeStyle = hiding ? amber : "#cefc64";
      c.lineWidth = 4;
      c.stroke();
    }
  }, [f, next, frac, map, own, cones, color, trail, hiding]);
  return (
    <canvas
      ref={ref}
      className="room-map"
      width={W * S}
      height={H * S}
      aria-label={
        own ? (hiding ? "Hider sight" : "Seeker sight") : "Spectator map"
      }
    />
  );
}
