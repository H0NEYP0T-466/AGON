import { NextMove } from "./NextMove";
import { useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { Flag, Tags, Trophy, Scan, Focus } from "lucide-react";
import {
  type Cell,
  type Race,
  type Track,
  sensorOffsets,
  currentLap,
  colors,
} from "./track";
import { landscape, paddock, raceway, racer } from "./motorsport";
import "./combined.css";

export const HZ = 18;

export function raceTime(tick: number) {
  const ms = Math.round((1000 * tick) / HZ);
  return (
    [Math.floor(ms / 60000), Math.floor(ms / 1000) % 60]
      .map((n) => String(n).padStart(2, "0"))
      .join(":") +
    "." +
    String(ms % 1000).padStart(3, "0")
  );
}

export function result(cell: Cell, tick: number) {
  if (!tick) return "Ready";
  if (tick < cell.result.steps) return "Racing";
  return cell.result.crash ? "Crash" : cell.result.lap ? "Finished" : "Timeout";
}

function entries(race: Race, tick: number, fraction: number) {
  return race.cells.map((cell, i) => {
    const t = Math.min(tick, cell.result.steps);
    const state = result(cell, tick);
    const stage =
      i < 3
        ? "Initial"
        : i >= 6
          ? "Final"
          : cell.step % 1000000 === 0
            ? cell.step / 1000000 + "M"
            : cell.step / 1000 + "k";
    const current = cell.frames[t],
      next = cell.frames[t + 1];
    // Only the rendered pose interpolates. Results and timing stay at the actual decision.
    const frame =
      next && fraction
        ? current.map((v, k) => (k < 3 ? v + (next[k] - v) * fraction : v))
        : current;
    const group =
      state === "Finished"
        ? 0
        : state === "Crash" || state === "Timeout"
          ? 2
          : 1;
    return {
      cell,
      i,
      t,
      state,
      frame,
      group,
      progress: Math.min(
        100,
        Math.max(0, Math.floor((frame[4] * 100) / race.laps)),
      ),
      color: colors[cell.kind],
      name: cell.kind + "-" + stage,
    };
  });
}
type Entry = ReturnType<typeof entries>[number];
type Ctx = CanvasRenderingContext2D;

function scenery(c: Ctx, race: Race, w: number, h: number) {
  const { track } = race;
  const edge = track.radii.map((r, i) => {
    const angle = (i * 2 * Math.PI) / track.radii.length;
    return [
      (r + track.width) * track.stretch * Math.cos(angle),
      (r + track.width) * Math.sin(angle),
    ];
  });
  const xs = edge.map((p) => p[0]),
    ys = edge.map((p) => p[1]);
  const left = Math.min(...xs),
    right = Math.max(...xs),
    top = Math.min(...ys),
    bottom = Math.max(...ys);
  const scale = Math.min(w / (right - left + 55), h / (bottom - top + 40));
  const x = w / 2 - ((right + left) * scale) / 2,
    y = h / 2 - ((bottom + top) * scale) / 2;
  c.save();
  c.translate(x, y);
  c.scale(scale, scale);
  landscape(c, track, race.seed, x, y, w, h, scale);
  raceway(c, track, race.seed);
  paddock(c, track, race.seed);
  c.restore();
  const shade = c.createRadialGradient(
    w / 2,
    h / 2,
    0,
    w / 2,
    h / 2,
    Math.hypot(w, h) * 0.51,
  );
  shade.addColorStop(0.45, "#00000000");
  shade.addColorStop(1, "#06101995");
  c.fillStyle = shade;
  c.fillRect(0, 0, w, h);
  return { x, y, scale, w, h };
}

type MapSize = ReturnType<typeof scenery>;
type Car = Entry & { x: number; y: number };
function drawCar(c: Ctx, car: Car, size: number) {
  c.save();
  c.translate(car.x, car.y);
  c.rotate(car.frame[2]);
  c.scale(size, size);
  c.shadowColor = "#000b";
  c.shadowOffsetX = 1.35 * size;
  c.shadowOffsetY = 1.9 * size;
  c.shadowBlur = 1.7 * size;
  c.drawImage(racer(car.color, car.i + 1), -15, -9, 30, 18);
  c.shadowColor = "transparent";
  if (car.state === "Crash") {
    c.rotate(-car.frame[2]);
    c.strokeStyle = "#ff7554";
    c.lineWidth = 1.1;
    c.beginPath();
    c.arc(0, 0, 13, 0, Math.PI * 2);
    c.stroke();
  }
  c.restore();
}

// Choose a callout near each car without moving the underlying replay coordinates.
function nameplates(c: Ctx, cars: Car[], map: MapSize, pinned: number | null) {
  const small = map.w < 580,
    height = small ? 17 : 22;
  c.font = "650 " + (small ? 10 : 12) + 'px "Inter Variable", sans-serif';
  c.textBaseline = "middle";
  const boxes = cars
    .filter((car) => pinned === null || pinned === car.i)
    .map((car) => {
      const width = Math.ceil(c.measureText(car.name).width) + 16;
      const dir =
        car.x > map.w / 2 + Math.min(5, Math.max(0, map.w / 2 - width - 24))
          ? -1
          : 1;
      const end = car.x + dir * (small ? 19 : 40);
      const left = dir === 1 ? end : end - width;
      return { car, left, width, end, top: car.y - height / 2 };
    })
    .sort((a, b) => a.top - b.top || a.car.i - b.car.i);

  // Spread nearby labels in vertical order. Keep horizontal leaders short and
  // each tag near its original height even when all nine cars share a point.
  const pitch = height + 3;
  const intersects = (a: (typeof boxes)[number], b: (typeof boxes)[number]) =>
    a.left < b.left + b.width + 4 && a.left + a.width + 4 > b.left;
  const floor = (box: (typeof boxes)[number]) =>
    box.left < 125 || box.left + box.width > map.w - 125
      ? small
        ? 39
        : 51
      : 5;
  for (let pass = 0; pass < 18; pass++) {
    for (let i = 0; i < boxes.length; i++) {
      const a = boxes[i];
      a.top = Math.min(map.h - height - 5, Math.max(floor(a), a.top));
      for (let j = i + 1; j < boxes.length; j++) {
        const b = boxes[j];
        if (!intersects(a, b)) continue;
        const push = Math.max(0, (pitch + a.top - b.top) / 2);
        a.top -= push;
        b.top += push;
      }
    }
  }
  // A final sweep guarantees separation at the bounds of the map.
  for (let i = 0; i < boxes.length; i++) {
    const a = boxes[i];
    a.top = Math.max(floor(a), Math.round(a.top));
    for (const b of boxes.slice(0, i))
      if (intersects(a, b)) a.top = Math.max(a.top, b.top + pitch);
  }
  for (let i = boxes.length - 1; i >= 0; i--) {
    const a = boxes[i];
    a.top = Math.min(map.h - height - 5, a.top);
    for (const b of boxes.slice(i + 1))
      if (intersects(a, b)) a.top = Math.min(a.top, b.top - pitch);
  }
  for (const b of boxes) {
    c.beginPath();
    c.moveTo(b.car.x, b.car.y);
    c.lineTo(b.end, b.top + height / 2);
    c.strokeStyle = b.car.color;
    c.lineWidth = 1.3;
    c.stroke();
  }
  for (const { left, top, width, car } of boxes) {
    c.beginPath();
    c.roundRect(left, top, width, height, 3);
    c.fillStyle = "#08131bf5";
    c.fill();
    c.fillStyle = car.color;
    c.fillRect(left, top + 2, 3, height - 4);
    c.fillText(car.name, left + 9, top + height / 2 + 0.5);
  }
}

function drawField(
  c: Ctx,
  map: MapSize,
  rows: Entry[],
  track: Track,
  rays: boolean,
  labels: boolean,
  pinned: number | null,
) {
  const { x, y, scale, w, h } = map;
  c.clearRect(0, 0, w, h);
  const cars = rows.map((r) => ({
    ...r,
    x: x + r.frame[0] * scale,
    y: y + r.frame[1] * scale,
  }));
  const front = (car: Car) => (car.i === pinned ? 3 : car.group === 1 ? 2 : 1);
  cars.sort((a, b) => front(a) - front(b));
  const size = Math.max(0.72, Math.min(4.5, scale * 0.71));
  for (const car of cars) {
    if (pinned !== null && car.i !== pinned) continue;
    c.beginPath();
    for (
      let j = pinned === null ? Math.max(0, car.t - 9) : 0;
      j <= car.t;
      j++
    ) {
      const [px, py] = car.cell.frames[j];
      c.lineTo(x + px * scale, y + py * scale);
    }
    c.lineTo(car.x, car.y);
    c.globalAlpha = pinned === null ? 0.26 : 0.85;
    c.lineWidth = size * 2.6;
    c.strokeStyle = car.color;
    c.stroke();
  }
  c.globalAlpha = 1;
  if (rays) {
    c.save();
    for (const car of cars) {
      if (pinned !== null && car.i !== pinned) continue;
      const obs = car.cell.decisions[car.t]?.obs;
      if (!obs) continue;
      const offsets = sensorOffsets(track, car.frame[2], obs);
      c.strokeStyle = c.fillStyle = pinned === null ? car.color : "#efff84";
      c.lineWidth = pinned === null ? 1.35 : 2;
      c.globalAlpha = pinned === null ? 0.78 : 0.96;
      c.beginPath();
      for (const [dx, dy] of offsets) {
        c.moveTo(car.x, car.y);
        c.lineTo(car.x + dx * scale, car.y + dy * scale);
      }
      c.stroke();
      for (const [dx, dy] of offsets) {
        c.beginPath();
        c.arc(
          car.x + dx * scale,
          car.y + dy * scale,
          pinned === null ? 2 : 3,
          0,
          Math.PI * 2,
        );
        c.fill();
      }
    }
    c.restore();
  }
  if (labels) nameplates(c, cars, map, pinned);
  for (const car of cars) {
    c.globalAlpha =
      pinned !== null && car.i !== pinned ? 0.26 : car.group === 2 ? 0.78 : 1;
    drawCar(c, car, size);
  }
  c.globalAlpha = 1;
}

function Field({
  race,
  rows,
  labels,
  pinned,
  follow,
  rays,
}: {
  rays: boolean;
  follow: boolean;
  race: Race;
  rows: Entry[];
  labels: boolean;
  pinned: number | null;
}) {
  const field = useRef<HTMLDivElement>(null);
  const paint = useRef<() => void>(() => {});
  const current = useRef({ rows, labels, pinned, follow, rays });
  current.current = { rows, labels, pinned, follow, rays };
  useLayoutEffect(() => {
    const host = field.current!;
    const [background, moving] = host.querySelectorAll("canvas");
    const resize = () => {
      const w = host.clientWidth,
        h = host.clientHeight;
      if (!w || !h) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      for (const el of [background, moving]) {
        const ratio =
          el === background ? Math.max(dpr, Math.min(2.25, 3000 / w)) : dpr;
        el.width = w * ratio;
        el.height = h * ratio;
        el.getContext("2d")!.scale(ratio, ratio);
      }
      const map = scenery(background.getContext("2d")!, race, w, h);
      paint.current = () => {
        const { rows, labels, pinned, follow, rays } = current.current;
        const target = pinned !== null && follow ? rows[pinned].frame : null;
        const zoom = target ? 2.55 : 1;
        const pan = (mid: number, pos: number) =>
          Math.max(mid * 2 * (1 - zoom), Math.min(0, mid - pos * zoom));
        const dx = target ? pan(w / 2, map.x + target[0] * map.scale) : 0;
        const dy = target ? pan(h / 2, map.y + target[1] * map.scale) : 0;
        background.style.transformOrigin = "top left";
        background.style.transform =
          "translate(" + dx + "px," + dy + "px) scale(" + zoom + ")";
        drawField(
          moving.getContext("2d")!,
          {
            ...map,
            x: map.x * zoom + dx,
            y: map.y * zoom + dy,
            scale: map.scale * zoom,
          },
          rows,
          race.track,
          rays,
          labels,
          pinned,
        );
      };
      paint.current();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(host);
    return () => observer.disconnect();
  }, [race]);
  useLayoutEffect(() => paint.current(), [rows, labels, pinned, follow, rays]);
  return (
    <div
      className="race-map"
      ref={field}
      role="img"
      aria-label={"Nine independent cars racing on track " + race.seed}
    >
      <canvas />
      <canvas />
    </div>
  );
}

export function Combined({
  actions,
  race,
  tick,
  checkpoint,
  fraction,
  rays,
}: {
  rays: boolean;
  fraction: number;
  race: Race;
  tick: number;
  checkpoint: ReactNode;
  actions: string[];
}) {
  const [labels, show] = useState(true);
  const [pinned, pin] = useState<number | null>(null);
  const [follow, setFollow] = useState(false);
  const autoPinned = useRef(false);
  const rows = entries(race, tick, fraction);
  const selected = pinned === null ? null : rows[pinned];
  const decision = selected?.cell.decisions[tick];
  const order = [...rows].sort(
    (a, b) =>
      a.group - b.group ||
      (a.group === 0 ? a.t - b.t : b.frame[4] - a.frame[4]),
  );
  const finished = order.filter((r) => r.group === 0);
  return (
    <section className="combined">
      <div className="field">
        <Field
          race={race}
          follow={follow}
          rays={rays}
          rows={rows}
          labels={labels}
          pinned={pinned}
        />
        <div className="race-badge">
          <Flag size={15} fill="currentColor" />
          Lap {currentLap(order[0].frame, race.laps)} / {race.laps}
        </div>
        <div className="race-controls">
          <button
            className="tags"
            aria-pressed={follow}
            title="Follow the highlighted car or the current leader"
            onClick={() => {
              if (follow && autoPinned.current) pin(null);
              autoPinned.current = !follow && pinned === null;
              if (autoPinned.current) pin(!tick ? 8 : order[0].i);
              setFollow(!follow);
            }}
          >
            {follow ? (
              <>
                <Scan />
                Overview
              </>
            ) : (
              <>
                <Focus />
                Follow
              </>
            )}
          </button>
          <button
            className="tags"
            aria-pressed={labels}
            onClick={() => {
              show(!labels);
            }}
          >
            <Tags />
            Labels
          </button>
        </div>
      </div>
      <aside className="tower">
        <div className="tower-head">
          <h2>Standings</h2>
          {checkpoint}
        </div>
        <div className="standing columns">
          <span>Pos</span>
          <span>Car</span>
          <span>Lap</span>
          <span>Time</span>
        </div>
        <div className="places">
          {order.map((r, index) => {
            const rank =
              r.group === 0
                ? finished.findIndex((f) => f.t === r.t) + 1
                : index + 1;
            const retired = r.group === 2;
            return (
              <button
                key={r.i}
                className="standing"
                aria-pressed={pinned === r.i}
                aria-label={"Highlight " + r.name}
                onClick={() => {
                  autoPinned.current = false;
                  if (pinned === r.i) setFollow(false);
                  pin(pinned === r.i ? null : r.i);
                }}
              >
                <span className="place">
                  {!tick || retired ? (
                    "–"
                  ) : rank === 1 && r.group === 0 ? (
                    <Trophy />
                  ) : (
                    rank
                  )}
                </span>
                <span className="driver" style={{ color: r.color }}>
                  <b className="car-number">{r.i + 1}</b>
                  {r.name}
                </span>
                <span className={r.state}>
                  {retired
                    ? r.state
                    : race.laps === 1
                      ? r.progress + "%"
                      : r.group === 0
                        ? "Done"
                        : currentLap(r.frame, race.laps) + "/" + race.laps}
                </span>
                <time>{raceTime(r.t)}</time>
                <i style={{ width: r.progress + "%", background: r.color }} />
              </button>
            );
          })}
        </div>
        {selected ? (
          <div className="car-moves">
            <b style={{ color: selected.color }}>{selected.name}</b>
            {decision ? (
              <NextMove
                actions={actions}
                decision={decision}
                color={selected.color}
              />
            ) : (
              <p>
                Run over at frame {selected.t}. Scrub back to see earlier moves.
              </p>
            )}
          </div>
        ) : (
          <div className="tower-note">
            Select a car to see its next move and{" "}
            {rays ? "sensor rays" : "racing line"}.
          </div>
        )}
      </aside>
    </section>
  );
}
