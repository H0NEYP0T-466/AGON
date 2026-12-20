import { useEffect, useRef } from "react";
import { Application, Sprite, Graphics, Texture } from "pixi.js";

export type Track = {
  radii: number[];
  width: number;
  stretch: number;
  rays: number[];
  reach: number;
  gates: number;
};
export type Cell = {
  kind: string;
  step: number;
  frames: number[][];
  decisions: {
    probs: number[];
    obs: number[];
    action: number;
    value: number;
  }[];
  result: { lap: number; crash: number; steps: number };
};
export type Race = {
  laps: number;
  seed: number;
  hard: boolean;
  track: Track;
  cells: Cell[];
};
export function currentLap(frame: number[], laps: number) {
  return Math.min(laps, 1 + Math.floor(frame[6] / 12));
}
export const colors: Record<string, string> = {
  RNN: "#5fd8ff",
  LSTM: "#ff9264",
  Transformer: "#bf9bff",
  MLP: "#ccfa57",
  You: "#ccfa57",
};
const W = 390,
  H = 260;

// Paint the immutable track once. Pixi handles sprites, trail and sensor geometry.
function road(track: Track) {
  const canvas = document.createElement("canvas");
  canvas.width = W * 3;
  canvas.height = H * 3;
  const c = canvas.getContext("2d")!;
  c.scale(3, 3);
  c.translate(W / 2, H / 2);
  paintRoad(c, track);
  return Texture.from(canvas);
}

function paintRoad(c: CanvasRenderingContext2D, track: Track) {
  const n = track.radii.length;
  function point(i: number, offset = 0) {
    const t = (i / n) * Math.PI * 2,
      r = track.radii[i % n] + offset;
    return [Math.cos(t) * r * track.stretch, Math.sin(t) * r] as const;
  }
  function line(off: number, tint: string, size: number, dash: number[] = []) {
    c.beginPath();
    c.moveTo(...point(0, off));
    for (let i = 1; i <= n; i++) c.lineTo(...point(i, off));
    c.lineJoin = "round";
    c.strokeStyle = tint;
    c.lineWidth = size;
    c.setLineDash(dash);
    c.stroke();
  }
  const w = track.width;
  for (const side of [-1, 1]) {
    line(side * w, "#090f14", 8);
    line(side * w, "#566574", 4);
    line(side * w, "#d2d9dc", 2);
    line(side * w, "#dc6954", 2, [5, 6]);
  }
  c.beginPath();
  for (let i = 0; i <= n; i++) c.lineTo(...point(i, w));
  for (let i = n; i >= 0; i--) c.lineTo(...point(i, -w));
  c.closePath();
  c.fillStyle = "#373f49";
  c.fill();
  for (const side of [-1, 1]) {
    line(side * (w - 1.6), "#8693a1", 0.9);
    line(side * w * 0.42, "#303741", 3);
  }
  line(0, "#74818b", 0.9, [6, 6]);
  c.setLineDash([]);
  for (let k = 1; k < track.gates; k++) {
    const i = Math.round((k * n) / track.gates);
    c.beginPath();
    c.moveTo(...point(i, -w));
    c.lineTo(...point(i, w));
    c.lineWidth = 1.5;
    c.strokeStyle = "#a4b8c04a";
    c.stroke();
  }
  const x = point(0, -w)[0],
    a = (2 * w * track.stretch) / 12;
  for (let i = 0; i < 12; i++)
    for (let j = 0; j < 3; j++) {
      c.fillStyle = (i + j) % 2 ? "#f8fafc" : "#10131a";
      c.fillRect(x + i * a, j * a - 1.5 * a, a + 0.1, a + 0.1);
    }
}
function carShape(color: string) {
  const canvas = document.createElement("canvas");
  canvas.width = 120;
  canvas.height = 84;
  const c = canvas.getContext("2d")!;
  c.scale(4, 4);
  c.translate(15, 10.5);
  c.shadowColor = color;
  c.shadowBlur = 10;
  c.fillStyle = color;
  c.beginPath();
  c.roundRect(-10, -5, 20, 10, 3);
  c.fill();
  c.shadowBlur = 0;
  for (const x of [-7, 5])
    for (const y of [-6, 4]) {
      c.fillStyle = "#090f14";
      c.fillRect(x, y, 4, 2);
    }
  c.fillStyle = "#141a25";
  c.fillRect(-8, -4, 2, 8);
  c.fillRect(-3, -3, 6, 6);
  c.fillStyle = "#eef4f7";
  c.fillRect(7, -4, 2, 2);
  c.fillRect(7, 2, 2, 2);
  c.fillStyle = "#ff544d";
  c.fillRect(-10, -3, 1, 6);
  return Texture.from(canvas);
}

// The first seven observation fields are vehicle and track features.
// Each following reading is the measured fraction of maximum sensor reach.
export function sensorOffsets(track: Track, heading: number, obs: number[]) {
  return track.rays.map((angle, i) => {
    const length = obs[i + 7] * track.reach;
    return [
      Math.cos(heading + angle) * length,
      Math.sin(heading + angle) * length,
    ] as const;
  });
}

export function Circuit({
  track,
  frames,
  tick,
  color,
  obs,
}: {
  track: Track;
  frames: number[][];
  tick: number;
  color: string;
  obs?: number[];
}) {
  const host = useRef<HTMLDivElement>(null);
  const render = useRef<() => void>(() => {});
  const current = useRef({ tick, frames, obs });
  current.current = { tick, frames, obs };
  useEffect(() => {
    const app = new Application();
    let closed = false,
      ready = false;
    app
      .init({
        preference: "canvas",
        width: W,
        height: H,
        resolution: 2,
        backgroundAlpha: 0,
        autoStart: false,
        antialias: true,
      })
      .then(() => {
        if (closed) {
          app.destroy(true);
          return;
        }
        const bg = new Sprite(road(track));
        bg.width = W;
        bg.height = H;
        const car = new Sprite(carShape(color));
        car.width = 30;
        car.height = 21;
        car.anchor.set(0.5);
        const overlay = new Graphics();
        overlay.position.set(W / 2, H / 2);
        app.stage.addChild(bg, overlay, car);
        host.current!.appendChild(app.canvas);
        ready = true;
        render.current = () => {
          const { tick, frames, obs } = current.current;
          const t = Math.min(tick, frames.length - 1);
          const [x, y, a] = frames[t];
          car.position.set(x + W / 2, y + H / 2);
          car.rotation = a;
          overlay.clear();
          if (t > 0) {
            overlay.moveTo(frames[0][0], frames[0][1]);
            for (let j = 1; j <= t; j++)
              overlay.lineTo(frames[j][0], frames[j][1]);
            overlay.stroke({ width: 3.5, color, alpha: 0.8, join: "round" });
          }
          if (obs)
            sensorOffsets(track, a, obs).forEach(([dx, dy]) => {
              overlay
                .moveTo(x, y)
                .lineTo(x + dx, y + dy)
                .stroke({ width: 1.2, color: "#efff84", alpha: 0.92 })
                .circle(x + dx, y + dy, 1.65)
                .fill("#efff84");
            });
          app.render();
        };
        render.current();
      });
    return () => {
      closed = true;
      render.current = () => {};
      if (ready)
        app.destroy(true, {
          children: true,
          texture: true,
          textureSource: true,
        });
    };
  }, [track, color]);
  useEffect(() => render.current(), [tick, frames, obs]);
  return <div className="circuit" ref={host} aria-hidden="true" />;
}
