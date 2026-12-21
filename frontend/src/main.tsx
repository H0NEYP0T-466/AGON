import { apiFetch, hosted, fileUrl, repository } from "./pages";
import { useSetup } from "./setup";
import { MoveSummary, NextMove } from "./NextMove";
import { Fragment, lazy, Suspense, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Play,
  Pause,
  StepBack,
  StepForward,
  RotateCcw,
  Expand,
  ChartNoAxesCombined,
  Grid2X2,
  Gamepad2,
  Download,
  Flag,
  Timer,
  Radar,
  ChevronLeft,
} from "lucide-react";
import { Circuit, currentLap, colors, type Race, type Track } from "./track";
import "@fontsource-variable/inter/index.css";
import "@fontsource/barlow-condensed/latin-800-italic.css";
import "./style.css";
import { GameBrand } from "./games";

import { Combined, raceTime, HZ, result } from "./combined";

type Run = {
  source: string;
  checkpoints?: number[];
  early_steps?: number[];
  choices: Record<string, string>;
  steps: number;
  seed: number;
  origin: string;
  device: string;
  kinds: string[];
  test_episodes: number;
  actions: string[];
  summary: Record<string, string>[];
  training: Record<string, Record<string, string>[]>;
  validation: Record<string, Record<string, number>[]>;
};
const format = (n: number) => n.toLocaleString("en-US");
const stage = ["Initial", "Halfway", "Final"];
const percent = (n: number) =>
  Math.round(100 * Math.max(0, Math.min(1, n))) + "%";
async function get(url: string, body?: object) {
  const res = await apiFetch(
    "/api/" + url,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!res.ok)
    throw new Error(
      (await res.json().catch(() => ({}))).detail || "Could not load run data.",
    );
  return res.json();
}
function Arena({
  race,
  run,
  options,
  middle,
  autoPlay,
  changeStep,
  combined,
  rays,
}: {
  rays: boolean;
  combined: boolean;
  race: Race;
  run: Run;
  options: Run;
  middle: number;
  autoPlay: boolean;
  changeStep: (n: number, early?: boolean) => void;
}) {
  const [position, seek] = useState(0),
    [playing, play] = useState(autoPlay),
    [speed, setSpeed] = useState(1);
  const tick = Math.floor(position);
  const [focus, expand] = useState<number | null>(null);
  useEffect(() => expand(null), [combined]);
  const c = !combined && focus !== null ? race.cells[focus] : null;
  const max = c
    ? c.decisions.length
    : Math.max(...race.cells.map((cell) => cell.decisions.length));
  function toggle() {
    if (tick === max) seek(0);
    play(!playing);
  }
  function go(t: number) {
    play(false);
    seek(Math.min(max, Math.max(0, t)));
  }
  useEffect(() => {
    if (!playing) return;
    const start = performance.now(),
      from = position;
    let id: number;
    const advance = (now: number) => {
      const n = Math.min(
        max,
        from + (Math.max(0, now - start) * HZ * speed) / 1000,
      );
      seek(combined ? n : Math.floor(n));
      if (n < max) id = requestAnimationFrame(advance);
    };
    id = requestAnimationFrame(advance);
    return () => cancelAnimationFrame(id);
  }, [playing, max, speed, combined]);
  useEffect(() => {
    if (tick >= max) play(false);
  }, [tick, max]);
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (e.key === "Escape") expand(null);
      if (
        ["INPUT", "SELECT", "BUTTON"].includes(
          (e.target as HTMLElement)?.tagName,
        )
      )
        return;
      if (e.code === "Space") {
        e.preventDefault();
        toggle();
      }
      if (e.key === "ArrowLeft") go(tick - 1);
      if (e.key === "ArrowRight") go(tick + 1);
    }
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  });
  const f = c?.frames[Math.min(tick, c.frames.length - 1)];
  const choice = c?.decisions[tick];
  const checkpoint =
    options.validation.RNN.length > 3 ||
    (options.source !== "early" && !!options.early_steps?.length) ? (
      <label className="checkpoint">
        {combined ? "Middle" : "Compare"}
        <select
          aria-label="Middle checkpoint"
          disabled={hosted}
          value={middle}
          onChange={(e) => {
            const [value, source] = e.target.value.split("/");
            changeStep(Number(value), source === "early");
          }}
        >
          {options.validation.RNN.filter(
            (row) =>
              row.step > 0 &&
              row.step < options.steps &&
              (!options.checkpoints || options.checkpoints.includes(row.step)),
          ).map((row) => (
            <option key={row.step} value={row.step}>
              {row.step === options.steps / 2
                ? "Halfway"
                : format(row.step / 1000) + "k"}
            </option>
          ))}
          {options.source !== "early" && !!options.early_steps?.length && (
            <optgroup label="Switch to Early run · 200k final">
              {options.early_steps.map((step) => (
                <option key={step} value={step + "/early"}>
                  {step / 1000}k · Early
                </option>
              ))}
            </optgroup>
          )}
        </select>
      </label>
    ) : null;
  return (
    <>
      {combined ? (
        <Combined
          actions={run.actions}
          rays={rays}
          fraction={position - tick}
          race={race}
          tick={tick}
          checkpoint={checkpoint}
        />
      ) : c && f ? (
        <section className="detail">
          <div className="large">
            <Circuit
              track={race.track}
              color={colors[c.kind]}
              frames={c.frames}
              tick={tick}
              obs={rays ? choice?.obs : undefined}
            />
          </div>
          <aside>
            <button className="back" onClick={() => expand(null)}>
              <ChevronLeft size={16} />
              All cars
            </button>
            <h2 style={{ color: colors[c.kind] }}>{c.kind}</h2>
            <p>
              {format(c.step)} training steps · {result(c, tick)} ·{" "}
              {raceTime(Math.min(tick, c.result.steps))}
            </p>
            <div className="stats">
              <b>
                {percent(f[4] / race.laps)}
                <small>
                  Lap {currentLap(f, race.laps)}/{race.laps}
                </small>
              </b>
              <b>
                {f[6]}/{12 * race.laps}
                <small>Gates</small>
              </b>
              <b>
                {f[5].toFixed(1)}
                <small>Return</small>
              </b>
            </div>
            {choice ? (
              <NextMove
                actions={run.actions}
                decision={choice}
                color={colors[c.kind]}
              />
            ) : (
              <p>
                Episode ended at frame {c.frames.length - 1}. Step back to
                inspect the last decision.
              </p>
            )}
            {choice && (
              <p>
                Value estimate {choice.value.toFixed(2)} · Speed{" "}
                {f[3].toFixed(2)} units/step
              </p>
            )}
          </aside>
        </section>
      ) : (
        <section className="grid">
          <span className="axis">Training</span>
          {run.kinds.slice(0, 3).map((k) => (
            <strong key={k}>
              <i style={{ background: colors[k] }} />
              {k}
            </strong>
          ))}
          {stage.map((s, i) => (
            <Fragment key={s}>
              <div className="row">
                {i === 1 && checkpoint ? checkpoint : <b>{s}</b>}
                <small>{format(race.cells[i * 3].step)} steps</small>
              </div>
              {race.cells.slice(3 * i, 3 * i + 3).map((cell, j) => {
                const frame =
                    cell.frames[Math.min(tick, cell.frames.length - 1)],
                  state = result(cell, tick);
                return (
                  <button
                    key={cell.kind}
                    aria-label={
                      (i === 1 && cell.step !== run.steps / 2 ? "Custom" : s) +
                      " " +
                      cell.kind +
                      " details"
                    }
                    className="lane"
                    onClick={() => {
                      if (!cell.decisions[tick]) go(0);
                      expand(i * 3 + j);
                    }}
                  >
                    <Circuit
                      track={race.track}
                      frames={cell.frames}
                      obs={rays ? cell.decisions[tick]?.obs : undefined}
                      tick={tick}
                      color={colors[cell.kind]}
                    />
                    <div className="score">
                      <span className={"state " + state}>{state}</span>
                      <b>{percent(frame[4] / race.laps)}</b>
                      <span className="meter">
                        <i
                          style={{
                            width: percent(frame[4] / race.laps),
                            background: colors[cell.kind],
                          }}
                        />
                      </span>
                      {race.laps === 1 ? (
                        <small>{frame[6]} / 12 gates</small>
                      ) : (
                        <small className="lap-count">
                          Lap {currentLap(frame, race.laps)}/{race.laps}
                        </small>
                      )}
                      <time className="car-time">
                        {raceTime(Math.min(tick, cell.result.steps))}
                      </time>
                    </div>
                    {cell.decisions[tick] && (
                      <MoveSummary
                        actions={run.actions}
                        decision={cell.decisions[tick]}
                        color={colors[cell.kind]}
                      />
                    )}
                    <Expand size={14} className="enlarge" />
                  </button>
                );
              })}
            </Fragment>
          ))}
        </section>
      )}
      <footer>
        <button title="Reset" aria-label="Reset" onClick={() => go(0)}>
          <RotateCcw />
        </button>
        <button
          title="Back one frame"
          aria-label="Back one frame"
          onClick={() => go(tick - 1)}
        >
          <StepBack />
        </button>
        <button
          className="play"
          aria-label={playing ? "Pause" : "Play"}
          onClick={toggle}
        >
          {playing ? (
            <Pause fill="currentColor" />
          ) : (
            <Play fill="currentColor" />
          )}
        </button>
        <button
          title="Forward one frame"
          aria-label="Forward one frame"
          onClick={() => go(tick + 1)}
        >
          <StepForward />
        </button>
        <input
          aria-label="Replay timeline"
          type="range"
          min={0}
          max={max}
          value={tick}
          onChange={(e) => go(+e.target.value)}
        />
        <time
          className="clock"
          aria-label="Race time"
          title="Race time · 18 decisions per second at 1×"
        >
          <Timer />
          {raceTime(tick)}
        </time>
        <span className="frame">
          {tick} / {max}
        </span>
        <select
          aria-label="Playback speed"
          value={speed}
          onChange={(e) => setSpeed(+e.target.value)}
        >
          {[0.25, 0.5, 1, 2, 4].map((s) => (
            <option key={s} value={s}>
              {s}×
            </option>
          ))}
        </select>
      </footer>
    </>
  );
}

function Drive({
  seed,
  hard,
  laps,
  rays,
}: {
  rays: boolean;
  seed: number;
  hard: boolean;
  laps: number;
}) {
  const [round, restart] = useState(0),
    [data, set] = useState<{
      track: Track;
      frames: number[][];
      obs: number[];
    } | null>(null),
    [status, show] = useState("Connecting");
  const keys = useRef(new Set<string>());
  useEffect(() => {
    const ws = new WebSocket(
      (location.protocol === "https:" ? "wss://" : "ws://") +
        location.host +
        "/api/drive",
    );
    let busy = true,
      started = false,
      done = false,
      active = true;
    keys.current.clear();
    set(null);
    show("Connecting");
    ws.onopen = () => ws.send(JSON.stringify({ seed, hard, laps }));
    ws.onmessage = (e) => {
      if (!active) return;
      const m = JSON.parse(e.data);
      if (m.track) {
        set({ track: m.track, frames: [m.frame], obs: m.obs });
        show("Ready");
      } else
        set((d) => d && { ...d, frames: [...d.frames, m.frame], obs: m.obs });
      if (m.status) {
        done = true;
        show(m.status);
      }
      busy = false;
    };
    ws.onclose = () => {
      if (active && !done) show("Connection closed");
    };
    const down = (e: KeyboardEvent) => {
      if (e.code.startsWith("Arrow")) {
        e.preventDefault();
        keys.current.add(e.code.slice(5));
      }
    };
    const up = (e: KeyboardEvent) => keys.current.delete(e.code.slice(5));
    const clear = () => keys.current.clear();
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", clear);
    const timer = setInterval(() => {
      if (done || busy || ws.readyState !== 1) return;
      const k = keys.current;
      if (!started && !k.size) return;
      started = true;
      busy = true;
      show("Driving");
      const turn = k.has("Left") ? 1 : k.has("Right") ? 2 : 0;
      ws.send(
        JSON.stringify(k.has("Down") ? 6 : k.has("Up") ? turn : 3 + turn),
      );
    }, 1000 / 18);
    return () => {
      active = false;
      clearInterval(timer);
      ws.close();
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", clear);
    };
  }, [seed, hard, laps, round]);
  const f = data?.frames.at(-1);
  return (
    <section className="detail">
      <div className="large">
        {data && (
          <Circuit
            track={data.track}
            frames={data.frames}
            tick={data.frames.length - 1}
            color={colors.You}
            obs={rays ? data.obs : undefined}
          />
        )}
      </div>
      <aside>
        <h2>{status}</h2>
        <p>
          Use the arrow keys or hold the controls below. Pass 12 gates clockwise
          per lap. Each lap allows 320 decisions.
        </p>
        {f && data && (
          <div className="stats">
            <b>
              {percent(f[4] / laps)}
              <small>
                Lap {currentLap(f, laps)}/{laps}
              </small>
            </b>
            <b>
              {f[6]}/{12 * laps}
              <small>Gates</small>
            </b>
            <b>
              {data.frames.length - 1}
              <small>Steps</small>
            </b>
          </div>
        )}
        <div className="pad">
          {["Left", "Up", "Down", "Right"].map((k, i) => (
            <button
              key={k}
              aria-label={k}
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId);
                keys.current.add(k);
              }}
              onLostPointerCapture={() => keys.current.delete(k)}
            >
              {["←", "↑", "↓", "→"][i]}
            </button>
          ))}
        </div>
        <p>↑ Accelerate &nbsp; ↓ Brake &nbsp; ← → Steer</p>
        <button onClick={() => restart(round + 1)}>
          <RotateCcw />
          Restart
        </button>
      </aside>
    </section>
  );
}

function Research({ run }: { run: Run }) {
  const [difficulty, select] = useState("standard"),
    [metric, choose] = useState("lap");
  const [snapshot, pick] = useState(run.steps);
  const points = run.kinds.flatMap((k) =>
    run.validation[k].map((v) => v[metric]),
  );
  const min = Math.min(...points, 0),
    max = Math.max(...points, 1);
  return (
    <section className="research">
      <div className="line">
        <h2>Validation over training</h2>
        <select
          aria-label="Training metric"
          value={metric}
          onChange={(e) => choose(e.target.value)}
        >
          <option value="lap">Lap completion</option>
          <option value="score">Mean return</option>
          <option value="progress">Progress</option>
          <option value="crash">Crash rate</option>
        </select>
      </div>
      <div className="legend">
        {run.kinds.map((k) => (
          <strong key={k}>
            <i style={{ background: colors[k] }} />
            {k}
          </strong>
        ))}
      </div>
      <svg
        viewBox="0 0 920 205"
        role="img"
        aria-label="Greedy validation results by step"
      >
        {[0, 1, 2, 3, 4].map((i) => (
          <g key={i}>
            <line
              x1="54"
              x2="886"
              y1={16 + i * 39}
              y2={16 + i * 39}
              stroke="#323b41"
            />
            <text x={2} y={20 + i * 39}>
              {(max - (i * (max - min)) / 4).toFixed(2)}
            </text>
            <text x={54 + i * 208} y={199} textAnchor="middle">
              {format((i * run.steps) / 4)}
            </text>
          </g>
        ))}
        {run.kinds.map((k) => (
          <polyline
            key={k}
            points={run.validation[k]
              .map((v) =>
                [
                  54 + (832 * v.step) / run.steps,
                  172 - (156 * (v[metric] - min)) / (max - min),
                ].join(","),
              )
              .join(" ")}
            fill="none"
            strokeWidth="2.4"
            stroke={colors[k]}
          />
        ))}
      </svg>
      <p>
        Environment steps · 32 validation circuits per checkpoint · training
        seed {run.seed}
      </p>
      <div className="line">
        <h2>Held-out results</h2>
        <select
          aria-label="Evaluation checkpoint"
          value={snapshot}
          onChange={(e) => pick(+e.target.value)}
        >
          {stage.map((s, i) => (
            <option key={s} value={(i * run.steps) / 2}>
              {s}
            </option>
          ))}
        </select>
        <select
          aria-label="Test tracks"
          value={difficulty}
          onChange={(e) => select(e.target.value)}
        >
          <option value="standard">Standard</option>
          <option value="hard">Hard</option>
        </select>
      </div>
      <div style={{ overflowX: "auto" }}>
        <table>
          <thead>
            <tr>
              {[
                "Model",
                "Laps",
                "Crash",
                "Timeout",
                "Avg. return",
                "Lap steps",
                "Parameters",
                "Train time",
              ].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {run.summary
              .filter(
                (row) =>
                  row.difficulty === difficulty && +row.step === snapshot,
              )
              .map((r) => (
                <tr key={r.kind}>
                  <td style={{ color: colors[r.kind] }}>{r.kind}</td>
                  <td>{percent(+r.lap_rate)}</td>
                  <td>{percent(+r.crash_rate)}</td>
                  <td>{percent(+r.timeout_rate)}</td>
                  <td>{(+r.reward).toFixed(2)}</td>
                  <td>{r.lap_steps ? (+r.lap_steps).toFixed(1) : "—"}</td>
                  <td>{format(+r.parameters)}</td>
                  <td>
                    {Math.round(
                      +(
                        run.training[r.kind].find((d) => +d.step === snapshot)
                          ?.seconds || 0
                      ),
                    )}{" "}
                    s
                  </td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
      <p>
        Single-lap benchmark · {run.test_episodes} unseen tracks per difficulty.
        Lap steps average finishers only. One training seed. MLP uses a single
        observation.
      </p>
      <div className="downloads">
        {["summary", "episodes", "benchmark", "trajectories", "archive"].map(
          (f, i) => (
            <a
              key={f}
              href={fileUrl(
                run.source,
                f,
                "/api/download/" +
                  f +
                  "?source=" +
                  encodeURIComponent(run.source),
              )}
            >
              <Download />
              {
                [
                  "Summary CSV",
                  "Episodes CSV",
                  "Benchmark PNG",
                  "Paths PNG",
                  hosted ? "Training files" : "Full ZIP",
                ][i]
              }
            </a>
          ),
        )}
      </div>
    </section>
  );
}

function App() {
  const [page, open] = useState("Arena");
  const [rays, setRays] = useState(false);
  const [combined, setCombined] = useState(false);
  const initial = { seed: "466", hard: false, laps: 1, middle: 0 };
  const {
    run,
    live,
    draft,
    active,
    edit,
    source,
    choose,
    submit,
    controls,
    notice,
    revision,
    error: metadataError,
  } = useSetup<Run, typeof initial>("/api/run", initial);
  const [race, setRace] = useState<Race>();
  const [busy, load] = useState(false);
  const [error, fail] = useState("");
  const [retry, again] = useState(0);
  useEffect(() => {
    if (!live || page !== "Arena") return;
    let current = true;
    load(true);
    fail("");
    get("comparisons?source=" + encodeURIComponent(live.source), {
      ...active,
      seed: +active.seed,
      middle: active.middle || live.steps / 2,
    })
      .then((data) => {
        if (current) setRace(data);
      })
      .catch((e) => {
        if (current) fail(e.message);
      })
      .finally(() => {
        if (current) load(false);
      });
    return () => {
      current = false;
    };
  }, [active, live, page, retry]);
  return (
    <>
      <header>
        <div>
          <GameBrand />
          <nav>
            {["Arena", "Drive", "Research"].map((name, i) =>
              hosted && name === "Drive" ? null : (
                <button
                  key={name}
                  aria-pressed={page === name}
                  onClick={() => open(name)}
                >
                  {[<Grid2X2 />, <Gamepad2 />, <ChartNoAxesCombined />][i]}
                  {name}
                </button>
              ),
            )}
          </nav>
          <div className="run">
            {run && (
              <>
                <span />
                <select
                  title="Training run"
                  aria-label="Training run"
                  disabled={hosted}
                  value={source}
                  onChange={(e) =>
                    choose(
                      e.target.value,
                      e.target.value === "early" ? 50000 : 0,
                    )
                  }
                >
                  {Object.entries(run.choices).map(([key, title]) => (
                    <option key={key} value={key}>
                      {title}
                    </option>
                  ))}
                </select>
                Training seed {run.seed}
              </>
            )}
          </div>
        </div>
      </header>
      <main>
        <div className="intro">
          <div className="title">
            <h1>Velocity</h1>
            <div className="flag" />
            {page === "Arena" ? (
              <div role="group" aria-label="Arena view" className="view-switch">
                <button
                  aria-pressed={!combined}
                  onClick={() => setCombined(false)}
                >
                  <Grid2X2 />
                  Grid
                </button>
                <button
                  aria-pressed={combined}
                  onClick={() => setCombined(true)}
                >
                  <Flag />
                  Combined
                </button>
              </div>
            ) : (
              <span>{page === "Drive" ? "/ Manual drive" : "/ Benchmark"}</span>
            )}
            {page !== "Research" && (
              <button
                type="button"
                className="ray-switch"
                aria-pressed={rays}
                title="Show the seven distance sensors. Highlight a car in Combined to isolate its rays."
                onClick={() => setRays(!rays)}
              >
                <Radar /> Rays
              </button>
            )}
          </div>
          {page !== "Research" && (
            <form onSubmit={submit}>
              <select
                aria-label="Difficulty"
                value={draft.hard ? "hard" : "standard"}
                onChange={(e) => edit({ hard: e.target.value === "hard" })}
              >
                <option value="standard">Standard</option>
                <option value="hard">Hard</option>
              </select>
              <select
                aria-label="Laps"
                disabled={hosted}
                value={draft.laps}
                onChange={(e) => edit({ laps: +e.target.value })}
              >
                {Array.from({ length: hosted ? 1 : 10 }, (_, i) => (
                  <option key={i + 1} value={i + 1}>
                    {i + 1} {i === 0 ? "lap" : "laps"}
                  </option>
                ))}
              </select>
              {controls}
            </form>
          )}
        </div>
        {page !== "Research" && notice(active.hard ? "Hard" : "Standard")}
        {!run || !live ? (
          <div className="message">{metadataError || "Loading Velocity…"}</div>
        ) : page === "Research" ? (
          <Research key={run.source} run={run} />
        ) : page === "Drive" ? (
          <Drive key={revision} {...active} seed={+active.seed} rays={rays} />
        ) : error ? (
          <div className="message">
            {error}
            <button onClick={() => again((n) => n + 1)}>Retry</button>
          </div>
        ) : busy || !race ? (
          <div className="message">
            <Flag />
            Simulating {active.laps} {active.laps === 1 ? "lap" : "laps"} on
            circuit {active.seed}…
          </div>
        ) : (
          <Arena
            combined={combined}
            rays={rays}
            race={race}
            run={live}
            autoPlay={revision > 0}
            options={run}
            middle={draft.middle || run.steps / 2}
            changeStep={(middle, early) =>
              early ? choose("early", middle) : edit({ middle })
            }
          />
        )}
      </main>
    </>
  );
}
const TankApp = lazy(() =>
  import("./tanks").then((module) => ({ default: module.TankApp })),
);
const VaultApp = lazy(() => import("./vault"));
const HideApp = lazy(() => import("./hide"));
function Games() {
  const [game, switchTo] = useState(location.hash);
  useEffect(() => {
    const change = () => switchTo(location.hash);
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);
  const title =
    game === "#vault"
      ? "Sequence Vault"
      : game === "#hide"
        ? "Hide & Seek"
        : game === "#tank"
          ? "Tank Arena"
          : "Velocity";
  useEffect(() => {
    document.title = "AGON • " + title;
  }, [title]);
  return (
    <>
      {hosted && (
        <div className="pages-info">
          <span>Recorded model runs · Two scenario seeds</span>
          <a href={repository + "#run-locally"}>
            Run locally for live controls and custom seeds ↗
          </a>
        </div>
      )}
      <Suspense fallback={<div className="message">Loading {title}…</div>}>
        {game === "#vault" ? (
          <VaultApp />
        ) : game === "#hide" ? (
          <HideApp />
        ) : game === "#tank" ? (
          <TankApp />
        ) : (
          <App />
        )}
      </Suspense>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<Games />);
