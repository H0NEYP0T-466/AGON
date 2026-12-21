import { apiFetch, hosted, fileUrl } from "./pages";
import { useSetup, type Checkpoint } from "./setup";
import { Fragment, useState, useEffect, useMemo } from "react";
import {
  Play,
  Pause,
  StepForward,
  StepBack,
  RotateCcw,
  Download,
  ChevronLeft,
  Grid2X2,
  Gamepad2,
  ChartNoAxesCombined,
  LockKeyhole,
  LockKeyholeOpen,
} from "lucide-react";
import { colors } from "./track";
import { GameBrand } from "./games";
import { NextMove, type Move } from "./NextMove";
import "./vault.css";

type Config = {
  seed: number;
  length: number;
  delay: number;
  mode: string;
  middle: number;
};
type Cell = {
  kind: string;
  step: number;
  hits: boolean[];
  decisions: (Move & { value: number })[];
  rewards: number[];
};
type BoardData = { pads: number[]; code: number[] };
type Race = Config & BoardData & { cells: Cell[]; seconds_per_tick: number };
type Row = {
  kind: string;
  mode: string;
  length: number;
  delay: number;
  accuracy: number;
  success: number;
  prefix: number;
  positions: number[];
  return: number;
};
type Run = {
  source: string;
  choices: string[];
  origin: string;
  hardware: string;
  steps: number;
  checkpoints: number[];
  seed: number;
  kinds: string[];
  actions: string[];
  symbols: string[];
  lengths: number[];
  delays: number[];
  n: number;
  summary: Row[];
  compute: {
    kind: string;
    parameters: number;
    episodes: number;
    seconds: number;
    cpu_ms_per_code: number;
  }[];
};
const short = (n: number) =>
  n >= 1e6 ? n / 1e6 + "M" : n ? n / 1000 + "k" : "0";
const pct = (n: number) => (n * 100).toFixed(1) + "%";
const modes: Record<string, string> = {
  memory: "From memory",
  visible: "Cue visible",
  cleared: "Memory cleared",
};
const palette = ["#62d9ff", "#ffab50", "#dd92ff", "#6befb4"];
const directions = ["North", "East", "South", "West"];
const points = [
  [0, -70],
  [70, 0],
  [0, 70],
  [-70, 0],
];
async function api<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const r = await apiFetch("/api/vault/" + path, {
    signal,
    ...(body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {}),
  });
  if (!r.ok)
    throw Error(
      (await r.json().catch(() => null))?.detail ||
        "Unable to open Sequence Vault",
    );
  return r.json();
}

function Glyph({
  id,
  x = 0,
  y = 0,
  size = 1,
}: {
  id: number;
  x?: number;
  y?: number;
  size?: number;
}) {
  return (
    <g transform={`translate(${x} ${y}) scale(${size})`} fill={palette[id]}>
      {
        [
          <path key="d" d="M0 -13 12 0 0 13 -12 0Z" />,
          <circle key="c" r="10.5" />,
          <path key="t" d="M0 -12 12 10 -12 10Z" />,
          <rect key="r" x="-10" y="-10" height="20" width="20" rx="2" />,
        ][id]
      }
    </g>
  );
}

function DialDefs() {
  return (
    <svg className="vault-defs" aria-hidden="true">
      <defs>
        <radialGradient id="well">
          <stop stopColor="#324456" />
          <stop offset=".78" stopColor="#202d3a" />
          <stop offset="1" stopColor="#0b1219" />
        </radialGradient>
        <linearGradient id="rim" x1="0" y1="0" x2=".4" y2="1">
          <stop stopColor="#94a7b6" />
          <stop offset=".35" stopColor="#36495b" />
          <stop offset=".65" stopColor="#202c39" />
          <stop offset="1" stopColor="#526679" />
        </linearGradient>
        <g id="dial-shell">
          <circle r="103" fill="#090f15" stroke="#293b4b" strokeWidth="2" />
          <circle r="97" fill="url(#well)" stroke="url(#rim)" strokeWidth="6" />
          <circle
            r="91"
            fill="none"
            stroke="#66788b"
            strokeWidth="3"
            strokeDasharray="1 6.147"
          />
          <circle r="71" fill="none" stroke="#0d1721" strokeWidth="5" />
          <circle r="71" fill="none" stroke="#536274" strokeDasharray="3 5" />
          {Array.from({ length: 8 }, (_, i) => (
            <g key={i} transform={`rotate(${i * 45 + 22.5})`}>
              <path d="M0 -93V-41" stroke="#0c1822" strokeWidth="1.5" />
              <circle cy="-84" r="3" fill="#637485" stroke="#15202b" />
              <path d="M-2 -84h4" stroke="#111a23" />
            </g>
          ))}
          <circle r="46" fill="#101924" stroke="url(#rim)" strokeWidth="3" />
          <circle
            r="39"
            fill="#0b111a"
            stroke="#45586b"
            strokeDasharray="11 4"
          />
        </g>
      </defs>
    </svg>
  );
}
function Dial({
  pads,
  cueIndex,
  cue,
  action,
  frac,
  complete,
  hits,
  press,
}: {
  pads: number[];
  cueIndex: number;
  cue?: number;
  action?: number;
  frac: number;
  complete: boolean;
  hits: boolean[];
  press?: (a: number) => void;
}) {
  const p = action == null ? [0, 0] : points[action];
  const travel = Math.min(1, frac * 2.4, (1 - frac) * 2.8);
  const success = complete && hits.every(Boolean);
  const color = complete
    ? success
      ? "#cefc64"
      : "#ff8a79"
    : cue != null
      ? palette[cue]
      : "#7793a6";
  return (
    <svg
      viewBox="-111 -108 222 216"
      className="vault-dial"
      role="img"
      aria-label="Four floor pads around the vault"
    >
      <use href="#dial-shell" />
      {points.map(([x, y], i) => {
        const id = pads[i],
          active = action === i,
          tint = palette[id];
        return (
          <g
            key={i}
            transform={`translate(${x} ${y})`}
            onClick={() => press?.(i)}
            style={{ cursor: press ? "pointer" : "default" }}
          >
            <rect
              x="-21"
              y="-19"
              width="42"
              height="43"
              rx="10"
              fill="#080e16"
            />
            <rect
              x="-20"
              y="-20"
              width="40"
              height="40"
              rx="9"
              fill="#121d29"
              stroke={tint}
              strokeOpacity={active ? 1 : 0.6}
              strokeWidth={active ? 3 : 1.2}
            />
            <rect
              x="-17"
              y="-17"
              width="34"
              height="34"
              rx="7"
              fill={tint}
              opacity={active ? 0.35 : 0.09}
            />
            <Glyph id={id} />
          </g>
        );
      })}
      <circle r="32" fill={color} opacity=".1" />
      <circle
        r="32"
        fill="none"
        stroke={color}
        strokeWidth="2"
        strokeDasharray="44 6"
        transform={`rotate(${frac * 90})`}
      />
      {complete ? (
        <g color={color}>
          {success ? (
            <LockKeyholeOpen x="-17" y="-17" size={34} />
          ) : (
            <LockKeyhole x="-17" y="-17" size={34} />
          )}
        </g>
      ) : cue != null ? (
        <g key={cueIndex} className="vault-flash">
          <Glyph id={cue} size={1.65} />
        </g>
      ) : (
        <circle r="5" fill="#596e7c" />
      )}
      {action != null && (
        <g>
          <path
            d={`M0 0L${p[0]} ${p[1]}`}
            stroke={palette[pads[action]]}
            strokeWidth="3"
            strokeDasharray="6 4"
          />
          <g
            transform={`translate(${p[0] * travel} ${p[1] * travel})`}
            opacity={cue != null ? Math.min(1, travel * 2) : 1}
          >
            <circle r="12" fill="#fff" opacity=".25" />
            <circle r="8" fill="#fff" stroke="#0b1923" strokeWidth="2" />
            <circle r="4" fill="#203345" />
          </g>
        </g>
      )}
    </svg>
  );
}

function Meter({ hits, length }: { hits: boolean[]; length: number }) {
  return (
    <div
      className="vault-meter"
      aria-label={hits.filter(Boolean).length + " correct of " + length}
    >
      {Array.from({ length }, (_, i) => (
        <i key={i} className={i >= hits.length ? "" : hits[i] ? "yes" : "no"} />
      ))}
    </div>
  );
}

function save(race: Race) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(race)], { type: "application/json" }),
  );
  a.download = "Sequence-Vault-" + race.seed + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function Arena({
  race,
  run,
  checkpoint,
  autoPlay,
}: {
  race: Race;
  run: Run;
  checkpoint: Checkpoint;
  autoPlay: boolean;
}) {
  const [pos, seek] = useState(0),
    [playing, toggle] = useState(autoPlay),
    [speed, pace] = useState(1),
    [focus, zoom] = useState<number | null>(null);
  const { length, delay, code, cells, pads, seconds_per_tick: dt } = race;
  const start = length + delay,
    end = start + length,
    tick = Math.floor(pos),
    slot = tick - start,
    done = tick >= end;
  const cue =
    tick < length
      ? code[tick]
      : slot >= 0 && race.mode === "visible"
        ? code[slot]
        : undefined;
  const status = done
    ? "Complete"
    : tick < length
      ? `Watch · ${tick + 1}/${length}`
      : tick < start
        ? `Blank · ${tick - length + 1}/${delay}`
        : `Recall · ${slot + 1}/${length}`;
  useEffect(() => {
    if (!playing) return;
    const from = performance.now(),
      at = pos;
    let id = 0;
    function frame(now: number) {
      const next = Math.min(
        end,
        at + (Math.max(0, now - from) * speed) / (dt * 1000),
      );
      seek(next);
      if (next >= end) toggle(false);
      else id = requestAnimationFrame(frame);
    }
    id = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(id);
  }, [playing, speed, end, dt]);
  const jump = (i: number) => {
    toggle(false);
    seek(Math.max(0, Math.min(end, i)));
  };
  const inspect = (i: number) => {
    zoom(i);
    if (done) jump(start);
  };
  const hits = (c: Cell) => c.hits.slice(0, Math.max(0, slot));
  const outcome = (c: Cell) =>
    !done ? status : c.hits.every(Boolean) ? "Opened" : "Locked";
  function board(c: Cell) {
    const d = c.decisions[slot],
      h = hits(c);
    return (
      <>
        <Dial
          pads={pads}
          cueIndex={tick}
          cue={cue}
          action={d?.action}
          frac={pos - tick}
          complete={done}
          hits={h}
        />
        <div className="vault-readout">
          <small className={done ? (c.hits.every(Boolean) ? "yes" : "no") : ""}>
            {outcome(c)}
          </small>
          <b>
            {h.filter(Boolean).length}
            <span> / {length}</span>
          </b>
          <Meter hits={h} length={length} />
          <small style={{ color: colors[c.kind] }}>
            {d
              ? run.symbols[pads[d.action]] + " " + pct(d.probs[d.action])
              : cue != null
                ? run.symbols[cue]
                : done
                  ? "Prefix " +
                    (c.hits.every(Boolean) ? length : c.hits.indexOf(false))
                  : "Hold"}
          </small>
        </div>
      </>
    );
  }
  const selected = focus == null ? null : cells[focus];
  const d = selected?.decisions[slot];
  return (
    <>
      {selected ? (
        <section className="detail vault-detail">
          <div className="vault-stage">{board(selected)}</div>
          <aside>
            <button className="back" onClick={() => zoom(null)}>
              <ChevronLeft />
              All models
            </button>
            <h2 style={{ color: colors[selected.kind] }}>
              {selected.kind} · {short(selected.step)}
            </h2>
            <p>
              {length} symbols · {delay} blank ticks · {modes[race.mode]}
            </p>
            {d ? (
              <>
                <NextMove
                  actions={pads.map(
                    (id, i) => directions[i] + " · " + run.symbols[id],
                  )}
                  decision={d}
                  color={colors[selected.kind]}
                />
                <p>
                  Value {d.value.toFixed(2)} · {slot} presses recorded
                </p>
              </>
            ) : (
              <p>
                {done
                  ? outcome(selected)
                  : cue != null
                    ? "Remember this symbol. Movement is paused."
                    : "No cue. The vault is waiting."}
              </p>
            )}
            <h3>Recorded presses</h3>
            <div className="vault-presses">
              {selected.decisions.slice(0, Math.max(0, slot)).map((p, i) => (
                <span key={i} className={selected.hits[i] ? "yes" : "no"}>
                  {i + 1} · {run.symbols[pads[p.action]]}{" "}
                  {selected.hits[i] ? "✓" : "×"}
                </span>
              ))}
            </div>
          </aside>
        </section>
      ) : (
        <section className="grid vault-grid">
          <span className="axis">Training</span>
          {run.kinds.slice(0, 3).map((k) => (
            <strong key={k}>
              <i style={{ background: colors[k] }} />
              {k}
            </strong>
          ))}
          {["Initial", "Halfway", "Final"].map((label, i) => (
            <Fragment key={i}>
              <div className="row">
                {i === 1 ? (
                  <select
                    aria-label="Checkpoint"
                    value={checkpoint.value}
                    onChange={(e) => checkpoint.select(+e.target.value)}
                  >
                    {checkpoint.options.slice(1, -1).map((n) => (
                      <option key={n} value={n}>
                        {n === checkpoint.options.at(-1)! / 2
                          ? "Halfway"
                          : short(n)}
                      </option>
                    ))}
                  </select>
                ) : (
                  <b>{label}</b>
                )}
                <small>{short(cells[i * 3].step)} steps</small>
              </div>
              {cells.slice(i * 3, i * 3 + 3).map((c, j) => (
                <button
                  className="vault-tile"
                  key={j}
                  aria-label={"Inspect " + c.kind + " " + short(c.step)}
                  onClick={() => inspect(i * 3 + j)}
                >
                  {board(c)}
                </button>
              ))}
            </Fragment>
          ))}
        </section>
      )}
      <footer>
        <button aria-label="Reset" onClick={() => jump(0)}>
          <RotateCcw />
        </button>
        <button aria-label="Previous frame" onClick={() => jump(tick - 1)}>
          <StepBack />
        </button>
        <button
          className="play"
          aria-label={playing ? "Pause" : "Play replay"}
          onClick={() => {
            if (done) seek(0);
            toggle(!playing);
          }}
        >
          {playing ? <Pause /> : <Play />}
        </button>
        <button aria-label="Next frame" onClick={() => jump(tick + 1)}>
          <StepForward />
        </button>
        <input
          type="range"
          min={0}
          max={end}
          value={tick}
          aria-label="Timeline"
          onChange={(e) => jump(+e.target.value)}
        />
        <time>
          {(pos * dt).toFixed(1)} / {(end * dt).toFixed(1)}s
        </time>
        <select
          aria-label="Speed"
          value={speed}
          onChange={(e) => pace(+e.target.value)}
        >
          {[0.5, 1, 2, 4].map((n) => (
            <option key={n} value={n}>
              {n}×
            </option>
          ))}
        </select>
        <button aria-label="Export replay" onClick={() => save(race)}>
          <Download />
        </button>
      </footer>
      {done ? (
        <Solution code={code} run={run} />
      ) : (
        <p>
          Watch the center, then follow the white runner to each pad. A miss
          locks the vault. The remaining presses measure recall at each
          position. Select a model for its next move.
        </p>
      )}
    </>
  );
}

function Solution({ code, run }: { code: number[]; run: Run }) {
  return (
    <div className="vault-presses">
      Code{" "}
      {code.map((id, i) => (
        <span key={i} style={{ color: palette[id] }}>
          {run.symbols[id]}
        </span>
      ))}
    </div>
  );
}

function Challenge({ config, run }: { config: Config; run: Run }) {
  const [data, set] = useState<BoardData>(),
    [tick, advance] = useState(-1),
    [presses, record] = useState<number[]>([]),
    [hits, grade] = useState<boolean[]>([]),
    [error, fail] = useState(""),
    [busy, wait] = useState(false);
  const { length, delay } = config,
    start = length + delay;
  useEffect(() => {
    const c = new AbortController();
    api<BoardData>("play", config, c.signal)
      .then(set)
      .catch((e) => {
        if (!c.signal.aborted) fail(e.message);
      });
    return () => c.abort();
  }, [config]);
  useEffect(() => {
    if (tick < 0 || tick >= start) return;
    const timer = setTimeout(() => advance(tick + 1), 850);
    return () => clearTimeout(timer);
  }, [tick, start]);
  const finished = presses.length === length,
    ready = tick >= start && !finished && !busy;
  async function press(i: number) {
    if (!ready) return;
    wait(true);
    const next = [...presses, i];
    try {
      const result = await api<{ hits: boolean[] }>("play", {
        ...config,
        presses: next,
      });
      record(next);
      grade(result.hits);
    } catch (e) {
      fail(String(e));
    } finally {
      wait(false);
    }
  }
  useEffect(() => {
    const listener = (e: KeyboardEvent) => {
      if (
        !ready ||
        e.repeat ||
        ["INPUT", "SELECT"].includes((e.target as HTMLElement).tagName)
      )
        return;
      const i = ["ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft"].indexOf(
        e.key,
      );
      if (i >= 0) {
        e.preventDefault();
        press(i);
      }
    };
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  });
  if (error || !data)
    return <div className="message">{error || "Setting the lock…"}</div>;
  const cue =
    tick < length
      ? data.code[tick]
      : tick >= start && config.mode === "visible"
        ? data.code[presses.length]
        : undefined;
  return (
    <section className="detail vault-detail">
      <div className="vault-stage">
        <Dial
          pads={data.pads}
          cueIndex={tick + presses.length}
          cue={cue}
          complete={finished}
          hits={hits}
          frac={0}
          press={ready ? press : undefined}
        />
      </div>
      <aside>
        <h2>
          {tick < 0
            ? "Your turn"
            : finished
              ? hits.every(Boolean)
                ? "Vault opened"
                : "Vault locked"
              : tick < length
                ? "Watch " + (tick + 1) + " / " + length
                : tick < start
                  ? "Hold · " + (start - tick)
                  : "Press " + (presses.length + 1) + " / " + length}
        </h2>
        <p>
          Remember the symbols in order. Click a pad or use the arrow keys to
          repeat the sequence. Each press counts once, even for repeated
          symbols.
        </p>
        {tick < 0 ? (
          <button className="vault-start" onClick={() => advance(0)}>
            <Play />
            Start sequence
          </button>
        ) : (
          <>
            <Meter hits={hits} length={length} />
            <p>
              {hits.length
                ? hits.filter(Boolean).length +
                  " correct · " +
                  hits.length +
                  " pressed"
                : cue != null
                  ? run.symbols[cue]
                  : "Wait for recall"}
            </p>
            <div className="vault-keys">
              {data.pads.map((id, i) => (
                <button
                  key={i}
                  disabled={!ready}
                  style={{ color: palette[id] }}
                  onClick={() => press(i)}
                >
                  {["↑", "→", "↓", "←"][i]} {run.symbols[id]}
                </button>
              ))}
            </div>
            {finished && <Solution code={data.code} run={run} />}
          </>
        )}
      </aside>
    </section>
  );
}

function Research({ config, run }: { config: Config; run: Run }) {
  const rows = run.summary.filter(
    (r) =>
      r.length === config.length &&
      r.delay === config.delay &&
      r.mode === config.mode,
  );
  const url = (name: string) =>
    fileUrl(
      run.source,
      name,
      "/api/vault/download/" + name + "?source=" + run.source,
    );
  const [plot, set] = useState("learning");
  return (
    <section className="research">
      <h2>
        {modes[config.mode]} · {config.length} symbols · {config.delay} blank
        ticks
      </h2>
      <p>
        Final checkpoints on the same {run.n} held-out codes per model. Opened
        requires every press to be correct. Prefix counts correct presses before
        the first miss. The MLP sees the current slot and pads without a record
        of the flashes.
      </p>
      <div className="vault-scroll">
        <table>
          <thead>
            <tr>
              {[
                "Model",
                "Opened",
                "Avg. prefix",
                "Correct pads",
                "Return",
                "Parameters",
                "Training",
              ].map((label) => (
                <th key={label}>{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const c = run.compute.find((x) => x.kind === r.kind)!;
              return (
                <tr key={r.kind}>
                  <td style={{ color: colors[r.kind] }}>{r.kind}</td>
                  <td>{pct(r.success)}</td>
                  <td>
                    {r.prefix.toFixed(2)} / {r.length}
                  </td>
                  <td>{pct(r.accuracy)}</td>
                  <td>{r.return.toFixed(2)}</td>
                  <td>{c.parameters.toLocaleString()}</td>
                  <td>{c.seconds.toFixed(1)}s</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <h3>Correct presses by position</h3>
      <div className="vault-scroll">
        <table className="vault-heat">
          <thead>
            <tr>
              <th>Slot</th>
              {rows[0].positions.map((_, i) => (
                <th key={i}>{i + 1}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.kind}>
                <td style={{ color: colors[r.kind] }}>{r.kind}</td>
                {r.positions.map((p, i) => (
                  <td
                    style={{ background: "rgba(54,190,156," + p * 0.5 + ")" }}
                    key={i}
                  >
                    {Math.round(100 * p)}%
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        {run.origin} · {run.hardware} · Training seed {run.seed}. One run per
        model. Delay 12 is beyond the training range. Compare memory cleared
        with normal recall to test dependence on earlier cues.
      </p>
      <div className="line">
        <h2>Training and evaluation</h2>
        <select
          aria-label="Plot"
          value={plot}
          onChange={(e) => set(e.target.value)}
        >
          <option value="learning">Learning curve</option>
          <option value="benchmark">Sequence lengths</option>
          <option value="delay">Blank delay</option>
        </select>
      </div>
      <img src={url(plot)} alt={plot + " for all four policies"} />
      <div className="downloads">
        {["summary", "episodes", "compute", "validation", plot, "archive"].map(
          (name) => (
            <a
              key={name}
              href={url(name)}
              download={!(hosted && name === "archive")}
            >
              <Download />
              {name === "archive"
                ? hosted
                  ? "Training files"
                  : "Full ZIP"
                : name + (name === plot ? ".png" : ".csv")}
            </a>
          ),
        )}
      </div>
    </section>
  );
}

function Compare({
  config,
  run,
  checkpoint,
  autoPlay,
}: {
  config: Config;
  run: Run;
  checkpoint: Checkpoint;
  autoPlay: boolean;
}) {
  const [race, load] = useState<Race>(),
    [error, fail] = useState("");
  useEffect(() => {
    const c = new AbortController();
    api<Race>("replay?source=" + run.source, config, c.signal)
      .then(load)
      .catch((e) => {
        if (!c.signal.aborted) fail(e.message);
      });
    return () => c.abort();
  }, [config, run.source]);
  return race ? (
    <Arena race={race} run={run} checkpoint={checkpoint} autoPlay={autoPlay} />
  ) : (
    <div className="message">{error || "Loading policies…"}</div>
  );
}

const initial = { seed: "466", length: 8, delay: 2, mode: "memory", middle: 0 };
export default function VaultApp() {
  const [page, open] = useState("Arena");
  const {
    run,
    live,
    source,
    choose,
    draft: config,
    active,
    edit: change,
    controls,
    notice,
    submit,
    revision,
    error,
  } = useSetup<Run, typeof initial>("/api/vault/run", initial);
  const human = page === "Play";
  const applied = useMemo(
    () => ({
      ...active,
      seed: +active.seed,
      middle: active.middle || (live?.steps ?? 0) / 2,
      mode: human && active.mode === "cleared" ? "memory" : active.mode,
    }),
    [active, live, human],
  );
  function selector(
    label: string,
    value: number,
    opts: number[],
    set: (n: number) => void,
    unit: string,
  ) {
    return (
      <select
        aria-label={label}
        value={value}
        onChange={(e) => set(+e.target.value)}
      >
        {opts.map((n) => (
          <option key={n} value={n}>
            {n} {unit}
          </option>
        ))}
      </select>
    );
  }
  return (
    <>
      <header>
        <div>
          <GameBrand vault />
          <nav>
            {["Arena", "Play", "Research"].map((label, i) => (
              <button
                key={label}
                aria-pressed={page === label}
                onClick={() => open(label)}
              >
                {[<Grid2X2 />, <Gamepad2 />, <ChartNoAxesCombined />][i]}
                {label}
              </button>
            ))}
          </nav>
          {run && (
            <div className="run">
              <span />
              <select
                aria-label="Training run"
                disabled={hosted}
                value={source}
                onChange={(e) => choose(e.target.value)}
              >
                {run.choices.map((k) => (
                  <option key={k} value={k}>
                    {k === "vault" ? "Kaggle · 3M" : "Local · 200k"}
                  </option>
                ))}
              </select>
              Seed {run.seed}
            </div>
          )}
        </div>
      </header>
      <main className="vault">
        <DialDefs />
        {run && live ? (
          <>
            <div className="intro">
              <h1>Sequence Vault</h1>
              <form onSubmit={submit}>
                {selector(
                  "Sequence length",
                  config.length,
                  run.lengths,
                  (n) => change({ length: n }),
                  "symbols",
                )}
                {selector(
                  "Blank delay",
                  config.delay,
                  run.delays,
                  (n) => change({ delay: n }),
                  "blank ticks",
                )}
                <select
                  aria-label="Recall mode"
                  value={
                    human && config.mode === "cleared" ? "memory" : config.mode
                  }
                  onChange={(e) => change({ mode: e.target.value })}
                >
                  {Object.entries(modes).map(([m, label]) =>
                    human && m === "cleared" ? null : (
                      <option key={m} value={m}>
                        {label}
                      </option>
                    ),
                  )}
                </select>
                {page !== "Research" && controls}
              </form>
            </div>
            {page !== "Research" && notice(applied.length + " symbols")}
            {page === "Research" ? (
              <Research config={{ ...config, seed: +config.seed }} run={run} />
            ) : human ? (
              <Challenge key={revision} config={applied} run={live} />
            ) : (
              <Compare
                key={revision}
                config={applied}
                run={live}
                autoPlay={revision > 0}
                checkpoint={{
                  value: config.middle || run.steps / 2,
                  options: run.checkpoints,
                  select: (middle) => change({ middle }),
                }}
              />
            )}
          </>
        ) : (
          <div className="message">{error || "Loading Sequence Vault…"}</div>
        )}
      </main>
    </>
  );
}
