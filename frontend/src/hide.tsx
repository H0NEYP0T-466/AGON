import { apiFetch, hosted, fileUrl } from "./pages";
import { useSetup, type Checkpoint } from "./setup";
import { NextMove } from "./NextMove";
import { Fragment, useState, useEffect, useRef } from "react";
import { GameBrand } from "./games";
import { Board, type Snapshot } from "./rooms";
import { colors } from "./track";
import {
  Grid2X2,
  Gamepad2,
  ChartNoAxesCombined,
  ChevronLeft,
  Eye,
  ScanEye,
  Play,
  Pause,
  RotateCcw,
  StepBack,
  StepForward,
  Download,
  Expand,
  Clock3,
} from "lucide-react";
import "./hide.css";
type Score = {
  kind: string;
  step: number;
  delay: number;
  reset: number;
  n: number;
  captures: number;
  hidden_pct?: number;
  mean_ticks: number;
  tag_ticks: number | null;
  mean_reward: number;
  reacquire_ticks: number | null;
  returns: number;
  opponent?: string;
};
type Run = {
  source: string;
  game: string;
  steps: number;
  seed: number;
  n: number;
  hardware: string;
  limit: number;
  hz: number;
  kinds: string[];
  actions: string[];
  role: "hider" | "seeker";
  roles: Record<string, string>;
  hiders?: string[];
  seekers?: string[];
  neural: string[];
  duels: (Score & { seeker: string })[];
  checkpoints: number[];
  summary: Score[];
  profiles: Score[];
  probe: (Score & {
    masked: number;
    repeated: number;
    extra: number;
    lo: number;
    hi: number;
  })[];
  choices: Record<string, number>;
};
type Config = {
  role: Run["role"];
  neural?: string;
  seed: number;
  mode: number;
  delay: number;
  middle: number;
  forget: boolean;
};
type Cell = {
  kind: string;
  step: number;
  frames: Snapshot[];
  prep: Snapshot[];
  decisions: {
    obs: number[];
    probs: number[];
    action: number;
    value: number;
  }[];
  result: { opponent: string; caught: number; ticks: number };
};
type View = { cones: boolean; own: boolean };
const short = (n: number) =>
  n >= 1e6 ? n / 1e6 + "M" : n ? n / 1000 + "k" : "0";
const stamp = (n: number, hz: number) => (n / hz).toFixed(2) + "s";
const sighting = (f: Snapshot) => f.seekerVisible ?? f.visible;
const sound = (f: Snapshot) => f.bearing?.some(Boolean);
const status = (f: Snapshot, own: boolean) =>
  f.outcome === 1
    ? "Tagged"
    : f.outcome === 2
      ? "Escaped"
      : f.seekerVisible !== undefined
        ? own
          ? f.seekerVisible
            ? "In sight"
            : sound(f)
              ? "Footsteps"
              : "Quiet"
          : f.visible
            ? "Spotted"
            : "Hidden"
        : f.closed
          ? "Shutter"
          : f.visible
            ? "In sight"
            : "Searching";
const badges = ["Initial", "Middle", "Final"];
async function get<T>(
  path: string,
  signal: AbortSignal,
  body?: Config,
): Promise<T> {
  const r = await apiFetch("/api/hide/" + path, {
    signal,
    ...(body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {}),
  });
  if (!r.ok) throw Error((await r.json()).detail || "Unable to load run.");
  return r.json();
}
const initial = { seed: "466", mode: -1, delay: 2, middle: 0, forget: false };
export default function HideApp() {
  const [page, open] = useState("Arena");
  const setup = useSetup<Run, typeof initial>("/api/hide/run", initial);
  const { run, live, source, choose, error } = setup;
  return (
    <>
      <header>
        <div>
          <GameBrand hide />
          <nav>
            {["Arena", "Play", "Research"].map((n, i) =>
              hosted && n === "Play" ? null : (
                <button
                  aria-pressed={page === n}
                  key={n}
                  onClick={() => open(n)}
                >
                  {[<Grid2X2 />, <Gamepad2 />, <ChartNoAxesCombined />][i]}
                  {n}
                </button>
              ),
            )}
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
                {Object.entries(run.choices).map(([k, v]) => (
                  <option key={k} value={k}>
                    {k.endsWith("-demo") ? "Local pilot" : "Kaggle"} ·{" "}
                    {short(v)}
                  </option>
                ))}
              </select>{" "}
              Training seed {run.seed}
            </div>
          )}
        </div>
      </header>
      <main className="hide">
        {run && live ? (
          <Lab run={run} live={live} setup={setup} page={page} />
        ) : (
          <div className="message">{error || "Loading Hide & Seek…"}</div>
        )}
      </main>
    </>
  );
}

function Lab({
  run,
  live,
  setup,
  page,
}: {
  run: Run;
  live: Run;
  setup: ReturnType<typeof useSetup<Run, typeof initial>>;
  page: string;
}) {
  const { draft, active, edit, choose, submit, controls, notice, revision } =
    setup;
  const { mode, delay, forget } = draft;
  const hiding = live.role === "hider";
  const [own, limit] = useState(false),
    [cones, show] = useState(true);
  const config: Config = {
    role: live.role,
    seed: +active.seed,
    mode: active.mode >= 3 ? -1 : active.mode,
    neural: active.mode >= 3 ? live.neural[active.mode - 3] : undefined,
    delay: active.delay,
    middle: active.middle || live.steps / 2,
    forget: page === "Arena" && active.forget,
  };
  return (
    <>
      <div className="intro">
        <div className="title">
          <h1>Hide &amp; Seek</h1>
          <div
            className="view-switch hs-role"
            role="group"
            aria-label="Controlled role"
          >
            {["seeker", "hider"].map((role) => (
              <button
                key={role}
                aria-pressed={role === run.role}
                disabled={!run.roles[role]}
                onClick={() => {
                  if (role !== run.role) {
                    edit({ mode: -1 });
                    choose(run.roles[role]);
                  }
                }}
              >
                <span
                  className={role === "seeker" ? "hs-dot" : "hs-dot runner"}
                />
                {role === "seeker" ? "Seeker" : "Hider"}
              </button>
            ))}
          </div>
          {page !== "Research" && (
            <div className="view-switch">
              <button aria-pressed={!own} onClick={() => limit(false)}>
                <Eye />
                Spectator
              </button>
              <button aria-pressed={own} onClick={() => limit(true)}>
                <ScanEye />
                {hiding ? "Hider view" : "Seeker view"}
              </button>
            </div>
          )}
        </div>
        <form onSubmit={submit}>
          {page !== "Research" && (
            <select
              aria-label={run.role === "hider" ? "Seeker" : "Hider"}
              value={mode}
              onChange={(e) => edit({ mode: +e.target.value })}
            >
              <option value={-1}>
                {run.role === "hider" ? "Seeded seeker" : "Seeded hider"}
              </option>
              {(run.seekers ?? run.hiders ?? []).map((name, i) => (
                <option value={i} key={name}>
                  {name}
                </option>
              ))}
              {!!run.neural.length && (
                <optgroup label="Trained seekers">
                  {run.neural.map((name, i) => (
                    <option key={name} value={3 + i}>
                      {name} · Final
                    </option>
                  ))}
                </optgroup>
              )}
            </select>
          )}
          <select
            aria-label="Shutter delay"
            value={delay}
            onChange={(e) => edit({ delay: +e.target.value })}
          >
            <option value={2}>Short · 2 ticks</option>
            <option value={10}>Long · 10 ticks</option>
          </select>
          {page !== "Research" && controls}
        </form>
      </div>
      {page !== "Research" && notice(hiding ? "Hider" : "Seeker")}
      {page === "Research" ? (
        <Research key={run.source} run={run} delay={delay} />
      ) : (
        <>
          <div className="hs-tools">
            <span className="hs-dot">Seeker</span>
            <span className="hs-dot runner">Hider</span>
            <label>
              <input
                type="checkbox"
                checked={cones}
                onChange={(e) => show(e.target.checked)}
              />
              {hiding ? (own ? "Hider cone" : "Vision cones") : "Seeker cone"}
            </label>
            {page === "Arena" && (
              <select
                aria-label="Policy history"
                value={forget ? "repeat" : "normal"}
                onChange={(e) => edit({ forget: e.target.value === "repeat" })}
              >
                <option value="normal">8-frame history</option>
                <option value="repeat">Repeat current frame</option>
              </select>
            )}
          </div>
          {page === "Play" ? (
            <Manual
              key={revision}
              config={config}
              run={live}
              own={own}
              cones={cones}
            />
          ) : (
            <Arena
              key={revision}
              run={live}
              config={config}
              checkpoint={{
                value: draft.middle || run.steps / 2,
                options: run.checkpoints,
                select: (middle) => edit({ middle }),
              }}
              own={own}
              cones={cones}
            />
          )}
        </>
      )}
    </>
  );
}
function Arena({
  run,
  config,
  checkpoint,
  own,
  cones,
}: View & { run: Run; config: Config; checkpoint: Checkpoint }) {
  const hiding = run.role === "hider";
  const [matches, load] = useState<Cell[]>([]),
    [error, fail] = useState(""),
    [focus, zoom] = useState<number | null>(null);
  const [time, seek] = useState(0),
    [playing, toggle] = useState(false),
    [speed, pace] = useState(1),
    [restart, again] = useState(0);
  const tick = Math.floor(time),
    frac = time - tick;
  const query = JSON.stringify(config);
  useEffect(() => {
    const c = new AbortController();
    get<Cell[]>("replay?source=" + run.source, c.signal, JSON.parse(query))
      .then((data) => {
        if (!c.signal.aborted) {
          load(data);
          toggle(true);
        }
      })
      .catch((e) => {
        if (!c.signal.aborted) fail(e.message);
      });
    return () => c.abort();
  }, [query, run.source]);
  const prep = matches[0]?.prep.length ?? 0;
  const end =
    prep +
    (focus !== null && matches[focus]
      ? matches[focus].decisions.length
      : Math.max(0, ...matches.map((m) => m.decisions.length)));
  useEffect(() => {
    if (!playing) return;
    const start = performance.now(),
      from = time;
    let id: number;
    function step(now: number) {
      const next = Math.min(
        end,
        from + (Math.max(0, now - start) * run.hz * speed) / 1000,
      );
      seek(next);
      if (next < end) id = requestAnimationFrame(step);
      else toggle(false);
    }
    id = requestAnimationFrame(step);
    return () => cancelAnimationFrame(id);
  }, [playing, end, speed, restart, focus, run.hz]);
  if (!matches.length)
    return (
      <div className="message">
        {error || (hiding ? "Running nine hiders…" : "Running nine seekers…")}
      </div>
    );
  function inspect(index: number) {
    zoom(index);
    seek(0);
    again((v) => v + 1);
    toggle(true);
  }
  function jump(n: number) {
    toggle(false);
    seek(Math.min(end, Math.max(0, n)));
  }
  function save() {
    const a = document.createElement("a");
    a.download = "Hide-" + config.seed + ".json";
    a.href = URL.createObjectURL(
      new Blob(
        [
          JSON.stringify({
            game: run.game,
            view: { own, cones },
            source: run.source,
            role: run.role,
            seed: run.seed,
            hz: run.hz,
            actions: run.actions,
            config,
            matches,
          }),
        ],
        { type: "application/json" },
      ),
    );
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  const current = (m: Cell) =>
    Math.min(m.decisions.length, Math.max(0, tick - prep));
  const state = (m: Cell) => m.prep[tick] ?? m.frames[current(m)];
  const board = (m: Cell) => {
    const i = current(m),
      next = tick < prep ? (m.prep[tick + 1] ?? m.frames[0]) : m.frames[i + 1];
    return (
      <Board
        frame={state(m)}
        next={next}
        frac={frac}
        own={own}
        cones={cones}
        color={colors[m.kind]}
        trail={tick < prep ? [] : m.frames.slice(Math.max(0, i - 9), i + 1)}
      />
    );
  };
  const kinds = run.kinds.slice(0, 3);
  const m = matches[focus ?? 0],
    f = state(m),
    i = current(m),
    decision = tick >= prep ? m.decisions[i] : null;
  function label(f: Snapshot) {
    return (
      <b
        className={
          f.outcome === (hiding ? 2 : 1)
            ? "tagged"
            : f.outcome
              ? "escaped"
              : sighting(f)
                ? "seen"
                : ""
        }
      >
        {tick < prep ? "Head start" : status(f, own)}
      </b>
    );
  }
  return (
    <>
      <div className="hs-switch">
        <button aria-pressed={focus === null} onClick={() => zoom(null)}>
          <Grid2X2 />
          All
        </button>
        {kinds.map((k, j) => (
          <button
            key={k}
            aria-pressed={focus === 6 + j}
            onClick={() => inspect(6 + j)}
          >
            <i style={{ background: colors[k] }} />
            {k}
            <span> · Final</span>
          </button>
        ))}
        <small>
          {hiding ? "vs " : ""}
          {m.result.opponent} · {config.delay} shutter ticks · 6 tiles / 90°
        </small>
      </div>
      {focus === null ? (
        <div className="hs-grid">
          <small>Training</small>
          {kinds.map((k) => (
            <strong key={k}>
              <i style={{ background: colors[k] }} />
              {k}
            </strong>
          ))}
          {[0, config.middle, run.steps].map((step, r) => (
            <Fragment key={step}>
              <div className="hs-row">
                {r === 1 ? (
                  <label>
                    Checkpoint
                    <select
                      aria-label="Middle checkpoint"
                      disabled={hosted}
                      value={checkpoint.value}
                      onChange={(e) => checkpoint.select(+e.target.value)}
                    >
                      {checkpoint.options.slice(1, -1).map((n) => (
                        <option key={n} value={n}>
                          {short(n)}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : (
                  <b>{badges[r]}</b>
                )}
                <small>{short(step)} steps</small>
              </div>
              {matches.slice(r * 3, r * 3 + 3).map((m, j) => (
                <button
                  key={m.kind}
                  className="hs-tile"
                  aria-label={badges[r] + " " + m.kind + " details"}
                  onClick={() => inspect(3 * r + j)}
                >
                  {board(m)}
                  <div>
                    <Expand />
                    {label(state(m))}
                    <time>{stamp(current(m), run.hz)}</time>
                    {hiding ? (
                      <small>{sound(state(m)) ? "Footsteps" : "Quiet"}</small>
                    ) : !own && state(m).evading && !state(m).outcome ? (
                      <small className="escaped">Hider evading</small>
                    ) : (
                      <small>{state(m).returns} reacquired</small>
                    )}
                  </div>
                </button>
              ))}
            </Fragment>
          ))}
        </div>
      ) : (
        <section className="hs-detail">
          <div>{board(m)}</div>
          <aside>
            <button className="back" onClick={() => zoom(null)}>
              <ChevronLeft />
              {hiding ? "All hiders" : "All seekers"}
            </button>
            <h2 style={{ color: colors[m.kind] }}>
              {m.kind} · {short(m.step)}
            </h2>
            <div className="hs-state">
              {label(f)}
              <time>{stamp(i, run.hz)}</time>
            </div>
            <p>
              {hiding ? (
                sound(f) ? (
                  "Footsteps nearby"
                ) : (
                  "No footsteps"
                )
              ) : !own && f.evading && !f.outcome ? (
                <span className="escaped">Hider evading</span>
              ) : (
                `${f.returns} reacquisitions`
              )}{" "}
              · {run.limit - i} moves left
            </p>
            {decision ? (
              <>
                <NextMove
                  actions={run.actions}
                  decision={decision}
                  color={colors[m.kind]}
                />
                <p>
                  Value {decision.value.toFixed(2)} ·{" "}
                  {sighting(f) ? "Opponent visible" : "Coordinates masked"}
                </p>
                <h3>{hiding ? "Hider" : "Seeker"} sightings</h3>
                <div className="hs-memory">
                  {Array.from({ length: 8 }, (_, n) => {
                    const visible = sighting(
                      m.frames[config.forget ? i : Math.max(0, i - 7 + n)],
                    );
                    return (
                      <span key={n} className={visible ? "active" : ""}>
                        {visible ? "●" : "–"}
                      </span>
                    );
                  })}
                </div>
                <p>Oldest → latest · A dot means the opponent was visible.</p>
              </>
            ) : (
              <p>
                {tick < prep
                  ? "The hider has a head start. Decisions begin when the chase starts."
                  : "Round over. Step back to inspect the last decision."}
              </p>
            )}
          </aside>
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
            if (tick === end) seek(0);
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
          aria-label="Timeline"
          min={0}
          max={end}
          value={tick}
          onChange={(e) => jump(+e.target.value)}
        />
        <span className="frame">
          <Clock3 />
          {stamp(Math.max(0, tick - prep), run.hz)} /{" "}
          {stamp(end - prep, run.hz)}
        </span>
        <select
          aria-label="Speed"
          value={speed}
          onChange={(e) => pace(+e.target.value)}
        >
          {[0.25, 0.5, 1, 2, 4].map((v) => (
            <option key={v} value={v}>
              {v}×
            </option>
          ))}
        </select>
        <button aria-label="Export replay" onClick={save}>
          <Download />
        </button>
      </footer>
      <p>
        {hiding ? (
          <>
            The orange model must avoid a tag for {run.limit} moves.{" "}
            {config.neural
              ? "The blue seeker runs its own final checkpoint."
              : "Scout, Tracker and Hunter get a position update every 10, 6 and 3 ticks respectively."}{" "}
            In Hider view the blue arc indicates nearby footsteps.
          </>
        ) : (
          <>
            Each tick is one decision. The seeker has {run.limit} moves to tag
            the hider. The orange ring marks a hider reacting to nearby
            footsteps.
          </>
        )}{" "}
        Select a panel to inspect the last eight observations.
      </p>
    </>
  );
}
function Research({ run, delay }: { run: Run; delay: number }) {
  const [step, set] = useState(run.steps);
  const rows = run.summary.filter(
    (r) => r.delay === delay && (r.step === step || r.step === -1),
  );
  const url = (name: string) =>
    fileUrl(
      run.source,
      name,
      "/api/hide/download/" + name + "?source=" + run.source,
    );
  const hiding = run.role === "hider";
  const wins = (r: Score) => (hiding ? r.n - r.captures : r.captures);
  const pct = (r: Score) => Math.round((wins(r) * 1000) / r.n) / 10 + "%";
  return (
    <section className="research">
      <div className="line">
        <h2>{hiding ? "Who escapes the seeker?" : "Who finds the hider?"}</h2>
        <select
          aria-label="Evaluated checkpoint"
          value={step}
          onChange={(e) => set(+e.target.value)}
        >
          {[0, run.steps / 2, run.steps].map((n) => (
            <option key={n} value={n}>
              {short(n)} decisions
            </option>
          ))}
        </select>
      </div>
      <p>
        {run.n} matched maps per row · {delay} shutter ticks · {run.hardware} ·
        Training seed {run.seed} ·{" "}
        {run.source.endsWith("-demo") ? "Pilot" : "Full run"}
      </p>
      <div className="hs-scroll">
        <table>
          <thead>
            <tr>
              {[
                hiding ? "Hider" : "Seeker",
                hiding ? "Escaped" : "Tagged",
                hiding ? "Escape rate" : "Capture",
                hiding ? "Mean survival" : "Mean tag time",
                hiding ? "Time hidden" : "Reacquisition",
                "Mean return",
                "Repeated frame",
              ].map((x) => (
                <th key={x}>{x}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows
              .filter((r) => !r.reset)
              .map((r) => {
                const control = rows.find((v) => v.kind === r.kind && v.reset);
                return (
                  <tr key={r.kind}>
                    <td style={{ color: colors[r.kind] }}>{r.kind}</td>
                    <td>
                      {wins(r)} / {r.n}
                    </td>
                    <td>{pct(r)}</td>
                    <td>
                      {hiding
                        ? stamp(r.mean_ticks, run.hz)
                        : r.tag_ticks !== null
                          ? stamp(r.tag_ticks, run.hz)
                          : "—"}
                    </td>
                    <td>
                      {hiding
                        ? r.hidden_pct?.toFixed(1) + "%"
                        : r.reacquire_ticks !== null
                          ? stamp(r.reacquire_ticks, run.hz)
                          : "—"}
                    </td>
                    <td>{r.mean_reward.toFixed(2)}</td>
                    <td>{control ? pct(control) : "—"}</td>
                  </tr>
                );
              })}
          </tbody>
        </table>
      </div>
      <p>
        {hiding
          ? "Escaping requires surviving all 96 moves. Time hidden is the fraction of played ticks outside the seeker’s sight. This test uses seeded scripted seekers."
          : "Tag time includes successful rounds only. Reacquisition averages completed gaps in sight."}{" "}
        At the final checkpoint, the last column replaces all eight frames with
        the current one on the same maps. The MLP only sees one frame in both
        tests.
      </p>
      {step === run.steps && run.probe.length > 0 && (
        <>
          <div className="line">
            <h3>What did the first glimpse change?</h3>
            <a href={url("report")}>
              <Download />
              Report
            </a>
          </div>
          <p>
            100 fresh maps · Seeds 480000–480099. We hide the first sighting and
            keep all later observations. Extra moves include timeouts. The
            interval shows uncertainty across maps for one training seed.
          </p>
          <div className="hs-scroll">
            <table>
              <thead>
                <tr>
                  {[
                    "Seeker",
                    "Normal",
                    "Opening hidden",
                    "Extra moves",
                    "95% interval",
                    "Repeated frame",
                  ].map((x) => (
                    <th key={x}>{x}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {run.probe
                  .filter((r) => r.delay === delay)
                  .map((r) => (
                    <tr key={r.kind}>
                      <td style={{ color: colors[r.kind] }}>{r.kind}</td>
                      <td>
                        {wins(r)} / {r.n}
                      </td>
                      <td>
                        {r.masked} / {r.n}
                      </td>
                      <td>{r.extra.toFixed(2)}</td>
                      <td>
                        {r.lo.toFixed(2)} to {r.hi.toFixed(2)}
                      </td>
                      <td>
                        {r.repeated} / {r.n}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
          <p>
            Ten ticks exceed the eight-frame window. A model can move toward the
            right room before the cue disappears, or find the hider again later.
          </p>
          <div className="downloads">
            <a href={url("fresh")}>
              <Download />
              Fresh matches CSV
            </a>
            <a href={url("history")}>
              <Download />
              History chart PDF
            </a>
          </div>
        </>
      )}
      {hiding && step === run.steps && !!run.duels.length && (
        <>
          <div className="line">
            <h3>Escape rate against trained seekers</h3>
            <a href={url("matches")}>
              <Download />
              Matches CSV
            </a>
          </div>
          <p>
            Final checkpoints face each other on 100 fresh maps per pairing. The
            sequence models use eight observations and the MLP sees only the
            current frame. The seekers learned against scripted hiders. Random
            and Wait show how often an untrained hider can evade them.
          </p>
          <div className="hs-scroll">
            <table>
              <thead>
                <tr>
                  <th>Hider</th>
                  {run.neural.map((k) => (
                    <th key={k}>vs {k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...run.kinds, "Random", "Wait"].map((k) => (
                  <tr key={k}>
                    <td style={{ color: colors[k] }}>{k}</td>
                    {run.neural.map((op) => {
                      const row = run.duels.find(
                        (d) =>
                          d.kind === k && d.seeker === op && d.delay === delay,
                      );
                      return <td key={op}>{row ? pct(row) : "—"}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      <h3>
        {hiding
          ? "Final escape rate by scripted seeker"
          : "Final capture rate by hider"}
      </h3>
      <div className="hs-scroll">
        <table>
          <thead>
            <tr>
              <th>{hiding ? "Hider" : "Seeker"}</th>
              {(run.seekers ?? run.hiders ?? []).map((op) => (
                <th key={op}>{op}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {run.kinds.map((k) => (
              <tr key={k}>
                <td style={{ color: colors[k] }}>{k}</td>
                {(run.seekers ?? run.hiders ?? []).map((op) => {
                  const r = run.profiles.find(
                    (r) =>
                      r.delay === delay && r.kind === k && r.opponent === op,
                  );
                  return (
                    <td key={op}>
                      {r ? pct(r) + " (" + wins(r) + "/" + r.n + ")" : "—"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <img
        src={url("plot")}
        alt="Validation success by training step for short and long shutter delays"
      />
      <div className="downloads">
        {["archive", "summary", "episodes", "opponents", "pdf"].map((x) => (
          <a key={x} href={url(x)}>
            <Download />
            {x === "archive"
              ? hosted
                ? "Training files"
                : "Training ZIP"
              : x === "pdf"
                ? "Learning curves PDF"
                : x + " CSV"}
          </a>
        ))}
      </div>
    </section>
  );
}
function Manual({
  run,
  config,
  own,
  cones,
}: View & { run: Run; config: Config }) {
  const [frames, update] = useState<Snapshot[]>([]),
    [round, reset] = useState(0),
    [error, fail] = useState("");
  const send = useRef<(a: number) => void>(() => {});
  const query = JSON.stringify(config);
  useEffect(() => {
    const ws = new WebSocket(
      (location.protocol === "https:" ? "wss://" : "ws://") +
        location.host +
        "/api/hide/play",
    );
    let ready = false,
      done = false,
      closed = false;
    update([]);
    fail("");
    ws.onopen = () => ws.send(query);
    ws.onmessage = (e) => {
      if (closed) return;
      const frame = JSON.parse(e.data).frame;
      update((old) => [...old, frame]);
      done = !!frame.outcome;
      ready = !done;
    };
    ws.onclose = () => {
      if (!closed && !done) fail("Connection lost. Restart to reconnect.");
    };
    send.current = (a) => {
      if (ready && ws.readyState === 1) {
        ready = false;
        ws.send(JSON.stringify(a));
      }
    };
    const key = (e: KeyboardEvent) => {
      if (["INPUT", "SELECT"].includes((e.target as HTMLElement)?.tagName))
        return;
      const action = [
        "ArrowRight",
        "ArrowDown",
        "ArrowLeft",
        "ArrowUp",
        "KeyQ",
        "KeyE",
        "Space",
      ].indexOf(e.code);
      if (action >= 0) {
        e.preventDefault();
        send.current(action);
      }
    };
    window.addEventListener("keydown", key);
    return () => {
      closed = true;
      ws.close();
      window.removeEventListener("keydown", key);
    };
  }, [query, round]);
  const f = frames.at(-1);
  return (
    <section className="hs-detail">
      <div>
        {f && (
          <Board
            frame={f}
            own={own}
            cones={cones}
            color={colors.You}
            trail={frames.slice(-10)}
          />
        )}
      </div>
      <aside>
        <h2>You · {run.role === "hider" ? "Hider" : "Seeker"}</h2>
        {f && (
          <div className="hs-state">
            <b>{status(f, own)}</b>
            <time>
              {frames.length - 1} / {run.limit} moves
            </time>
          </div>
        )}
        <p>
          Play one move at a time. Use the arrows to move, Q and E to turn or
          Space to wait.{" "}
          {run.role === "hider"
            ? "Stay out of sight and survive 96 moves. In Hider view, the blue arc points toward nearby footsteps."
            : "Face the hider from the next tile to tag. Try Seeker view to hide the opponent outside your 90° cone. You can see up to six tiles ahead."}
        </p>
        <div className="hs-pad">
          {run.actions.map((name, i) => (
            <button
              key={name}
              disabled={!f || !!f.outcome}
              onClick={() => send.current(i)}
            >
              {["→", "↓", "←", "↑", "↶", "↷", "·"][i]} {name}
            </button>
          ))}
        </div>
        {error && <p>{error}</p>}
        <button onClick={() => reset((v) => v + 1)}>
          <RotateCcw />
          Restart
        </button>
      </aside>
    </section>
  );
}
