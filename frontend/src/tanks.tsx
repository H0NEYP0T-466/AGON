import { apiFetch, hosted, fileUrl } from "./pages";
import { useSetup, type Checkpoint } from "./setup";
import { MoveSummary, NextMove, type Move } from "./NextMove";
import { Fragment, useEffect, useRef, useState } from "react";
import {
  Grid2X2,
  Swords,
  Gamepad2,
  ChartNoAxesCombined,
  Play,
  Pause,
  RotateCcw,
  StepBack,
  StepForward,
  Expand,
  Download,
  ChevronLeft,
  Crosshair,
  Shield,
  ArrowLeftRight,
} from "lucide-react";
import { GameBrand } from "./games";
import { Field, type Frame } from "./battlefield";
import { colors } from "./track";
import "./tanks.css";

type Decision = Move & {
  opponent?: Move;
  point: number[];
  aim: number;
  obs: number[];
  value: number;
};
type Match = {
  dodges: number[];
  kind: string;
  step: number;
  walls: number[][];
  frames: Frame[];
  decisions: Decision[];
};
type Score = {
  closest: number;
  close_wins: number;
  direct_wins: number;
  n: number;
  wins: number;
  draws: number;
  losses: number;
  ticks: number;
  shots: number;
  hits: number;
  reward: number;
};
type Run = {
  survival: Run["summary"];
  survival_hardware: string;
  targeting: (Score & {
    hard: number;
    model: string;
    target: string;
    approached: number;
  })[];
  source: string;
  seed: number;
  kinds: string[];
  actions: string[];
  steps: number;
  checkpoints: number[];
  limit: number;
  n: number;
  hardware: string;
  game: string;
  choices: Record<string, number>;
  summary: (Score & {
    step: number;
    kind: string;
    hard: number;
    battle: number;
    reset: number;
  })[];
  duels: (Score & { left: string; right: string })[];
};
type Config = {
  seconds: number;
  shots: number;
  specialist: boolean;
  no_lead?: boolean;
  stationary: boolean;
  seed: number;
  hard: boolean;
  battle: boolean;
  middle: number;
  left: string;
  right: string;
};
const HZ = 15;
const rangeToTarget = (frame: Frame) =>
  Math.hypot(
    frame.actors[0][0] - frame.actors[1][0],
    frame.actors[0][1] - frame.actors[1][1],
  );
const gunOffset = (f: Frame) => {
  const diff = f.guns[0] - f.actors[0][2];
  return Math.round(
    (Math.atan2(Math.sin(diff), Math.cos(diff)) * 180) / Math.PI,
  );
};
const time = (i: number) => (i / HZ).toFixed(2) + "s";
const steps = (n: number) =>
  n >= 1e6 ? n / 1e6 + "M" : n ? n / 1000 + "k" : "0";
const state = (f: Frame, battle: boolean) =>
  ["Active", battle ? "Won" : "Survived", "Hit", "Draw"][f.outcome];
const percent = (n: number, total: number) =>
  total ? ((n * 100) / total).toFixed(1) + "%" : "—";
const tabs = ["Arena", "Duels", "Play", "Research"];
const icons = [Grid2X2, Swords, Gamepad2, ChartNoAxesCombined];
async function request<T>(
  path: string,
  signal: AbortSignal,
  body?: Config,
): Promise<T> {
  const res = await apiFetch("/api/tank/" + path, {
    signal,
    ...(body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {}),
  });
  if (!res.ok)
    throw Error(
      (await res.json().catch(() => null))?.detail ||
        "Unable to load Tank Arena.",
    );
  return res.json();
}
function save(run: Run, config: Config, cells: Match[]) {
  const a = document.createElement("a");
  a.download = "Tank-" + run.source + "-" + config.seed + ".json";
  a.href = URL.createObjectURL(
    new Blob(
      [
        JSON.stringify({
          game: run.game,
          trainingSeed: run.seed,
          hz: HZ,
          actions: run.actions,
          config,
          cells,
        }),
      ],
      { type: "application/json" },
    ),
  );
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

const initial = {
  seed: "466",
  hard: false,
  battle: true,
  seconds: 12,
  shots: 0,
  specialist: true,
  stationary: false,
  middle: 0,
  left: "RNN",
  right: "LSTM",
  noLead: false,
  opponent: "",
};
type Settings = typeof initial;
function scenario(settings: Settings, run: Run, page: string): Config {
  const duel = page === "Duels",
    battle = duel || settings.battle;
  return {
    specialist:
      !battle &&
      page !== "Play" &&
      run.survival.length > 0 &&
      settings.specialist,
    seconds: battle ? 12 : settings.seconds,
    shots: battle ? 0 : settings.shots,
    seed: +settings.seed,
    stationary: page === "Arena" && settings.stationary,
    battle,
    hard: !duel && settings.hard,
    middle: settings.middle || run.steps / 2,
    left: duel ? settings.left : "",
    right: duel ? settings.right : "",
    no_lead: battle && settings.noLead,
  };
}
export function TankApp() {
  const [page, open] = useState("Arena");
  const setup = useSetup<Run, Settings>("/api/tank/run", initial);
  const { run, live, source, choose, error } = setup;
  return (
    <>
      <header>
        <div>
          <GameBrand tank />
          <nav>
            {tabs.map((tab, i) => {
              if (hosted && tab === "Play") return null;
              const Icon = icons[i];
              return (
                <button
                  key={tab}
                  aria-pressed={page === tab}
                  onClick={() => open(tab)}
                >
                  <Icon />
                  {tab}
                </button>
              );
            })}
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
                {Object.entries(run.choices).map(([key, n]) => (
                  <option key={key} value={key}>
                    {key === "tank" ? "Kaggle" : "Local pilot"} · {steps(n)}
                  </option>
                ))}
              </select>{" "}
              Training seed {run.seed}
            </div>
          )}
        </div>
      </header>
      <main className="tanks">
        {run && live ? (
          <Lab run={run} live={live} page={page} setup={setup} />
        ) : (
          <div className="message">{error || "Loading Tank Arena…"}</div>
        )}
      </main>
    </>
  );
}

function Lab({
  run,
  live,
  page,
  setup,
}: {
  run: Run;
  live: Run;
  page: string;
  setup: ReturnType<typeof useSetup<Run, Settings>>;
}) {
  const { draft, active, edit, submit, revision, notice, controls } = setup;
  const { seconds, shots, hard, left, right, stationary } = draft;
  const duel = page === "Duels",
    battle = duel || draft.battle;
  const canSpecialize = !battle && page !== "Play" && run.survival.length > 0;
  const config = scenario(active, live, page);
  const swap = () => edit({ left: right, right: left });
  function pick(val: string, l: boolean) {
    if (val === (l ? right : left)) swap();
    else edit(l ? { left: val } : { right: val });
  }
  const models = run.kinds.slice(0, 3).map((k) => <option key={k}>{k}</option>);
  return (
    <>
      <div className="intro">
        <div className="title">
          <h1>Tank Arena</h1>
          {duel ? (
            <span>/ Final models</span>
          ) : (
            <div className="view-switch">
              <button
                aria-pressed={battle}
                onClick={() => edit({ battle: true })}
              >
                <Crosshair />
                Battle
              </button>
              <button
                aria-pressed={!battle}
                onClick={() => edit({ battle: false })}
              >
                <Shield />
                Survival
              </button>
            </div>
          )}
        </div>
        <form onSubmit={submit}>
          {canSpecialize && (
            <select
              aria-label="Survival policy"
              value={draft.specialist ? "specialist" : "mixed"}
              onChange={(e) =>
                edit({ specialist: e.target.value === "specialist" })
              }
            >
              <option value="specialist">Shell predictor</option>
              <option value="mixed">Original PPO</option>
            </select>
          )}
          {page === "Arena" && (
            <select
              aria-label="Opponent movement"
              value={stationary ? "fixed" : "moving"}
              onChange={(e) => edit({ stationary: e.target.value === "fixed" })}
            >
              <option value="moving">Moving tank</option>
              <option value="fixed">Stationary tank</option>
            </select>
          )}
          {duel ? (
            <>
              <select
                aria-label="Left model"
                value={left}
                onChange={(e) => pick(e.target.value, true)}
              >
                {models}
              </select>
              <button type="button" aria-label="Swap sides" onClick={swap}>
                <ArrowLeftRight />
              </button>
              <select
                aria-label="Right model"
                value={right}
                onChange={(e) => pick(e.target.value, false)}
              >
                {models}
              </select>
            </>
          ) : (
            <select
              aria-label="Difficulty"
              value={hard ? "Hard" : "Standard"}
              onChange={(e) => edit({ hard: e.target.value === "Hard" })}
            >
              <option>Standard</option>
              <option>Hard</option>
            </select>
          )}
          {page === "Play" && battle && (
            <select
              aria-label="Opponent"
              value={draft.opponent}
              onChange={(e) => edit({ opponent: e.target.value })}
            >
              <option value="">Moving tank</option>
              <option value="fixed">Stationary tank</option>
              {run.kinds.slice(0, 3).map((k) => (
                <option key={k} value={k}>
                  {k} · Final
                </option>
              ))}
            </select>
          )}
          {page !== "Research" && controls}
        </form>
      </div>
      {!hosted && !battle && page !== "Research" && (
        <div className="survival-controls">
          <label>
            Round time
            <select
              value={seconds}
              onChange={(e) => edit({ seconds: +e.target.value })}
            >
              {[12, 24, 36, 48, 60].map((n) => (
                <option key={n} value={n}>
                  {n} seconds
                </option>
              ))}
            </select>
          </label>
          <label>
            Enemy fire
            <select
              value={shots}
              onChange={(e) => edit({ shots: +e.target.value })}
            >
              <option value={0}>Default</option>
              {[14, 16, 18, 20, 22, 24, 26, 28, 30].map((n) => (
                <option key={n} value={n}>
                  {n} shots / 12s
                </option>
              ))}
            </select>
          </label>
          <span>
            {shots
              ? (shots * seconds) / 12 + " shots in a full round"
              : "Firing rate varies by seed and difficulty"}
          </span>
        </div>
      )}
      {page !== "Research" &&
        notice(duel ? "Duel" : config.battle ? "Battle" : "Survival")}
      {page === "Research" ? (
        <Research
          key={run.source}
          run={run}
          hard={hard}
          battle={battle}
          specialist={canSpecialize && draft.specialist}
        />
      ) : page === "Play" ? (
        <Manual
          key={revision}
          config={config}
          run={live}
          opponent={config.battle ? active.opponent : ""}
        />
      ) : (
        <Replay
          key={page + revision}
          config={config}
          run={live}
          checkpoint={{
            value: draft.middle || run.steps / 2,
            options: run.checkpoints,
            select: (middle) => edit({ middle }),
          }}
          targeting={
            battle ? (
              <select
                aria-label="Targeting"
                value={draft.noLead ? "current" : "lead"}
                onChange={(e) => edit({ noLead: e.target.value === "current" })}
              >
                <option value="lead">Predict movement</option>
                <option value="current">Aim at current position</option>
              </select>
            ) : null
          }
        />
      )}
    </>
  );
}

function Replay({
  run,
  config,
  checkpoint,
  targeting,
}: {
  run: Run;
  config: Config;
  checkpoint: Checkpoint;
  targeting: React.ReactNode;
}) {
  const [cells, loaded] = useState<Match[]>([]),
    [error, fail] = useState(""),
    [focus, zoom] = useState<number | null>(config.left ? 0 : null);
  const [tick, seek] = useState(0),
    [playing, toggle] = useState(false),
    [speed, pace] = useState(1);
  const [overlay, display] = useState(true);
  const noLead = config.no_lead;
  const [sensors, show] = useState(false);
  const [history, trail] = useState(false);
  const limit =
    focus !== null && cells[focus]
      ? cells[focus].decisions.length
      : Math.max(0, ...cells.map((c) => c.decisions.length));
  const [playback, restart] = useState(0);
  const inspect = (index: number) => {
    zoom(index);
    seek(0);
    toggle(true);
    // Restart the clock even for two matches with the same duration.
    restart((id) => id + 1);
  };
  const [showOpponent, setShowOpponent] = useState(false);
  const duel = !!config.left;
  const { battle, right } = config;
  const query = JSON.stringify(config);
  useEffect(() => {
    const c = new AbortController();
    loaded([]);
    toggle(false);
    seek(0);
    fail("");
    request<Match[]>("replay?source=" + run.source, c.signal, JSON.parse(query))
      .then((rows) => {
        loaded(rows);
        toggle(true);
      })
      .catch((e) => {
        if (!c.signal.aborted) fail(e.message);
      });
    return () => c.abort();
  }, [run.source, query]);
  useEffect(() => {
    if (!playing) return;
    const start = performance.now();
    const at = tick;
    const timer = setInterval(() => {
      const t = Math.min(
        limit,
        at + Math.floor(((performance.now() - start) * HZ * speed) / 1000),
      );
      seek(t);
      if (t >= limit) toggle(false);
    }, 16);
    return () => clearInterval(timer);
  }, [playing, speed, limit, playback]);
  if (!cells.length)
    return <div className="message">{error || "Running policies…"}</div>;
  const jump = (n: number) => {
    toggle(false);
    seek(Math.min(limit, Math.max(0, n)));
  };
  const cell = cells[focus ?? 0],
    i = Math.min(tick, cell.decisions.length),
    f = cell.frames[i],
    d = cell.decisions[i];
  const opponent = showOpponent && d?.opponent;
  const field = (m: Match, index: number) => (
    <Field
      walls={m.walls}
      frame={m.frames[index]}
      prev={m.frames[index - 1]}
      point={overlay && battle ? m.decisions[index]?.point : undefined}
      trail={
        overlay
          ? m.frames.slice(
              Math.max(0, index - (focus === null ? 17 : 60)),
              index + 1,
            )
          : undefined
      }
      left={m.kind}
      right={right}
      past={
        history && focus !== null && m.decisions[index]
          ? m.decisions.slice(Math.max(0, index - 7), index).map((a) => a.obs)
          : undefined
      }
      rays={
        sensors && focus !== null
          ? m.decisions[index]?.obs.slice(9, 17)
          : undefined
      }
    />
  );
  const kinds = run.kinds.slice(0, 3);
  return (
    <>
      <div className="target-controls">
        {!duel && (
          <div className="model-switch">
            <button aria-pressed={focus === null} onClick={() => zoom(null)}>
              <Grid2X2 />
              All
            </button>
            {kinds.map((kind, n) => (
              <button
                key={kind}
                aria-pressed={focus === 6 + n}
                onClick={() => inspect(6 + n)}
              >
                <i style={{ background: colors[kind] }} />
                {kind}
                <span> · Final</span>
              </button>
            ))}
          </div>
        )}
        <label>
          <input
            type="checkbox"
            checked={overlay}
            onChange={(e) => display(e.target.checked)}
          />
          {battle ? "Show aim & paths" : "Show paths"}
        </label>
        {targeting}
      </div>
      {config.specialist && (
        <p>
          Survival · Each network estimates shell motion from eight frames. A
          shared controller picks a safe move. Checkpoints count training
          examples.
        </p>
      )}
      {focus === null ? (
        <div className="grid tank-grid">
          <div className="axis">
            {config.specialist ? "Examples" : "Training steps"}
          </div>
          {kinds.map((k) => (
            <strong key={k}>
              <i style={{ background: colors[k] }} />
              {k}
            </strong>
          ))}
          {[0, config.middle, run.steps].map((step, row) => (
            <Fragment key={step}>
              <div className="row">
                {row === 1 ? (
                  <label className="checkpoint">
                    Checkpoint
                    <select
                      aria-label="Checkpoint"
                      value={checkpoint.value}
                      onChange={(e) => checkpoint.select(+e.target.value)}
                    >
                      {checkpoint.options.slice(1, -1).map((n) => (
                        <option key={n} value={n}>
                          {steps(n)}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : (
                  <>
                    <b>{row ? "Final" : "Initial"}</b>
                    <small>
                      {steps(step)} {config.specialist ? "examples" : "steps"}
                    </small>
                  </>
                )}
              </div>
              {cells.slice(row * 3, row * 3 + 3).map((m, col) => {
                const n = Math.min(tick, m.decisions.length),
                  frame = m.frames[n];
                return (
                  <button
                    className="tank-tile"
                    key={m.kind}
                    aria-label={"Inspect " + m.kind + " " + steps(step)}
                    onClick={() => inspect(row * 3 + col)}
                  >
                    {field(m, n)}
                    <div className="tank-score">
                      <Expand />
                      <b>{time(n)}</b>
                      <span className={"out" + frame.outcome}>
                        {state(frame, battle)}
                      </span>
                      {battle && (
                        <small className="target-range">
                          {frame.hit_range
                            ? frame.direct
                              ? "Direct hit"
                              : "Ricochet"
                            : Math.round(rangeToTarget(frame)) + " units"}
                        </small>
                      )}
                      <small>
                        {battle
                          ? frame.actors[0][4] + " fired"
                          : frame.actors[1][4] + " enemy shots"}
                      </small>
                      <small className="dodges">
                        {m.dodges.filter((t) => t <= n).length} dodged
                      </small>
                    </div>
                    {m.decisions[n] && (
                      <MoveSummary
                        actions={run.actions}
                        decision={m.decisions[n]}
                        color={colors[m.kind]}
                      />
                    )}
                  </button>
                );
              })}
            </Fragment>
          ))}
        </div>
      ) : (
        <div className="tank-detail">
          <div className="focus-stage">
            {field(cell, i)}
            {battle && (
              <>
                <div className="telemetry">
                  <div>
                    <small>Range</small>
                    {Math.round(rangeToTarget(f))} <span>units</span>
                  </div>
                  <div>
                    <small>Closest</small>
                    {Math.round(f.closest)} <span>units</span>
                  </div>
                  <div>
                    <small>Turret vs hull</small>
                    {gunOffset(f)}°
                  </div>
                  <div>
                    <small>Cannon</small>
                    {f.actors[0][3] ? time(f.actors[0][3]) : "Ready"}
                  </div>
                </div>
                {overlay && (
                  <p>
                    <b className="lead-key">⊕</b>{" "}
                    {noLead ? "Current position" : "Predicted target"} · The
                    dashed line follows the barrel. The trails show the last
                    four seconds of movement.
                  </p>
                )}
              </>
            )}
          </div>
          <aside>
            {!duel && (
              <button className="back" onClick={() => zoom(null)}>
                <ChevronLeft />
                All agents
              </button>
            )}
            <h2 style={{ color: colors[cell.kind] }}>
              {cell.kind} · {steps(cell.step)}
            </h2>
            <h3>
              vs{" "}
              <span style={{ color: colors[right] || "#ff7777" }}>
                {right ||
                  (config.stationary ? "Stationary tank" : "Moving tank")}
              </span>
            </h3>
            <div className="tank-readout">
              <b className={"out" + f.outcome}>
                {duel && (f.outcome === 1 || f.outcome === 2)
                  ? (f.outcome === 1 ? cell.kind : right) + " won"
                  : state(f, battle)}
              </b>
              {time(i)} · {f.bounces} bounces
            </div>
            <p>
              <span title="Enemy shells that crossed a position the tank left since launch.">
                {cell.dodges.filter((t) => t <= i).length} dodged
              </span>{" "}
              · Shots fired &nbsp; {f.actors[0][4]} vs {f.actors[1][4]} &nbsp; ·
              &nbsp; Hits &nbsp; {f.actors[0][5]} vs {f.actors[1][5]}
            </p>
            {battle && f.hit_range > 0 && (
              <h3 className="out1">
                {f.direct ? "Direct hit" : "Ricochet hit"} · fired from{" "}
                {Math.round(f.hit_range)} units
              </h3>
            )}
            {d ? (
              <>
                <label>
                  <input
                    type="checkbox"
                    checked={sensors}
                    onChange={(e) => show(e.target.checked)}
                  />{" "}
                  Show eight clearance rays
                </label>
                <label style={{ display: "block", marginTop: 5 }}>
                  <input
                    type="checkbox"
                    checked={history}
                    onChange={(e) => trail(e.target.checked)}
                  />{" "}
                  Show previous shell positions
                </label>
                {d.opponent && (
                  <div
                    role="group"
                    aria-label="Inspect moves"
                    className="view-switch move-switch"
                  >
                    {[cell.kind, right].map((kind, index) => (
                      <button
                        key={kind}
                        aria-pressed={showOpponent === (index === 1)}
                        onClick={() => setShowOpponent(index === 1)}
                        style={{ color: colors[kind] }}
                      >
                        {kind}
                      </button>
                    ))}
                  </div>
                )}
                <NextMove
                  actions={run.actions}
                  decision={opponent || d}
                  color={colors[opponent ? right : cell.kind]}
                  allowed={config.specialist ? [0, 1, 2, 8, 9] : undefined}
                />
                {config.specialist && (
                  <p>
                    Relative move scores from predicted shell paths and
                    available space.
                  </p>
                )}
                <p>
                  {duel && cell.kind + " · "}
                  {config.specialist ? "Risk if waiting" : "Value"}{" "}
                  {d.value.toFixed(2)} ·{" "}
                  {
                    d.obs.slice(17, 35).filter((x, j) => j % 3 === 2 && x)
                      .length
                  }{" "}
                  shells sensed. The last eight observations give position but
                  omit velocity.
                </p>
              </>
            ) : (
              <p>Round over. Scrub back to inspect this agent’s decisions.</p>
            )}
          </aside>
        </div>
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
            if (tick === limit) seek(0);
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
          max={limit}
          value={tick}
          onChange={(e) => jump(+e.target.value)}
        />
        <span className="frame">
          {time(tick)} / {time(limit)}
        </span>
        <select
          aria-label="Speed"
          value={speed}
          onChange={(e) => pace(+e.target.value)}
        >
          {[0.25, 0.5, 1, 2, 4].map((n) => (
            <option value={n} key={n}>
              {n}×
            </option>
          ))}
        </select>
        <button
          aria-label="Export replay"
          title="Download replay JSON"
          onClick={() => save(run, config, cells)}
        >
          <Download />
        </button>
      </footer>
      {duel ? (
        <Matrix run={run} />
      ) : (
        <p>
          Each model starts on the left.{" "}
          {battle && overlay && (
            <>
              <b className="lead-key">⊕</b>{" "}
              {noLead ? "Current target" : "Predicted target"} · Dashed line
              shows barrel direction.{" "}
            </>
          )}
          {battle
            ? "Dodge orange shells and fire blue shells to destroy the red tank. A timeout is a draw."
            : `Dodge the red tank’s shells for ${config.seconds} seconds. Your cannon is disabled.`}{" "}
          Each dodge counts a shell crossing a position vacated since launch.
          Click a match to inspect the policy.
        </p>
      )}
    </>
  );
}

function Matrix({ run }: { run: Run }) {
  const [paired, both] = useState(true);
  const rightWins = run.duels.reduce((n, r) => n + r.losses, 0);
  const total = run.duels.reduce((n, r) => n + r.n, 0);
  const kinds = run.kinds.slice(0, 3);
  return (
    <section className="research">
      <div className="line">
        <h2>Head-to-head results</h2>
        <div className="view-switch">
          <button aria-pressed={paired} onClick={() => both(true)}>
            Both sides
          </button>
          <button aria-pressed={!paired} onClick={() => both(false)}>
            Left start
          </button>
        </div>
      </div>
      <p>
        Wins / draws / losses for the row model{" "}
        {paired ? "across both starting positions" : "starting on the left"}.
        Each pairing uses the same {run.n} layouts from seed 450000. Final
        checkpoints only.
      </p>
      <p>
        Both tanks start with a ready cannon and equal aiming error. The right
        tank won {rightWins} of {total} games. Use Both sides to give each model
        equal starts on the right.
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>{paired ? "Policy ↓ / Rival →" : "Left ↓ / Right →"}</th>
              {kinds.map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {kinds.map((k) => (
              <tr key={k}>
                <td style={{ color: colors[k] }}>{k}</td>
                {kinds.map((other) => {
                  const r = run.duels.find(
                    (s) => s.left === k && s.right === other,
                  );
                  const swapped = paired
                    ? run.duels.find((s) => s.left === other && s.right === k)
                    : undefined;
                  return (
                    <td key={other}>
                      {r
                        ? [
                            r.wins + (swapped?.losses ?? 0),
                            r.draws + (swapped?.draws ?? 0),
                            r.losses + (swapped?.wins ?? 0),
                          ].join(" / ")
                        : "—"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
function Research({
  run,
  battle,
  hard,
  specialist,
}: {
  run: Run;
  specialist: boolean;
  battle: boolean;
  hard: boolean;
}) {
  const [step, setStep] = useState(run.steps);
  const scores = specialist
    ? [...run.survival, ...run.summary.filter((r) => r.step === -1)]
    : run.summary;
  const data = scores.filter(
    (r) =>
      r.hard === +hard &&
      r.battle === +battle &&
      (r.step === step || r.step === -1),
  );
  const url = (item: string) =>
    fileUrl(
      run.source,
      item,
      "/api/tank/download/" + item + "?source=" + run.source,
    );
  return (
    <section className="research">
      <div className="line">
        <h2>
          {battle
            ? "Battle against the moving tank"
            : "Survival against the moving tank"}
        </h2>
        <select
          aria-label="Evaluated checkpoint"
          value={step}
          onChange={(e) => setStep(+e.target.value)}
        >
          {[0, run.steps / 2, run.steps].map((n) => (
            <option value={n} key={n}>
              {steps(n)} steps
            </option>
          ))}
        </select>
      </div>
      <p>
        {run.n} held-out matches per row · Seeds 410000–{410000 + run.n - 1} ·
        Training seed {run.seed} ·{" "}
        {specialist ? run.survival_hardware : run.hardware}
        {specialist && " · Checkpoints count shell tracks used for training."}
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              {[
                "Policy",
                battle ? "Win rate" : "Survival",
                battle ? "W / D / L" : "Survived / hit",
                "Mean time",
                ...(battle
                  ? [
                      "Closest",
                      "Direct wins",
                      "Close wins",
                      "Shots",
                      "Accuracy",
                    ]
                  : []),
                "Mean reward",
              ].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data
              .filter((r) => !r.reset)
              .map((r) => (
                <tr key={r.kind}>
                  <td style={{ color: colors[r.kind] }}>{r.kind}</td>
                  <td>{percent(r.wins, r.n)}</td>
                  <td>
                    {(battle
                      ? [r.wins, r.draws, r.losses]
                      : [r.wins, r.losses]
                    ).join(" / ")}
                  </td>
                  <td>{time(r.ticks)}</td>
                  {battle && (
                    <>
                      <td>{r.closest.toFixed(1)}</td>
                      <td>{r.direct_wins}</td>
                      <td>{r.close_wins}</td>
                      <td>{r.shots}</td>
                      <td>{percent(r.hits, r.shots)}</td>
                    </>
                  )}
                  <td>{r.reward.toFixed(2)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
      <p>
        Idle waits. Random samples the thirteen commands uniformly. MLP sees
        only the current observation.{" "}
        {battle
          ? "Closest is the mean minimum range in map units. Direct wins require an unbanked hit. Close wins are direct wins fired from 165 units or less. Accuracy is hits per shell fired."
          : "A full round lasts 180 decisions at 15 per second."}
      </p>
      {battle && step === run.steps && run.targeting.length > 0 && (
        <>
          <div className="line">
            <h2>Does leading the target help?</h2>
            <a href={url("targeting")}>
              <Download />
              Targeting CSV
            </a>
          </div>
          <p>
            Same final models, same 100 maps per row on seeds 480000–480099.
            Each model plays once with a forecast and once aiming at the current
            position. Only hits before the first bounce count as direct.
          </p>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Policy</th>
                  <th>Target</th>
                  <th>Within 165 units</th>
                  <th>Accuracy</th>
                  <th>Direct wins</th>
                  <th>Total wins</th>
                </tr>
              </thead>
              <tbody>
                {run.targeting
                  .filter((r) => r.hard === +hard)
                  .map((r) => (
                    <tr key={r.model + r.target}>
                      <td style={{ color: colors[r.model] }}>{r.model}</td>
                      <td>
                        {r.target === "predicted" ? "Predicted" : "Current"}
                      </td>
                      <td>{r.approached}</td>
                      <td>{percent(r.hits, r.shots)}</td>
                      <td>{r.direct_wins}</td>
                      <td>{r.wins}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {step === run.steps && hard ? (
        <>
          <h3>Does history change the result?</h3>
          <p>
            We repeat the latest observation eight times and replay the same
            hard maps. This tests sensitivity to missing history. It cannot
            establish what the agent remembers.
          </p>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Normal</th>
                  <th>Repeated frame</th>
                </tr>
              </thead>
              <tbody>
                {data
                  .filter((r) => r.reset)
                  .map((r) => (
                    <tr key={r.kind}>
                      <td>{r.kind}</td>
                      <td>
                        {percent(
                          data.find((q) => q.kind === r.kind && !q.reset)!.wins,
                          r.n,
                        )}
                      </td>
                      <td>{percent(r.wins, r.n)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <p>Select Hard and the final checkpoint for the history test.</p>
      )}
      <h3>
        {specialist
          ? "Shell prediction and Survival results"
          : "Original PPO scores across both modes and difficulties"}
      </h3>
      <img
        src={url(specialist ? "survival" : "benchmark")}
        alt="Final win and survival rates by architecture and difficulty"
      />
      <div className="downloads">
        {(specialist
          ? [
              "survival-archive",
              "survival-summary",
              "survival-episodes",
              "survival",
            ]
          : [
              "archive",
              "episodes",
              "summary",
              "duels",
              "games",
              "learning",
              "compute",
              "benchmark",
              "history",
            ]
        ).map((item) => (
          <a key={item} href={url(item)}>
            <Download />
            {item.endsWith("archive")
              ? hosted
                ? "Training files"
                : "Training ZIP"
              : item}
          </a>
        ))}
      </div>
    </section>
  );
}

function Manual({
  run,
  config,
  opponent,
}: {
  run: Run;
  config: Config;
  opponent: string;
}) {
  const mouse = useRef<number[] | null>(null);
  const position = useRef<number[]>([]);
  const [round, restart] = useState(0);
  const [arena, setArena] = useState<{ walls: number[][]; frames: Frame[] }>();
  const [error, fail] = useState(""),
    [playing, go] = useState(false);
  const keys = useRef(new Set<string>()),
    active = useRef(false);
  const { seed, battle, hard, seconds, shots } = config;
  function pause(v: boolean) {
    go(v);
    active.current = v;
    if (!v) keys.current.clear();
  }
  function reset() {
    pause(false);
    restart((r) => r + 1);
  }
  useEffect(() => {
    const ws = new WebSocket(
      (location.protocol === "https:" ? "wss" : "ws") +
        "://" +
        location.host +
        "/api/tank/play?source=" +
        run.source,
    );
    let ready = false,
      over = false,
      closed = false;
    setArena(undefined);
    mouse.current = null;
    fail("");
    ws.onopen = () =>
      ws.send(
        JSON.stringify({
          seed,
          battle,
          hard,
          seconds,
          shots,
          right: opponent === "fixed" ? "" : opponent,
          stationary: opponent === "fixed",
        }),
      );
    ws.onmessage = (e) => {
      const { walls, frame } = JSON.parse(e.data);
      position.current = frame.actors[0];
      setArena((prev) =>
        walls
          ? { walls, frames: [frame] }
          : { walls: prev!.walls, frames: [...prev!.frames, frame] },
      );
      over = !!frame.outcome;
      ready = !over;
      if (over) pause(false);
    };
    ws.onclose = () => {
      if (!closed && !over) {
        pause(false);
        fail("Connection lost. Reset to reconnect.");
      }
    };
    const timer = setInterval(() => {
      if (!active.current || !ready || ws.readyState !== 1) return;
      const k = keys.current,
        l = k.has("ArrowLeft"),
        r = k.has("ArrowRight"),
        up = k.has("ArrowUp");
      const firing = battle && k.has("Space");
      const a = k.has("KeyA")
        ? firing
          ? 10
          : 8
        : k.has("KeyD")
          ? firing
            ? 11
            : 9
          : firing
            ? up
              ? 12
              : 5
            : l
              ? up
                ? 6
                : 3
              : r
                ? up
                  ? 7
                  : 4
                : up
                  ? 1
                  : k.has("ArrowDown")
                    ? 2
                    : 0;
      const point = mouse.current;
      const [x, y] = position.current;
      ws.send(
        JSON.stringify(
          point
            ? { action: a, aim: Math.atan2(point[1] - y, point[0] - x) }
            : a,
        ),
      );
      ready = false;
    }, 1000 / HZ);
    const input = (e: KeyboardEvent) => {
      if (
        !active.current ||
        ![
          "ArrowUp",
          "ArrowDown",
          "ArrowLeft",
          "ArrowRight",
          "Space",
          "KeyA",
          "KeyD",
        ].includes(e.code)
      )
        return;
      e.preventDefault();
      if (e.type === "keydown") keys.current.add(e.code);
      else keys.current.delete(e.code);
    };
    const blur = () => pause(false);
    window.addEventListener("keydown", input);
    window.addEventListener("keyup", input);
    window.addEventListener("blur", blur);
    return () => {
      closed = true;
      clearInterval(timer);
      ws.close();
      window.removeEventListener("keydown", input);
      window.removeEventListener("keyup", input);
      window.removeEventListener("blur", blur);
    };
  }, [seed, battle, hard, seconds, shots, opponent, round, run.source]);
  const f = arena?.frames.at(-1);
  return (
    <div className="tank-detail">
      {f && arena ? (
        <Field
          walls={arena.walls}
          frame={f}
          prev={arena.frames.at(-2)}
          left="You"
          onAim={
            battle
              ? (x, y) => {
                  mouse.current = [x, y];
                }
              : undefined
          }
          point={battle ? (mouse.current ?? undefined) : undefined}
          right={opponent === "fixed" ? "" : opponent}
        />
      ) : (
        <div className="message">{error || "Preparing match…"}</div>
      )}
      <aside>
        <h2 style={{ color: colors.You }}>You · Left tank</h2>
        <h3>
          vs{" "}
          {opponent === "fixed" ? "Stationary tank" : opponent || "Moving tank"}
        </h3>
        <p>
          {battle
            ? "Hit the enemy once. Your shells bounce and can hit you too."
            : `Stay alive for ${seconds} seconds. You cannot fire in Survival.`}{" "}
          {opponent ? "Difficulty affects projectile speed." : ""}
        </p>
        {f && arena && (
          <div className="tank-readout">
            <b className={"out" + f.outcome}>
              {f.outcome ? state(f, battle) : playing ? "Active" : "Paused"}
            </b>
            {time(arena.frames.length - 1)} / {seconds}s
          </div>
        )}
        {f && !battle && <p>Enemy shots fired · {f.actors[1][4]}</p>}
        {f && battle && (
          <p>
            {f.actors[0][4]} {f.actors[0][4] === 1 ? "shot" : "shots"} ·{" "}
            {f.actors[0][3]
              ? "Cooldown " + time(f.actors[0][3])
              : "Cannon ready"}
          </p>
        )}
        <div className="line">
          <button
            disabled={!f || !!f.outcome || !!error}
            onClick={() => pause(!playing)}
          >
            {playing ? "Pause" : "Start"}
          </button>
          <button onClick={reset}>
            <RotateCcw />
            Reset
          </button>
        </div>
        {f && error && <p>{error}</p>}
        <p>
          ↑ ↓ drive · ← → turn · A / D strafe.{" "}
          {battle &&
            "Point at the map to aim the turret. Hold Space to fire, including while moving forward or strafing."}
        </p>
        <div className="tank-pad">
          {[
            "ArrowLeft",
            "ArrowUp",
            "ArrowDown",
            "ArrowRight",
            "KeyA",
            "KeyD",
            ...(battle ? ["Space"] : []),
          ].map((code, i) => (
            <button
              key={code}
              aria-label={code}
              disabled={!playing}
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId);
                keys.current.add(code);
              }}
              onLostPointerCapture={() => keys.current.delete(code)}
            >
              {["←", "↑", "↓", "→", "A", "D", "Fire"][i]}
            </button>
          ))}
        </div>
      </aside>
    </div>
  );
}
