import { apiFetch, hosted } from "./pages";
import { useState, useEffect, type FormEvent } from "react";
import { Play, Shuffle } from "lucide-react";

type RunInfo = { source: string; steps: number };
type Fields = { seed: string; middle: number };
export type Checkpoint = {
  value: number;
  options: number[];
  select: (step: number) => void;
};

// Metadata can change while a replay is playing. Only submit replaces the
// settings and weights used for inference, playback, exports and manual play.
export function useSetup<R extends RunInfo, T extends Fields>(
  path: string,
  initial: T,
) {
  const [draft, setDraft] = useState(initial);
  const [active, setActive] = useState(initial);
  const [run, preview] = useState<R>();
  const [live, setLive] = useState<R>();
  const [source, select] = useState("");
  const [revision, restart] = useState(0);
  const [error, fail] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    async function metadata() {
      try {
        const res = await apiFetch(
          path + "?source=" + encodeURIComponent(source),
          { signal: controller.signal },
        );
        const data = await res.json();
        if (!res.ok) throw Error(data.detail || "Cannot load training run");
        if (!controller.signal.aborted) {
          preview(data);
          setLive((current) => current ?? data);
        }
      } catch (e) {
        if (!controller.signal.aborted) fail(String(e));
      }
    }
    metadata();
    return () => controller.abort();
  }, [source, path]);

  function edit(patch: Partial<T>) {
    setDraft((prev) => ({ ...prev, ...patch }));
  }
  function choose(name: string, middle = 0) {
    fail("");
    select(name);
    setDraft((prev) => ({ ...prev, middle }));
  }
  const loading = !run || (!!source && source !== run.source);
  const pending =
    loading ||
    run?.source !== live?.source ||
    JSON.stringify(active) !== JSON.stringify(draft);
  function submit(e: FormEvent) {
    e.preventDefault();
    if (loading || !run) return;
    setLive(run);
    setActive({ ...draft });
    restart((n) => n + 1);
  }
  function undo() {
    if (!live) return;
    fail("");
    if (source) select(live.source);
    preview(live);
    setDraft(active);
  }
  const notice = (description = "") =>
    pending &&
    live && (
      <div className="setup-notice" role="status">
        <span>
          {error || (loading ? "Loading model options…" : "Changes pending")} ·
          Showing {description && description + " · "}seed {active.seed}
        </span>
        <button type="button" onClick={undo}>
          Discard changes
        </button>
      </div>
    );
  const controls = (
    <>
      {hosted ? (
        <select
          aria-label="Scenario seed"
          value={draft.seed}
          onChange={(e) => {
            const seed = e.target.value;
            setDraft((prev) => ({ ...prev, seed }));
          }}
        >
          <option value="466">Seed 466</option>
          <option value="410048">Seed 410048</option>
        </select>
      ) : (
        <label>
          Seed
          <input
            type="number"
            min={0}
            max={524286}
            required
            value={draft.seed}
            onChange={(e) => {
              const seed = e.target.value;
              setDraft((prev) => ({ ...prev, seed }));
            }}
          />
          <button
            type="button"
            aria-label="Shuffle seed"
            title="Pick a random seed"
            onClick={() => {
              const seed = String(Math.floor(Math.random() * 524287));
              setDraft((prev) => ({ ...prev, seed }));
            }}
          >
            <Shuffle />
          </button>
        </label>
      )}
      <button type="submit" disabled={loading} className="run-game">
        <Play fill="currentColor" />
        Run
      </button>
    </>
  );
  return {
    run,
    live,
    source: source || run?.source,
    error,
    choose,
    draft,
    active,
    edit,
    submit,
    controls,
    notice,
    revision,
  };
}
