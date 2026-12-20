export type Move = { action: number; probs: number[] };

type Props = {
  actions: string[];
  decision: Move;
  color: string;
};

const percent = (p: number) => (p * 100).toFixed(1) + "%";

export function MoveSummary({ actions, decision, color }: Props) {
  const { action, probs } = decision;
  return (
    <span className="move-summary">
      <span>Next move · </span>
      <b style={{ color }}>{actions[action]}</b>
      {percent(probs[action])}
    </span>
  );
}

export function NextMove({
  actions,
  decision,
  color,
  allowed,
}: Props & { allowed?: number[] }) {
  return (
    <div className="next-move">
      <h3>
        Next move · <span style={{ color }}>{actions[decision.action]}</span>
      </h3>
      {actions.map((name, index) => {
        if (allowed && !allowed.includes(index)) return null;
        const p = decision.probs[index];
        return (
          <div
            className="prob"
            key={name}
            style={{ color: index === decision.action ? color : undefined }}
          >
            {name}
            <span>
              <i style={{ background: color, width: p * 100 + "%" }} />
            </span>
            <data value={p}>{percent(p)}</data>
          </div>
        );
      })}
    </div>
  );
}
