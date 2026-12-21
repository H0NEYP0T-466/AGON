// The hosted build reads recorded scenarios. Normal builds use the local API.
export const hosted = import.meta.env.MODE === "pages";
export const repository = "https://github.com/H0NEYP0T-466/AGON";
const defaults: Record<string, string> = {
  "/api/run": "velocity",
  "/api/tank/run": "tank",
  "/api/hide/run": "hide",
  "/api/vault/run": "vault",
};

export async function apiFetch(path: string, options: RequestInit = {}) {
  if (!hosted) return fetch(path, options);
  const url = new URL(path, location.href);
  const source = url.searchParams.get("source") || defaults[url.pathname];
  const { signal } = options;
  if (!options.body) return fetch(`./data/${source}/run.json`, { signal });

  const config = JSON.parse(String(options.body));
  const challenge = url.pathname === "/api/vault/play";
  const { presses = [], ...fields } = config;
  // Match scripts/pages.py, using only the scenario fields, in sorted order.
  const key = Object.keys(fields)
    .sort()
    .map((k) => fields[k])
    .join("_")
    .toLowerCase();
  const response = await fetch(
    `./data/${challenge ? "vault" : source}/${key}.json`,
    { signal },
  );
  if (!response.ok)
    throw Error("Could not load this recorded scenario. Reload to retry.");
  if (!challenge) return response;
  const { code, pads } = await response.json();
  const hits = presses.map((pad: number, i: number) => pads[pad] === code[i]);
  return Response.json({ code, pads, hits });
}

export function fileUrl(source: string, item: string, local: string) {
  if (!hosted) return local;
  if (item.endsWith("archive")) {
    const folder = item === "survival-archive" ? "survival" : source;
    return repository + "/tree/main/runs/" + folder;
  }
  const charts = [
    "benchmark",
    "trajectories",
    "learning",
    "delay",
    "plot",
    "survival",
  ];
  if (source === "tank") charts.push("history", "compute");
  const ext = charts.includes(item)
    ? "png"
    : item === "pdf" || item === "history"
      ? "pdf"
      : item === "report"
        ? "md"
        : "csv";
  return `./data/${source}/${item}.${ext}`;
}
