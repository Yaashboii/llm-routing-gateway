interface Percentiles {
  p50: number | null;
  p99: number | null;
}
interface Stats {
  requests: number;
  failed: number;
  cached: number;
  callers: number;
  escalation_rate: number | null;
  saved_share: number | null;
  latency_ms: Percentiles;
  overhead_ms: Percentiles;
  small_model: string;
  large_model: string;
  threshold: number;
  signal: string;
  spent_today_usd: number;
  budget_usd: number;
  prices_note: string;
}
interface RequestRow {
  ts: number;
  route: string;
  model: string | null;
  confidence: number | null;
  cached: number;
  status: number;
  cost_usd: number;
  latency_ms: number;
}
interface Result {
  n_test: number;
  escalated: number;
  small_only: number;
  large_only: number;
  routed: number;
  random: number;
  gain_ci95: [number, number];
  cost_saved: number;
}
interface Evaluation {
  pairs: Record<string, Record<string, { signals?: Record<string, Result> }>>;
}
interface About {
  route: string;
  model: string | null;
  confidence: number | null;
  cached: boolean;
  error: string | null;
  latency_ms: number;
}

const ROUTES: Record<string, string> = {
  small: "Small model",
  escalated: "Escalated",
  small_failed: "Large (small was down)",
  large_failed: "Small (large was down)",
  failed: "Failed",
};
const DATASETS: Record<string, string> = {
  arc: "ARC (multiple choice)",
  mmlu: "MMLU (multiple choice)",
  triviaqa: "TriviaQA (short answers)",
  gsm8k: "GSM8K (math, worked answers)",
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const pct = (x: number | null, digits = 1) => (x === null ? "–" : `${(100 * x).toFixed(digits)}%`);
const ms = (x: number | null) =>
  x === null ? "–" : x < 1000 ? `${x.toFixed(x < 10 ? 1 : 0)} ms` : `${(x / 1000).toFixed(1)} s`;

let key = sessionStorage.getItem("key") ?? "";

function api(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = { "Content-Type": "application/json", Authorization: `Bearer ${key}` };
  return fetch(path, { ...init, headers });
}

/** Build a table from plain text cells. textContent keeps server data from becoming HTML. */
function fillTable(table: HTMLElement, head: string[], rows: (string | Node)[][]): void {
  const line = (cells: (string | Node)[], tag: "th" | "td") => {
    const tr = document.createElement("tr");
    for (const cell of cells) {
      const el = document.createElement(tag);
      el.append(cell);
      tr.append(el);
    }
    return tr;
  };
  table.replaceChildren(line(head, "th"), ...rows.map((r) => line(r, "td")));
}

function routeCell(row: RequestRow): Node {
  const cell = document.createDocumentFragment();
  const dot = document.createElement("span");
  dot.className = `dot ${row.route}`;
  cell.append(dot, (ROUTES[row.route] ?? row.route) + (row.cached ? ", cached" : ""));
  return cell;
}

async function refresh(): Promise<boolean> {
  const [statsResp, rowsResp] = await Promise.all([api("api/stats"), api("api/requests")]);
  if (!statsResp.ok || !rowsResp.ok) return false;
  const stats = (await statsResp.json()) as Stats;
  const rows = (await rowsResp.json()) as RequestRow[];

  const tiles: [string, string][] = [
    ["Cost saved vs large only", pct(stats.saved_share)],
    ["Escalated", pct(stats.escalation_rate)],
    ["Median response", ms(stats.latency_ms.p50)],
    ["Slowest 1%", ms(stats.latency_ms.p99)],
    ["Gateway processing", ms(stats.overhead_ms.p50)],
    ["Requests", stats.requests.toLocaleString()],
    ["Failed", stats.failed.toLocaleString()],
  ];
  $("tiles").replaceChildren(
    ...tiles.map(([label, value]) => {
      const tile = document.createElement("div");
      tile.className = "tile";
      const number = document.createElement("b");
      number.textContent = value;
      tile.append(label, number);
      return tile;
    }),
  );
  $("notes").textContent =
    `Small: ${stats.small_model}. Large: ${stats.large_model}. Escalates when ${stats.signal} token ` +
    `probability is below ${stats.threshold}. Spent today: $${stats.spent_today_usd.toFixed(4)} of ` +
    `$${stats.budget_usd}. For answers the small model kept, the large model's cost is an estimate ` +
    `from the small model's token counts. Cache hits are not counted as savings. ${stats.prices_note}`;
  fillTable(
    $("requests"),
    ["Route", "Time", "Confidence", "Response", "Cost", "Status"],
    rows.map((r) => [
      routeCell(r),
      new Date(r.ts * 1000).toLocaleString(),
      r.confidence === null ? "–" : r.confidence.toFixed(3),
      ms(r.latency_ms),
      `$${r.cost_usd.toFixed(6)}`,
      String(r.status),
    ]),
  );
  return true;
}

async function connect(): Promise<void> {
  const ok = await refresh().catch(() => false);
  $("try").hidden = $("live").hidden = !ok;
  $("key-status").textContent = ok ? "Connected" : "That key was not accepted";
  if (ok) sessionStorage.setItem("key", key);
}

async function ask(question: string): Promise<void> {
  const answer = $("answer");
  const verdict = $("verdict");
  answer.textContent = "";
  verdict.textContent = "Waiting for the small model's answer to be scored…";
  const body = JSON.stringify({ messages: [{ role: "user", content: question }], stream: true });
  const resp = await api("v1/chat/completions", { method: "POST", body });
  if (!resp.ok || !resp.body) {
    const problem = (await resp.json().catch(() => null)) as { detail?: unknown } | null;
    const detail = problem?.detail;
    verdict.textContent = typeof detail === "string" ? detail : `Error ${resp.status}`;
    return;
  }
  const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += value;
    const events = buffer.split("\n\n");
    buffer = events.pop() ?? "";
    for (const event of events) {
      const data = event.replace(/^data: /, "");
      if (data === "[DONE]") continue;
      const chunk = JSON.parse(data) as {
        choices?: { delta: { content?: string } }[];
        gateway?: About;
        error?: { message: string };
      };
      answer.textContent += chunk.choices?.[0]?.delta.content ?? "";
      if (chunk.error) verdict.textContent = chunk.error.message;
      if (chunk.gateway) {
        const g = chunk.gateway;
        const score = g.confidence === null ? "none" : g.confidence.toFixed(3);
        verdict.textContent =
          `${ROUTES[g.route] ?? g.route}${g.cached ? ", from cache" : ""}. Answered by ${g.model}. ` +
          `Small model's confidence: ${score}. Took ${ms(g.latency_ms)}.` +
          (g.error ? ` Problem: ${g.error}.` : "");
      }
    }
  }
}

async function showEvaluation(): Promise<void> {
  const data = (await (await fetch("results.json")).json()) as Evaluation;
  const rows: string[][] = [];
  let questions = 0;
  for (const [name, entry] of Object.entries(data.pairs["1.5b->7b"] ?? {})) {
    const r = entry.signals?.["mean probability"];
    if (!r) continue;
    questions += r.n_test;
    rows.push([
      DATASETS[name] ?? name,
      pct(r.small_only),
      pct(r.large_only),
      pct(r.escalated),
      pct(r.routed),
      pct(r.random),
      `${(100 * r.gain_ci95[0]).toFixed(1)} to ${(100 * r.gain_ci95[1]).toFixed(1)} pts`,
      pct(r.cost_saved),
    ]);
  }
  if (!rows.length) {
    $("eval-intro").textContent = "The evaluation has not been run yet.";
    return;
  }
  $("eval-intro").textContent =
    `Measured offline on ${questions} test questions with Qwen2.5 1.5B as the small model and 7B as ` +
    "the large one. The threshold was set on separate questions. Routing is only useful if it beats " +
    "escalating the same share of questions at random.";
  fillTable(
    $("results"),
    ["Dataset", "Small alone", "Large alone", "Escalated", "Routed", "Random", "Gain, 95% range", "Cost saved"],
    rows,
  );
  $("eval-note").textContent =
    "A range that includes 0 means the gain could be chance. Costs are measured token counts at list " +
    "prices of comparable hosted models, not money spent.";
}

$("key-form").addEventListener("submit", (e) => {
  e.preventDefault();
  key = $<HTMLInputElement>("key").value.trim();
  void connect();
});
$("ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const button = $<HTMLButtonElement>("ask");
  button.disabled = true;
  ask($<HTMLTextAreaElement>("question").value)
    .catch(() => ($("verdict").textContent = "The connection was lost"))
    .finally(() => {
      button.disabled = false;
      void refresh();
    });
});
void showEvaluation();
if (key) void connect();
