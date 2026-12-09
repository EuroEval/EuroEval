// Parses the DataWrapper-style leaderboard CSVs into a typed table model.
//
// The CSVs have unusual conventions:
//   * Row 0 is a "task type" grouping header with HTML <span>/<a> tags.
//   * Row 1 is the real column header row, also containing HTML <a> tags.
//   * Cells may contain HTML anchor tags (rendered as a link in the UI).
//   * Numeric cells use a `display@@sortkey` suffix to provide an explicit
//     sort key (e.g. `1.15@@1.15`, `17.1.0.dev0@@170100`).
//   * Score cells use `60.17 ± 1.40 / 72.92 ± 1.18@@60.17` — two metrics
//     (primary / secondary), each with a confidence interval.

export type CellKind =
  | "model"
  | "number"
  | "icon"
  | "score"
  | "version"
  | "failures"
  | "scored"
  | "text";

export interface ParsedCell {
  /** Raw HTML for display (may contain a single safe <a> tag). */
  html: string;
  /** Plain text representation (for filtering / global search). */
  text: string;
  /** Sort key — numeric when sensible, else the lowercased text. */
  sortKey: number | string;
}

export interface Column {
  key: string;
  title: string;
  titleHtml: string;
  kind: CellKind;
  /** Task-group label shown in a merged header row above the column title.
   *  Empty when the column has no task grouping (e.g. metadata columns). */
  taskTitle: string;
  taskTitleHtml: string;
  /** Distinct values across the rows (when small) — for dropdown filters. */
  distinctValues?: string[];
  /** Numeric min/max — for range filters. */
  min?: number;
  max?: number;
}

export interface Row {
  cells: ParsedCell[];
  /** ISO date used by the performance-over-time visualization. The source
   *  column is kept out of the visible table to avoid adding metadata clutter. */
  releaseDate?: string;
  /** Per-dataset failure counts, keyed by the score column's key. Sourced from
   *  the hidden `<dataset>_failures` companion columns. */
  failures?: Record<string, number>;
  /** Per-dataset total scored-sample counts (num_iterations × split size),
   *  keyed by the score column's key. Sourced from the hidden
   *  `<dataset>_scored` companion columns. Used as the failure-rate
   *  denominator. */
  scored?: Record<string, number>;
  /** Per-dataset EuroEval version that produced the result, keyed by the score
   *  column's key. Sourced from the hidden `<dataset>_version` columns. */
  versions?: Record<string, string>;
}

export interface LeaderboardTable {
  columns: Column[];
  rows: Row[];
}

// --- CSV parsing (RFC 4180) ------------------------------------------------

export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let inQuotes = false;
  let i = 0;

  while (i < text.length) {
    const ch = text[i];

    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i += 2;
          continue;
        }
        inQuotes = false;
        i++;
        continue;
      }
      field += ch;
      i++;
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
      i++;
      continue;
    }
    if (ch === ",") {
      row.push(field);
      field = "";
      i++;
      continue;
    }
    if (ch === "\r") {
      i++;
      continue;
    }
    if (ch === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
      i++;
      continue;
    }
    field += ch;
    i++;
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  return rows;
}

// --- Cell helpers ----------------------------------------------------------

const stripTags = (s: string): string =>
  s
    .replace(/<[^>]+>/g, "")
    .replace(/\s+/g, " ")
    .trim();

const splitDisplaySort = (
  raw: string,
): { display: string; sort: string | null } => {
  const idx = raw.indexOf("@@");
  if (idx === -1) return { display: raw, sort: null };
  return { display: raw.slice(0, idx), sort: raw.slice(idx + 2) };
};

const ICONS = new Set([
  "🔍",
  "🎯",
  "🧠",
  "📝",
  "🤔",
  "✓",
  "✗",
  "(✓)",
  "(✗)",
  "?",
  "",
]);

const NUMERIC_COLS = new Set([
  "rank",
  "parameters",
  "vocabulary",
  "context",
  "european values",
  "hallucination rate",
]);

// Orthogonal score columns. Only their cells can end with a note such as
// "(invalid)", so only they have the note split off before sorting.
const SCORE_NOTE_COLS = new Set(["european values", "hallucination rate"]);

const ICON_COLS = new Set([
  "type",
  "commercial",
  "merge",
  "open",
  "trained from scratch",
]);

const VERSION_SUFFIX = /version$/i;
const FAILURES_SUFFIX = /_failures$/i;
const SCORED_SUFFIX = /_scored$/i;
const RELEASE_DATE_COLUMN = /^release date$/i;

const parseNumberSafe = (s: string): number | null => {
  if (s === "?" || s === "" || s === "-" || s === "??") return null;
  // Allow comma-grouping just in case.
  const cleaned = s.replace(/,/g, "");
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
};

// A score may end with a parenthesised note from the leaderboard CSV, e.g.
// "35.00 ± 0.20 (invalid)" for a result left out of the rank score. Formatters
// split the note off, format the value and append the note unchanged.
export const splitScoreNote = (text: string): { value: string; note: string } => {
  const match = /^(.*\S)\s+(\([\w .,-]*\))$/.exec(text);
  return match ? { value: match[1], note: match[2] } : { value: text, note: "" };
};

const isIsoDate = (s: string): boolean => {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s);
  if (!match) return false;
  const [, year, month, day] = match.map(Number);
  const date = new Date(Date.UTC(year, month - 1, day));
  return (
    date.getUTCFullYear() === year &&
    date.getUTCMonth() === month - 1 &&
    date.getUTCDate() === day
  );
};

/**
 * Parse a single cell, given the column's inferred kind.
 */
// Older CSVs may still carry the partial-open-source tick. The backend now
// emits a plain boolean tick/cross, but normalize on read for forward compat.
const normalizeIconText = (s: string): string => (s === "(✓)" ? "✓" : s);

export type SizeBucket = [string, number | null, number | null];

// Parameter size buckets — boundaries match the Python code in
// `core_models.py`.
export const PARAM_BUCKETS: SizeBucket[] = [
  ["< 2B", null, 2_000_000_000],
  ["2B – 10B", 2_000_000_000, 10_000_000_000],
  ["10B – 40B", 10_000_000_000, 40_000_000_000],
  ["40B – 80B", 40_000_000_000, 80_000_000_000],
  ["≥ 80B", 80_000_000_000, null],
];

// Vocabulary size buckets (vocab size in tokens).
export const VOCAB_BUCKETS: SizeBucket[] = [
  ["< 50k", null, 50_000],
  ["50k – 100k", 50_000, 100_000],
  ["100k – 150k", 100_000, 150_000],
  ["≥ 150k", 150_000, null],
];

// Context length buckets (context window in tokens).
export const CONTEXT_BUCKETS: SizeBucket[] = [
  ["< 8k", null, 8_000],
  ["8k – 32k", 8_000, 32_000],
  ["32k – 128k", 32_000, 128_000],
  ["128k – 200k", 128_000, 200_000],
  ["≥ 200k", 200_000, null],
];

export const COLUMN_BUCKETS: Record<string, SizeBucket[]> = {
  parameters: PARAM_BUCKETS,
  vocabulary: VOCAB_BUCKETS,
  context: CONTEXT_BUCKETS,
};

/** Compute the set of size buckets represented in the data. */
const computeSizeBuckets = (
  rows: Row[],
  colIndex: number,
  buckets: SizeBucket[],
): string[] => {
  const seen = new Set<string>();
  for (const row of rows) {
    const cell = row.cells[colIndex];
    const k = cell.sortKey;
    if (typeof k === "number" && Number.isFinite(k)) {
      for (const [label, lo, hi] of buckets) {
        const inRange = (lo === null || k >= lo) && (hi === null || k < hi);
        if (inRange && !seen.has(label)) {
          seen.add(label);
        }
      }
    }
  }
  // Return in defined order (smallest → largest).
  return buckets
    .map(([label]) => label)
    .filter((l) => seen.has(l));
};

export function parseCell(
  raw: string,
  kind: CellKind,
  key = "",
): ParsedCell {
  const { display, sort } = splitDisplaySort(raw);
  let text = stripTags(display);
  if (kind === "icon") text = normalizeIconText(text);

  // Whitelist <a href=...> tags only when rendering HTML; everything else
  // becomes plain text. Inputs come from a build-time CSV under our control,
  // so the risk is limited but we'd rather be safe.
  let safeHtml = sanitizeHtml(display);
  if (kind === "icon") safeHtml = normalizeIconText(safeHtml);

  let sortKey: number | string;
  if (sort !== null) {
    // Legacy `value@@sortkey` syntax (kept for backward compatibility with
    // older CSVs). New CSVs derive the sort key from the displayed value.
    const n = parseNumberSafe(sort);
    sortKey = n !== null ? n : sort.toLowerCase();
  } else if (kind === "number") {
    // Orthogonal metric columns may carry a confidence-interval halfwidth and a
    // trailing note. Their numeric sort value is always the point estimate.
    const value = SCORE_NOTE_COLS.has(key.toLowerCase())
      ? splitScoreNote(text).value
      : text;
    const interval = /^([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:±|\[)/.exec(value);
    const n = parseNumberSafe(interval?.[1] ?? value);
    sortKey = n !== null ? n : Number.POSITIVE_INFINITY;
  } else if (kind === "score") {
    // Score cells look like "60.17 ± 1.40 / 72.92 ± 1.18" — sort by the
    // leading number, with sentinels going to the bottom.
    const m = text.match(/^-?\d+(?:\.\d+)?/);
    sortKey =
      m && parseNumberSafe(m[0]) !== null
        ? parseNumberSafe(m[0])!
        : Number.POSITIVE_INFINITY;
  } else if (kind === "icon") {
    // Order common icons for sensible sort (✓ > (✓) > ? > (✗) > ✗).
    const order: Record<string, number> = {
      "✓": 5,
      "(✓)": 4,
      "?": 3,
      "(✗)": 2,
      "✗": 1,
      "🤔": 4,
      "📝": 3,
      "🧠": 2,
      "🎯": 2,
      "🔍": 1,
    };
    sortKey = order[text] ?? 0;
  } else {
    sortKey = text.toLowerCase();
  }

  return { html: safeHtml, text, sortKey };
}

// Allow <a href="..." target="..."> tags only; strip everything else.
function sanitizeHtml(input: string): string {
  return input
    .replace(/<(?!\/?a(?=>|\s))[^>]*>/gi, "")
    .replace(/<a\s+([^>]*)>/gi, (_match, attrs: string) => {
      // Keep only href and add target/rel.
      const hrefMatch = attrs.match(/href\s*=\s*(['"])([^'"]*)\1/i);
      const href = hrefMatch?.[2];
      if (!href) return "";
      return `<a href="${escapeAttr(href)}" target="_blank" rel="noopener">`;
    });
}

function escapeAttr(s: string): string {
  return s.replace(/"/g, "&quot;").replace(/</g, "&lt;");
}

// --- Column inference -----------------------------------------------------

function inferKind(title: string, sampleValues: string[]): CellKind {
  const t = title.toLowerCase();
  if (t === "model") return "model";
  if (FAILURES_SUFFIX.test(t)) return "failures";
  if (SCORED_SUFFIX.test(t)) return "scored";
  if (VERSION_SUFFIX.test(t)) return "version";
  if (ICON_COLS.has(t)) return "icon";
  if (NUMERIC_COLS.has(t)) return "number";

  // If all non-empty samples are numeric (after stripping HTML and @@), it's a number.
  // If they look like "x ± e / y ± e", it's a score.
  let numeric = true;
  let scoreLike = false;
  let allEmpty = true;
  for (const v of sampleValues.slice(0, 25)) {
    const text = stripTags(splitDisplaySort(v).display);
    if (!text) continue;
    allEmpty = false;
    if (/\d+(\.\d+)?\s*(?:±|\[)/.test(text)) {
      scoreLike = true;
      numeric = false;
      break;
    }
    if (parseNumberSafe(text) === null && text !== "?") {
      numeric = false;
    }
  }
  if (scoreLike) return "score";
  if (numeric && !allEmpty) return "number";
  return "text";
}

// --- Public entry: parse a leaderboard CSV --------------------------------

export function parseLeaderboard(csvText: string): LeaderboardTable {
  const rows = parseCsv(csvText.trim());
  if (rows.length < 2) return { columns: [], rows: [] };

  // Row 0 is a task-type grouping; row 1 is the real header.
  const taskRow = rows[0];
  const headerRow = rows[1];
  const dataRows = rows.slice(2);

  // Parse the task-grouping row. Cells wrapped in `~~~...~~~` are merged-cell
  // markers — the following empty cells inherit that task label. Bare labels
  // apply only to their own column.
  const taskLabels: { title: string; titleHtml: string }[] = [];
  let span: { title: string; titleHtml: string } | null = null;
  for (let i = 0; i < headerRow.length; i++) {
    const raw = taskRow[i] ?? "";
    const text = stripTags(raw);
    if (text === "") {
      taskLabels.push(span ?? { title: "", titleHtml: "" });
      continue;
    }
    const merge = /^~~~([\s\S]*)~~~$/.exec(raw);
    const inner = merge ? merge[1] : raw;
    const innerText = stripTags(inner);
    const entry = { title: innerText, titleHtml: sanitizeHtml(inner) };
    taskLabels.push(entry);
    span = merge ? entry : null;
  }

  // Build column metadata.
  const columns: Column[] = headerRow.map((rawTitle, idx) => {
    let title = stripTags(rawTitle);
    let titleHtml = sanitizeHtml(rawTitle);
    const sampleValues = dataRows.map((r) => r[idx] ?? "");
    const kind = inferKind(title, sampleValues);
    // Display the boolean "Open" column as "Open-weight".
    if (title.toLowerCase() === "open") {
      titleHtml = titleHtml.replace(/Open/i, "Open-weight");
      title = "Open-weight";
    }
    const task = taskLabels[idx] ?? { title: "", titleHtml: "" };
    return {
      key: title || `col_${idx}`,
      title,
      titleHtml,
      kind,
      taskTitle: task.title,
      taskTitleHtml: task.titleHtml,
    };
  });

  // Hide the per-dataset companion columns (versions and failure counts) from
  // the visible table — they're a lot of noise. Failure counts are surfaced in
  // the score-cell tooltips instead (see `failuresCols` below).
  const visibleColIndexes = columns
    .map((c, i) => ({ c, i }))
    .filter(
      ({ c }) =>
        c.kind !== "version" &&
        c.kind !== "failures" &&
        c.kind !== "scored" &&
        !RELEASE_DATE_COLUMN.test(c.key),
    )
    .map(({ i }) => i);

  const visibleColumns = visibleColIndexes.map((i) => columns[i]);

  // Map each hidden failures/scored column to the score column it annotates
  // (e.g. "conll_nl_failures" → "conll_nl"), so its value can be attached per
  // row and used to compute a failure rate.
  const failuresCols = columns
    .map((c, i) => ({ c, i }))
    .filter(({ c }) => c.kind === "failures")
    .map(({ c, i }) => ({ i, baseKey: c.key.replace(FAILURES_SUFFIX, "") }));
  const scoredCols = columns
    .map((c, i) => ({ c, i }))
    .filter(({ c }) => c.kind === "scored")
    .map(({ c, i }) => ({ i, baseKey: c.key.replace(SCORED_SUFFIX, "") }));
  const versionCols = columns
    .map((c, i) => ({ c, i }))
    .filter(({ c }) => c.kind === "version")
    .map(({ c, i }) => ({ i, baseKey: c.key.replace(/_version$/i, "") }));
  const releaseDateIndex = columns.findIndex((c) =>
    RELEASE_DATE_COLUMN.test(c.key),
  );

  // Parse cells. Column order follows the CSV (ground truth).
  const parsedRows: Row[] = dataRows
    .filter((r) => r.length > 1 && stripTags(r[0]).trim() !== "")
    .map((r) => {
      const cells = visibleColIndexes.map((i) =>
        parseCell(r[i] ?? "", columns[i].kind, columns[i].key),
      );
      const readCompanion = (i: number): number | null =>
        parseNumberSafe(stripTags(splitDisplaySort(r[i] ?? "").display));
      let failures: Record<string, number> | undefined;
      for (const { i, baseKey } of failuresCols) {
        const n = readCompanion(i);
        if (n !== null) (failures ??= {})[baseKey] = n;
      }
      let scored: Record<string, number> | undefined;
      for (const { i, baseKey } of scoredCols) {
        const n = readCompanion(i);
        if (n !== null) (scored ??= {})[baseKey] = n;
      }
      let versions: Record<string, string> | undefined;
      for (const { i, baseKey } of versionCols) {
        const v = stripTags(splitDisplaySort(r[i] ?? "").display).trim();
        if (v && v !== "-") (versions ??= {})[baseKey] = v;
      }
      const releaseDate =
        releaseDateIndex >= 0
          ? stripTags(
              splitDisplaySort(r[releaseDateIndex] ?? "").display,
            ).trim()
          : "";
      return {
        cells,
        ...(isIsoDate(releaseDate) && { releaseDate }),
        ...(failures && { failures }),
        ...(scored && { scored }),
        ...(versions && { versions }),
      };
    });

  // Augment columns with min/max + distinct values.
  for (let c = 0; c < visibleColumns.length; c++) {
    const col = visibleColumns[c];
    if (col.kind === "number" || col.kind === "score") {
      let min = Number.POSITIVE_INFINITY;
      let max = Number.NEGATIVE_INFINITY;
      for (const r of parsedRows) {
        const k = r.cells[c].sortKey;
        if (typeof k === "number" && Number.isFinite(k)) {
          if (k < min) min = k;
          if (k > max) max = k;
        }
      }
      if (Number.isFinite(min)) col.min = min;
      if (Number.isFinite(max)) col.max = max;
    }
    if (col.kind === "icon") {
      const distinct = new Set<string>();
      for (const r of parsedRows) {
        const t = r.cells[c].text;
        if (t) distinct.add(t);
      }
      col.distinctValues = Array.from(distinct);
    }
    // For size-indicator columns, compute size buckets for dropdown filtering.
    if (col.kind === "number") {
      const colKey = col.key.toLowerCase();
      const buckets = COLUMN_BUCKETS[colKey];
      if (buckets) {
        const bucketLabels = computeSizeBuckets(
          parsedRows,
          c,
          buckets,
        );
        if (bucketLabels.length > 0) col.distinctValues = bucketLabels;
      }
    }
  }

  return { columns: visibleColumns, rows: parsedRows };
}

// --- Build-time CSV lookup -------------------------------------------------

const csvModules = import.meta.glob("@/csv/*.csv", {
  query: "?raw",
  import: "default",
}) as Record<string, () => Promise<string>>;

const jsonModules = import.meta.glob("@/csv/*.json", {
  import: "default",
}) as Record<string, () => Promise<unknown>>;

export const csvKeys: string[] = Object.keys(csvModules).map((k) =>
  k.replace(/^.*\/csv\//, "").replace(/\.csv$/, ""),
);

// Session flag guarding the stale-chunk reload, so a genuinely missing chunk
// can't trap the user in a reload loop. Cleared on any successful load so a
// later deploy can still trigger a fresh reload.
const STALE_CHUNK_RELOAD_KEY = "euroeval:stale-chunk-reload";

function isChunkLoadError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error);
  return (
    error instanceof TypeError ||
    /loading dynamically imported module/i.test(message) ||
    /importing a module script failed/i.test(message) ||
    /failed to fetch/i.test(message) ||
    /network/i.test(message)
  );
}

/**
 * Recover from a stale hashed chunk left over from a previous deploy by
 * triggering a one-time full page reload, which fetches a fresh index.html
 * pointing at the current chunk hashes. Returns true if a reload was started.
 */
function reloadForStaleChunk(): boolean {
  try {
    if (sessionStorage.getItem(STALE_CHUNK_RELOAD_KEY)) return false;
    sessionStorage.setItem(STALE_CHUNK_RELOAD_KEY, "1");
  } catch {
    // sessionStorage unavailable (e.g. private mode); skip the guard rather
    // than risk a reload loop.
    return false;
  }
  window.location.reload();
  return true;
}

/** Async-load and parse a leaderboard by stem (e.g. `danish_generative`). */
async function loadWithRetry(
  loadFn: () => Promise<string>,
  stem: string,
  maxRetries = 3,
): Promise<string> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxRetries; attempt++) {
    try {
      const result = await loadFn();
      // A successful load means chunks resolve again; reset the reload guard
      // so a future deploy can recover the same way.
      try {
        sessionStorage.removeItem(STALE_CHUNK_RELOAD_KEY);
      } catch {
        // ignore
      }
      return result;
    } catch (error) {
      lastError = error;
      // Only retry on network-type errors (chunk load failures)
      if (!isChunkLoadError(error) || attempt === maxRetries) break;
      // Exponential backoff: 100ms, 200ms, 400ms
      const delay = 100 * Math.pow(2, attempt - 1);
      await new Promise((resolve) => setTimeout(resolve, delay));
    }
  }
  // Retries are exhausted. If this looks like a stale chunk from a previous
  // deploy, a reload (not another fetch of the dead URL) is the only fix.
  if (isChunkLoadError(lastError) && reloadForStaleChunk()) {
    // Keep the promise pending; the page is reloading.
    return new Promise<string>(() => {});
  }
  const errorMessage =
    lastError instanceof Error ? lastError.message : String(lastError);
  throw new Error(
    `Failed to load ${stem} after ${maxRetries} attempts: ${errorMessage}`,
  );
}

export async function loadLeaderboard(
  stem: string,
): Promise<LeaderboardTable | undefined> {
  const entry = Object.entries(csvModules).find(([path]) =>
    path.endsWith(`/${stem}.csv`),
  );
  if (!entry) return undefined;
  const text = await loadWithRetry(entry[1], stem);
  return parseLeaderboard(text);
}

/** Load a leaderboard's raw CSV text (e.g. for a download button). */
export async function loadLeaderboardCsv(
  stem: string,
): Promise<string | undefined> {
  const entry = Object.entries(csvModules).find(([path]) =>
    path.endsWith(`/${stem}.csv`),
  );
  if (!entry) return undefined;
  return await loadWithRetry(entry[1], stem);
}

export interface LeaderboardMetadata {
  annotate?: {
    notes?: string;
  };
}

/** Load leaderboard metadata from the companion JSON file. */
export async function loadLeaderboardMetadata(
  stem: string,
): Promise<LeaderboardMetadata | undefined> {
  const entry = Object.entries(jsonModules).find(([path]) =>
    path.endsWith(`/${stem}.json`),
  );
  if (!entry) return undefined;
  try {
    const data = await entry[1]();
    return data as LeaderboardMetadata;
  } catch {
    return undefined;
  }
}
