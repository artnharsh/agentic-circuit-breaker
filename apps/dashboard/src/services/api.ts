export type BreakerState = "CLOSED" | "HALF_OPEN" | "OPEN";
export type RunStatus = "completed" | "crashed" | "breaker_triggered" | "running";
export type DetectionMode = "semantic" | "exact_match";
export type ResearchMode = "auto" | "rag" | "web";

export interface EngineConfig {
  similarity_half_open: number;
  similarity_open: number;
  similarity_window: number;
  recursion_limit: number;
  enable_web_tools: boolean;
}

export interface HealthResponse {
  status: string;
  version: string;
  service: string;
  llm_provider?: string;
  llm_model?: string;
  config?: EngineConfig;
}

export interface CulpritCountItem {
  node: string;
  count: number;
}

export interface RunStatsResponse {
  total_runs: number;
  completed_runs: number;
  breaker_triggered_runs: number;
  crashed_runs: number;
  running_runs: number;
  failed_runs: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_tokens: number;
  avg_duration_ms: number | null;
  avg_crashed_tokens: number | null;
  avg_triggered_tokens: number | null;
  culprit_counts: CulpritCountItem[];
}

export interface BenchmarkSampleItem {
  sample_id: string;
  query: string;
  label: string;
  source_file: string;
  hop_type: string | null;
  answerable: boolean | null;
  context_docs_count: number;
  context_docs: string[];
}

export interface BenchmarkSamplesResponse {
  samples: BenchmarkSampleItem[];
  total_samples: number;
}

export interface RunRequest {
  query: string;
  use_circuit_breaker: boolean;
  half_open_threshold?: number;
  open_threshold?: number;
  similarity_window?: number;
  recursion_limit?: number;
  detection_mode?: DetectionMode;
  enable_half_open?: boolean;
  research_mode?: ResearchMode;
  context_docs?: string[];
}

export interface CompareRequest {
  query: string;
  half_open_threshold?: number;
  open_threshold?: number;
  similarity_window?: number;
  recursion_limit?: number;
  research_mode?: ResearchMode;
  context_docs?: string[];
  include_exact_match?: boolean;
}

export interface IterationStep {
  step: number;
  call_count: number | null;
  node: string;
  similarity: number | null;
  breaker_state: BreakerState | string | null;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  input_text: string | null;
  output_text: string | null;
  timestamp: string;
}

export interface NodeSummary {
  node_name: string;
  call_count: number;
  final_state: BreakerState | string;
  max_similarity: number;
  is_thrashing: boolean;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface RunResponse {
  run_id: string;
  status: RunStatus;
  query: string;
  output: string | null;
  error: string | null;
  iterations: number;
  circuit_breaker_enabled: boolean;
  circuit_breaker_triggered: boolean;
  circuit_breaker_source: string | null;
  trigger_iteration: number | null;
  tokens_used: number | null;
  prompt_tokens: number;
  completion_tokens: number;
  duration_ms: number | null;
  llm_provider: string | null;
  llm_model: string | null;
  created_at: string | null;
  node_reports: Record<string, NodeSummary>;
  timeline: IterationStep[];
}

export interface RunSummaryItem {
  run_id: string;
  query: string;
  status: RunStatus;
  iterations: number;
  circuit_breaker_enabled: boolean;
  circuit_breaker_triggered: boolean;
  circuit_breaker_source: string | null;
  tokens_used: number;
  duration_ms: number | null;
  llm_provider: string | null;
  llm_model: string | null;
  created_at: string;
}

export interface RunListResponse {
  runs: RunSummaryItem[];
  count: number;
}

export interface CompareResponse {
  query: string;
  baseline: RunResponse;
  exact_match: RunResponse | null;
  protected: RunResponse;
  tokens_saved: number;
  tokens_saved_pct: number;
  time_saved_ms: number;
}

export interface CorpusDocumentItem {
  source: string;
  chunk_count: number;
  sections: string[];
}

export interface CorpusListResponse {
  documents: CorpusDocumentItem[];
  total_documents: number;
  total_chunks: number;
}

export interface CorpusAddRequest {
  filename: string;
  content: string;
}

export interface StreamStartedEvent {
  type: "run_started";
  run_id: string;
  query: string;
  use_circuit_breaker: boolean;
  llm_provider: string;
  llm_model: string;
  timestamp: string;
}

export interface StreamStepEvent {
  type: "step";
  run_id: string;
  step: number;
  call_count: number;
  node: string;
  similarity: number | null;
  breaker_state: BreakerState | string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cumulative_tokens: number;
  triggered: boolean;
  input_text: string;
  output_text: string;
  timestamp: string;
}

export interface StreamNodeStartedEvent {
  type: "node_started";
  run_id: string;
  node: string;
  step: number;
  timestamp: string;
}

export interface StreamCompletedEvent {
  type: "run_completed";
  run: RunResponse;
}

export interface StreamCallbacks {
  onStarted?: (ev: StreamStartedEvent) => void;
  onNodeStarted?: (ev: StreamNodeStartedEvent) => void;
  onStep?: (ev: StreamStepEvent) => void;
  onCompleted?: (ev: StreamCompletedEvent) => void;
  onError?: (err: string) => void;
}

const API_BASE =
  (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") || "/api";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${text || resp.statusText}`);
  }
  return (await resp.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>("/health");
}

export async function fetchRunStats(): Promise<RunStatsResponse> {
  return apiFetch<RunStatsResponse>("/runs/stats");
}

export async function fetchBenchmarkSamples(
  limit = 60,
  includeContext = true
): Promise<BenchmarkSamplesResponse> {
  const params = new URLSearchParams({
    limit: String(limit),
    include_context: String(includeContext),
  });
  return apiFetch<BenchmarkSamplesResponse>(`/benchmarks/samples?${params.toString()}`);
}

export async function fetchRuns(limit = 50, status?: RunStatus): Promise<RunListResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (status) {
    params.set("status", status);
  }
  return apiFetch<RunListResponse>(`/runs?${params.toString()}`);
}

export async function fetchRunDetail(runId: string): Promise<RunResponse> {
  return apiFetch<RunResponse>(`/runs/${encodeURIComponent(runId)}`);
}

export async function createRun(request: RunRequest): Promise<RunResponse> {
  return apiFetch<RunResponse>("/runs", {
    method: "POST",
    body: JSON.stringify(request),
  });
}

export async function compareRuns(request: CompareRequest): Promise<CompareResponse> {
  return apiFetch<CompareResponse>("/runs/compare", {
    method: "POST",
    body: JSON.stringify(request),
  });
}

export async function fetchCorpus(): Promise<CorpusListResponse> {
  return apiFetch<CorpusListResponse>("/corpus");
}

export async function addCorpusDocument(
  request: CorpusAddRequest
): Promise<CorpusDocumentItem> {
  return apiFetch<CorpusDocumentItem>("/corpus", {
    method: "POST",
    body: JSON.stringify(request),
  });
}

export async function streamRun(
  request: RunRequest,
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<RunResponse | null> {
  const resp = await fetch(`${API_BASE}/runs/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
      "Cache-Control": "no-cache",
    },
    body: JSON.stringify(request),
    signal,
  });

  if (!resp.ok || !resp.body) {
    const text = await resp.text().catch(() => resp.statusText);
    throw new Error(`Stream failed (HTTP ${resp.status}): ${text}`);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let completedRun: RunResponse | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? "";

    for (const frame of frames) {
      const dataLines = frame
        .split(/\r?\n/)
        .filter((l) => l.startsWith("data: "))
        .map((l) => l.slice(6));
      if (dataLines.length === 0) continue;
      const rawJson = dataLines.join("\n");
      try {
        const parsed = JSON.parse(rawJson) as
          | StreamStartedEvent
          | StreamNodeStartedEvent
          | StreamStepEvent
          | StreamCompletedEvent
          | { type: "error"; error?: string };

        if (parsed.type === "run_started") {
          callbacks.onStarted?.(parsed);
        } else if (parsed.type === "node_started") {
          callbacks.onNodeStarted?.(parsed);
        } else if (parsed.type === "step") {
          callbacks.onStep?.(parsed);
        } else if (parsed.type === "run_completed") {
          completedRun = parsed.run;
          callbacks.onCompleted?.(parsed);
        } else if (parsed.type === "error") {
          callbacks.onError?.(parsed.error || "Unknown stream error");
        }
      } catch {
        // Ignore non-JSON keep-alives
      }
    }
  }

  return completedRun;
}
