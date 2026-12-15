import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  Database,
  GitCompare,
  LayoutGrid,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  Square,
  X,
} from "lucide-react";
import { CompareView } from "./components/CompareView";
import { DatasetsView } from "./components/DatasetsView";
import { OverviewBento } from "./components/OverviewBento";
import { TraceView } from "./components/TraceView";
import {
  fetchBenchmarkSamples,
  fetchHealth,
  fetchRunDetail,
  fetchRuns,
  fetchRunStats,
  streamRun,
  type BenchmarkSampleItem,
  type CompareResponse,
  type DetectionMode,
  type HealthResponse,
  type IterationStep,
  type ResearchMode,
  type RunRequest,
  type RunResponse,
  type RunStatsResponse,
  type RunSummaryItem,
} from "./services/api";

type ActiveTab = "overview" | "traces" | "compare" | "datasets";

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stats, setStats] = useState<RunStatsResponse | null>(null);
  const [runs, setRuns] = useState<RunSummaryItem[]>([]);
  const [samples, setSamples] = useState<BenchmarkSampleItem[]>([]);
  const [isLoadingSamples, setIsLoadingSamples] = useState(true);

  const [selectedRun, setSelectedRun] = useState<RunResponse | null>(null);
  const [comparison, setComparison] = useState<CompareResponse | null>(null);

  // Query & execution parameters (seeded cleanly from backend config & disk datasets)
  const [query, setQuery] = useState("");
  const [hasUserEdited, setHasUserEdited] = useState(false);
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [contextDocs, setContextDocs] = useState<string[]>([]);
  const [guardEnabled, setGuardEnabled] = useState(true);
  const [researchModeOverride, setResearchModeOverride] = useState<ResearchMode | null>(null);
  const [detectionMode, setDetectionMode] = useState<DetectionMode>("semantic");
  const [halfOpenOverride, setHalfOpenOverride] = useState<number | undefined>(undefined);
  const [openOverride, setOpenOverride] = useState<number | undefined>(undefined);
  const [windowOverride, setWindowOverride] = useState<number | undefined>(undefined);
  const [recursionOverride, setRecursionOverride] = useState<number | undefined>(undefined);
  const [enableHalfOpen, setEnableHalfOpen] = useState(true);
  const [includeExactMatch, setIncludeExactMatch] = useState(false);

  // Live streaming telemetry
  const [liveTimeline, setLiveTimeline] = useState<IterationStep[]>([]);
  const [liveTriggeredBy, setLiveTriggeredBy] = useState<string | null>(null);
  const [liveTokens, setLiveTokens] = useState<number>(0);
  const [activeNode, setActiveNode] = useState<string | null>(null);
  const [activePhaseLabel, setActivePhaseLabel] = useState<string | null>(null);
  const [liveEventLog, setLiveEventLog] = useState<string | null>(null);
  const [elapsedMs, setElapsedMs] = useState<number>(0);

  const [isLoadingHistory, setIsLoadingHistory] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const refreshTelemetry = useCallback(async (selectFirst = false) => {
    setIsLoadingHistory(true);
    try {
      const [h, runList, aggStats] = await Promise.all([
        fetchHealth(),
        fetchRuns(50),
        fetchRunStats(),
      ]);
      setHealth(h);
      setRuns(runList.runs);
      setStats(aggStats);
      if (selectFirst && runList.runs.length > 0) {
        const detail = await fetchRunDetail(runList.runs[0].run_id);
        setSelectedRun(detail);
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? `Engine connection error: ${err.message}`
          : "Cannot reach Engine API"
      );
    } finally {
      setIsLoadingHistory(false);
    }
  }, []);

  useEffect(() => {
    void refreshTelemetry(true);
    let mounted = true;
    fetchBenchmarkSamples(60, true)
      .then((res) => {
        if (mounted) setSamples(res.samples);
      })
      .catch((err) => {
        if (mounted) {
          setErrorMsg((prev) =>
            prev ??
            (err instanceof Error
              ? `Failed to load datasets: ${err.message}`
              : "Failed to load datasets")
          );
        }
      })
      .finally(() => {
        if (mounted) setIsLoadingSamples(false);
      });
    return () => {
      mounted = false;
    };
  }, [refreshTelemetry]);

  // Smooth live stopwatch while any pipeline or comparison is executing
  useEffect(() => {
    if (!isBusy) {
      setElapsedMs(0);
      return;
    }
    const start = performance.now();
    setElapsedMs(0);
    const id = window.setInterval(() => {
      setElapsedMs(performance.now() - start);
    }, 100);
    return () => window.clearInterval(id);
  }, [isBusy]);

  const engineConfig = health?.config ?? null;
  const effectiveHalfOpen = halfOpenOverride ?? engineConfig?.similarity_half_open;
  const effectiveOpen = openOverride ?? engineConfig?.similarity_open;
  const effectiveWindow = windowOverride ?? engineConfig?.similarity_window;
  const effectiveRecursion = recursionOverride ?? engineConfig?.recursion_limit;
  const effectiveResearchMode: ResearchMode =
    researchModeOverride ??
    (contextDocs.length > 0
      ? "rag"
      : engineConfig?.enable_web_tools
        ? "web"
        : "auto");

  // Seed initial prompt cleanly from loaded disk dataset once available
  useEffect(() => {
    if (hasUserEdited || samples.length === 0) return;
    const initial =
      samples.find((s) => s.label === "thrashing" && s.context_docs.length === 0) ??
      samples.find((s) => s.label === "thrashing") ??
      samples[0];
    if (initial) {
      setSelectedSampleId(initial.sample_id);
      setQuery(initial.query);
      setContextDocs(initial.context_docs);
    }
  }, [samples, hasUserEdited]);

  const handleSelectRun = async (runId: string) => {
    setErrorMsg(null);
    setComparison(null);
    try {
      const detail = await fetchRunDetail(runId);
      setSelectedRun(detail);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load run trace");
    }
  };

  const handleSelectSample = (sample: BenchmarkSampleItem) => {
    setHasUserEdited(true);
    setSelectedSampleId(sample.sample_id);
    setQuery(sample.query);
    setContextDocs(sample.context_docs);
    setResearchModeOverride(
      sample.context_docs.length > 0
        ? "rag"
        : engineConfig?.enable_web_tools
          ? "web"
          : "auto"
    );
    setActiveTab("overview");
  };

  const executeStreamingRun = async (
    request: RunRequest,
    phasePrefix: string,
    signal: AbortSignal
  ): Promise<RunResponse | null> => {
    setSelectedRun(null);
    setLiveTimeline([]);
    setLiveTriggeredBy(null);
    setLiveTokens(0);
    setActiveNode(null);
    setActivePhaseLabel(`${phasePrefix} · Connecting...`);
    setLiveEventLog("Initializing pipeline & loading context...");

    return await streamRun(
      request,
      {
        onStarted: (ev) => {
          setActivePhaseLabel(`${phasePrefix} · Starting (${ev.llm_model})`);
          setLiveEventLog(`Run ${ev.run_id.slice(0, 8)} initialized`);
        },
        onNodeStarted: (ev) => {
          setActiveNode(ev.node);
          setActivePhaseLabel(`${phasePrefix} · ${ev.node} running...`);
          setLiveEventLog(`Step #${ev.step}: ${ev.node} working...`);
        },
        onStep: (ev) => {
          setActiveNode(null);
          setLiveTokens(ev.cumulative_tokens);
          if (ev.triggered && ev.breaker_state === "OPEN") {
            setLiveTriggeredBy(ev.node);
          }
          setLiveEventLog(
            `Step #${ev.step} ${ev.node} done (${ev.total_tokens.toLocaleString()} tok${
              ev.similarity !== null ? ` · sim ${ev.similarity.toFixed(3)}` : ""
            })`
          );
          setLiveTimeline((prev) => [
            ...prev,
            {
              step: ev.step,
              call_count: ev.call_count,
              node: ev.node,
              similarity: ev.similarity,
              breaker_state: ev.breaker_state,
              prompt_tokens: ev.prompt_tokens,
              completion_tokens: ev.completion_tokens,
              total_tokens: ev.total_tokens,
              input_text: ev.input_text,
              output_text: ev.output_text,
              timestamp: ev.timestamp,
            },
          ]);
        },
        onCompleted: (ev) => {
          setActiveNode(null);
          setSelectedRun(ev.run);
        },
        onError: (msg) => {
          setActiveNode(null);
          setErrorMsg(msg);
        },
      },
      signal
    );
  };

  const buildRunRequest = (
    useCircuitBreaker: boolean,
    modeOverride?: DetectionMode
  ): RunRequest => ({
    query: query.trim(),
    use_circuit_breaker: useCircuitBreaker,
    half_open_threshold: effectiveHalfOpen,
    open_threshold: effectiveOpen,
    similarity_window: effectiveWindow,
    recursion_limit: effectiveRecursion,
    detection_mode: modeOverride ?? detectionMode,
    enable_half_open: enableHalfOpen,
    research_mode: effectiveResearchMode,
    context_docs: contextDocs.length > 0 ? contextDocs : undefined,
  });

  const handleStreamProtected = async () => {
    if (!query.trim()) return;
    setErrorMsg(null);
    setComparison(null);
    setIsBusy(true);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await executeStreamingRun(
        buildRunRequest(true),
        "Protected Guard",
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setErrorMsg(err instanceof Error ? err.message : "Streaming failed");
      }
    } finally {
      setIsStreaming(false);
      setIsBusy(false);
      setActiveNode(null);
      setActivePhaseLabel(null);
      setLiveEventLog(null);
      abortRef.current = null;
      void refreshTelemetry(false);
    }
  };

  const handleRunBaseline = async () => {
    if (!query.trim()) return;
    setErrorMsg(null);
    setComparison(null);
    setIsBusy(true);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await executeStreamingRun(
        buildRunRequest(false, "semantic"),
        "Baseline (No Breaker)",
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setErrorMsg(err instanceof Error ? err.message : "Baseline stream failed");
      }
    } finally {
      setIsStreaming(false);
      setIsBusy(false);
      setActiveNode(null);
      setActivePhaseLabel(null);
      setLiveEventLog(null);
      abortRef.current = null;
      void refreshTelemetry(false);
    }
  };

  const handleRunCompare = async () => {
    const trimmed = query.trim();
    if (!trimmed) return;
    setErrorMsg(null);
    setComparison(null);
    setIsBusy(true);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;
    const totalArms = includeExactMatch ? 3 : 2;

    try {
      const baseline = await executeStreamingRun(
        buildRunRequest(false, "semantic"),
        `Compare 1/${totalArms}: Baseline`,
        controller.signal
      );
      if (!baseline) return;

      let exactMatch: RunResponse | null = null;
      if (includeExactMatch) {
        exactMatch = await executeStreamingRun(
          buildRunRequest(true, "exact_match"),
          `Compare 2/${totalArms}: Exact-Match`,
          controller.signal
        );
      }

      const prot = await executeStreamingRun(
        buildRunRequest(true, "semantic"),
        `Compare ${totalArms}/${totalArms}: Circuit Breaker`,
        controller.signal
      );
      if (!prot) return;

      const bTok = baseline.tokens_used ?? 0;
      const pTok = prot.tokens_used ?? 0;
      const saved = Math.max(0, bTok - pTok);
      const savedPct = bTok > 0 ? Number(((saved / bTok) * 100).toFixed(2)) : 0;
      const timeSavedMs = Number(
        ((baseline.duration_ms ?? 0) - (prot.duration_ms ?? 0)).toFixed(2)
      );

      setComparison({
        query: trimmed,
        baseline,
        exact_match: exactMatch,
        protected: prot,
        tokens_saved: saved,
        tokens_saved_pct: savedPct,
        time_saved_ms: timeSavedMs,
      });
      setSelectedRun(prot);
      setActiveTab("compare");
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setErrorMsg(err instanceof Error ? err.message : "Comparison failed");
      }
    } finally {
      setIsStreaming(false);
      setIsBusy(false);
      setActiveNode(null);
      setActivePhaseLabel(null);
      setLiveEventLog(null);
      abortRef.current = null;
      void refreshTelemetry(false);
    }
  };

  const handleQuickPlay = () => {
    if (guardEnabled) {
      void handleStreamProtected();
    } else {
      void handleRunBaseline();
    }
  };

  const navItems: { id: ActiveTab; label: string; Icon: typeof LayoutGrid }[] = [
    { id: "overview", label: "Overview", Icon: LayoutGrid },
    { id: "traces", label: "Traces", Icon: Activity },
    { id: "compare", label: "Compare", Icon: GitCompare },
    { id: "datasets", label: "Datasets", Icon: Database },
  ];

  const modelBadge = health?.status === "ok"
    ? `${health.llm_model ?? health.llm_provider ?? "live"}`
    : "offline";

  return (
    <div className="ambient-backdrop relative flex min-h-screen flex-col items-center justify-center px-3 py-5 sm:px-6 lg:px-10">
      <a href="#main-content" className="skip-link">
        Skip to main dashboard
      </a>

      {/* Top Floating Pill Tab Switcher */}
      <nav
        aria-label="Primary sections"
        className="floating-pill-dock mb-4 flex flex-wrap items-center gap-1 rounded-full p-1.5"
      >
        {navItems.map(({ id, label }) => {
          const active = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => setActiveTab(id)}
              aria-current={active ? "page" : undefined}
              className={`cursor-pointer rounded-full px-4 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white ${
                active
                  ? "bg-white text-[#090B10] shadow-sm"
                  : "text-[#CBD5E1] hover:bg-white/[0.08] hover:text-white"
              }`}
            >
              {label}
            </button>
          );
        })}
        <button
          type="button"
          onClick={() => {
            setHasUserEdited(true);
            setSelectedSampleId(null);
            setContextDocs([]);
            setQuery("");
            setActiveTab("overview");
          }}
          aria-label="Start new blank query"
          title="New Custom Query"
          className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full bg-white/[0.08] text-white transition-colors hover:bg-white/[0.18] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
        >
          <Plus className="h-3.5 w-3.5" aria-hidden={true} />
        </button>
      </nav>

      {/* Main Centered Glass Workspace + Floating Left Icon Rail */}
      <div className="relative flex w-full max-w-[1260px] items-center gap-4">
        <aside
          aria-label="Quick navigation dock"
          className="floating-pill-dock hidden flex-col items-center gap-3 rounded-full px-2 py-3.5 lg:flex"
        >
          {navItems.map(({ id, label, Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                aria-label={label}
                title={label}
                className={`flex h-10 w-10 cursor-pointer items-center justify-center rounded-full transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white ${
                  active
                    ? "bg-white text-[#090B10] shadow-md"
                    : "text-[#94A3B8] hover:bg-white/[0.08] hover:text-white"
                }`}
              >
                <Icon className="h-4 w-4" aria-hidden={true} />
              </button>
            );
          })}

          <div className="my-1 h-px w-5 bg-white/15" />

          <button
            type="button"
            onClick={() => void refreshTelemetry(false)}
            disabled={isLoadingHistory}
            aria-label="Refresh telemetry"
            title="Refresh SQLite Telemetry"
            className="flex h-10 w-10 cursor-pointer items-center justify-center rounded-full text-[#94A3B8] transition-colors hover:bg-white/[0.08] hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white disabled:opacity-40"
          >
            <RefreshCw
              className={`h-4 w-4 ${isLoadingHistory ? "animate-spin" : ""}`}
              aria-hidden={true}
            />
          </button>
        </aside>

        {/* Frosted Glass OS Window Shell */}
        <div className="glass-shell w-full flex-1 rounded-[30px] p-4 sm:p-6">
          {/* Calm 3-Part Header Bar inside Glass Window */}
          <header className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-2xl bg-white/10 text-white">
                <ShieldCheck className="h-5 w-5" aria-hidden={true} />
              </div>
              <div>
                <h1 className="font-heading text-lg font-semibold tracking-tight text-white">
                  Circuit Breaker
                </h1>
                <p className="text-[11px] text-[#94A3B8]">
                  {isBusy
                    ? `${activePhaseLabel ?? "Executing pipeline..."}`
                    : `Semantic loop guard · ${guardEnabled ? "Protection ON" : "Baseline mode"}`}
                </p>
              </div>
            </div>

            {/* Center Frosted Glass Pill Search / Prompt Input */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (!isBusy && query.trim()) handleQuickPlay();
              }}
              className="flex min-w-[260px] flex-1 items-center gap-2 rounded-full border border-white/12 bg-white/[0.06] px-3.5 py-1.5 sm:max-w-md"
            >
              <Search className="h-4 w-4 shrink-0 text-[#94A3B8]" aria-hidden={true} />
              <label htmlFor="global-query-pill" className="sr-only">
                Multi-agent query prompt
              </label>
              <input
                id="global-query-pill"
                type="text"
                value={query}
                disabled={isBusy}
                onChange={(e) => {
                  setHasUserEdited(true);
                  setQuery(e.target.value);
                }}
                placeholder="Ask or test a multi-agent query..."
                className="w-full bg-transparent text-xs text-white placeholder-[#94A3B8] focus:outline-none disabled:opacity-50"
              />
              {contextDocs.length > 0 && (
                <button
                  type="button"
                  onClick={() => setContextDocs([])}
                  title="Detach attached MuSiQue context passages"
                  className="inline-flex shrink-0 cursor-pointer items-center gap-1 rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-medium text-emerald-200 hover:bg-emerald-500/30"
                >
                  {contextDocs.length} docs
                  <X className="h-2.5 w-2.5" aria-hidden={true} />
                </button>
              )}
              {isBusy ? (
                <button
                  type="button"
                  onClick={() => abortRef.current?.abort()}
                  aria-label="Stop running pipeline"
                  className="flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-full bg-rose-500 text-white transition-transform hover:scale-105 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
                >
                  <Square className="h-3 w-3 fill-current" aria-hidden={true} />
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!query.trim()}
                  aria-label="Run query"
                  className="flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-full bg-white text-[#090B10] transition-transform hover:scale-105 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white disabled:opacity-35"
                >
                  <Play className="ml-0.5 h-3 w-3 fill-current" aria-hidden={true} />
                </button>
              )}
            </form>

            {/* Right Clean Engine Pill */}
            <button
              type="button"
              onClick={() => setActiveTab("datasets")}
              className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-white/12 bg-white/[0.06] px-3.5 py-1.5 text-xs text-[#F8FAFC] transition-colors hover:bg-white/[0.12] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  isBusy
                    ? "bg-sky-400 motion-safe:animate-ping"
                    : health?.status === "ok"
                      ? "bg-emerald-400"
                      : "bg-rose-400"
                }`}
              />
              <span className="max-w-[150px] truncate font-medium">{modelBadge}</span>
              {stats && (
                <span className="font-mono-num text-[11px] text-[#94A3B8]">
                  · {stats.total_runs}
                </span>
              )}
            </button>
          </header>

          {/* Live Execution Telemetry Pill (appears immediately when any run starts) */}
          {isBusy && (
            <div
              role="status"
              aria-live="polite"
              className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-sky-400/35 bg-sky-500/12 px-4 py-2.5 text-xs"
            >
              <div className="flex min-w-0 items-center gap-2.5">
                <Loader2 className="h-4 w-4 shrink-0 text-sky-300 motion-safe:animate-spin" aria-hidden={true} />
                <div className="min-w-0">
                  <div className="font-medium text-white">
                    {activePhaseLabel ?? "Executing multi-agent graph..."}
                  </div>
                  {liveEventLog && (
                    <div className="truncate font-mono-num text-[11px] text-sky-200/85">
                      {liveEventLog}
                    </div>
                  )}
                </div>
              </div>

              <div className="flex shrink-0 items-center gap-3 font-mono-num text-xs text-white">
                <span className="rounded-full bg-white/10 px-2.5 py-0.5">
                  {(elapsedMs / 1000).toFixed(1)}s
                </span>
                <span className="rounded-full bg-white/10 px-2.5 py-0.5 text-emerald-300">
                  {liveTokens.toLocaleString()} tok
                </span>
                <button
                  type="button"
                  onClick={() => abortRef.current?.abort()}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-full bg-rose-500/90 px-3 py-1 text-[11px] font-semibold text-white hover:bg-rose-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
                >
                  <Square className="h-2.5 w-2.5 fill-current" aria-hidden={true} />
                  Stop
                </button>
              </div>
            </div>
          )}

          {errorMsg && (
            <div
              role="alert"
              className="mb-4 flex items-center justify-between gap-2 rounded-2xl border border-rose-400/35 bg-rose-500/15 px-4 py-2.5 text-xs text-rose-100"
            >
              <div className="flex items-center gap-2">
                <AlertCircle className="h-4 w-4 shrink-0" aria-hidden={true} />
                <span>{errorMsg}</span>
              </div>
              <button
                type="button"
                onClick={() => setErrorMsg(null)}
                aria-label="Dismiss error"
                className="cursor-pointer rounded-full p-1 hover:bg-white/10"
              >
                <X className="h-3.5 w-3.5" aria-hidden={true} />
              </button>
            </div>
          )}

          {/* Active Tab Content */}
          <main id="main-content">
            {activeTab === "overview" && (
              <OverviewBento
                stats={stats}
                runs={runs}
                selectedRun={selectedRun}
                liveTimeline={liveTimeline}
                liveTriggeredBy={liveTriggeredBy}
                liveTokens={liveTokens}
                activeNode={activeNode}
                activePhaseLabel={activePhaseLabel}
                liveEventLog={liveEventLog}
                elapsedMs={elapsedMs}
                activeQuery={query}
                isBusy={isBusy}
                isStreaming={isStreaming}
                guardEnabled={guardEnabled}
                halfOpenThreshold={effectiveHalfOpen}
                openThreshold={effectiveOpen}
                defaultOpenThreshold={engineConfig?.similarity_open}
                recursionLimit={effectiveRecursion}
                modelLabel={modelBadge}
                onToggleGuard={setGuardEnabled}
                onStepOpenThreshold={(val) => setOpenOverride(val)}
                onResetThresholds={() => {
                  setHalfOpenOverride(undefined);
                  setOpenOverride(undefined);
                }}
                onQuickPlay={handleQuickPlay}
                onQuickCompare={() => void handleRunCompare()}
                onAbortStream={() => abortRef.current?.abort()}
                onSelectRun={(id) => void handleSelectRun(id)}
                onNavigateTab={setActiveTab}
              />
            )}

            {activeTab === "traces" && (
              <TraceView
                runs={runs}
                totalPersistedRuns={stats?.total_runs ?? null}
                selectedRun={selectedRun}
                liveTimeline={liveTimeline}
                activeNode={activeNode}
                isStreaming={isStreaming}
                isLoadingHistory={isLoadingHistory}
                halfOpenThreshold={effectiveHalfOpen}
                openThreshold={effectiveOpen}
                onSelectRun={(id) => void handleSelectRun(id)}
                onRefresh={() => void refreshTelemetry(false)}
              />
            )}

            {activeTab === "compare" && (
              <CompareView
                query={query}
                researchMode={effectiveResearchMode}
                detectionMode={detectionMode}
                halfOpenThreshold={effectiveHalfOpen}
                openThreshold={effectiveOpen}
                similarityWindow={effectiveWindow}
                recursionLimit={effectiveRecursion}
                enableHalfOpen={enableHalfOpen}
                includeExactMatch={includeExactMatch}
                engineConfig={engineConfig}
                comparison={comparison}
                stats={stats}
                isBusy={isBusy}
                activePhaseLabel={activePhaseLabel}
                elapsedMs={elapsedMs}
                onChangeQuery={(q) => {
                  setHasUserEdited(true);
                  setQuery(q);
                }}
                onChangeResearchMode={setResearchModeOverride}
                onChangeDetectionMode={setDetectionMode}
                onChangeHalfOpen={setHalfOpenOverride}
                onChangeOpen={setOpenOverride}
                onChangeWindow={setWindowOverride}
                onChangeRecursion={setRecursionOverride}
                onChangeEnableHalfOpen={setEnableHalfOpen}
                onChangeIncludeExactMatch={setIncludeExactMatch}
                onRunCompare={() => void handleRunCompare()}
                onRunBaseline={() => void handleRunBaseline()}
                onStreamProtected={() => void handleStreamProtected()}
              />
            )}

            {activeTab === "datasets" && (
              <DatasetsView
                samples={samples}
                isLoadingSamples={isLoadingSamples}
                selectedSampleId={selectedSampleId}
                onSelectSample={handleSelectSample}
              />
            )}
          </main>
        </div>
      </div>
    </div>
  );
}
