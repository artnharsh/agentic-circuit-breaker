import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  CheckCircle2,
  Compass,
  GitCompare,
  Loader2,
  Play,
  Search,
  ShieldCheck,
  Square,
  XCircle,
  Zap,
} from "lucide-react";
import {
  Area,
  AreaChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  YAxis,
} from "recharts";
import type {
  IterationStep,
  RunResponse,
  RunStatsResponse,
  RunSummaryItem,
} from "../services/api";
import { SimilarityGauge } from "./SimilarityGauge";
import { StateBadge } from "./StateBadge";

interface OverviewBentoProps {
  stats: RunStatsResponse | null;
  runs: RunSummaryItem[];
  selectedRun: RunResponse | null;
  liveTimeline: IterationStep[];
  liveTriggeredBy: string | null;
  liveTokens: number;
  activeNode: string | null;
  activePhaseLabel: string | null;
  liveEventLog: string | null;
  elapsedMs: number;
  activeQuery: string;
  isBusy: boolean;
  isStreaming: boolean;
  guardEnabled: boolean;
  halfOpenThreshold: number | undefined;
  openThreshold: number | undefined;
  defaultOpenThreshold: number | undefined;
  recursionLimit: number | undefined;
  modelLabel: string;
  onToggleGuard: (enabled: boolean) => void;
  onStepOpenThreshold: (nextValue: number) => void;
  onResetThresholds: () => void;
  onQuickPlay: () => void;
  onQuickCompare: () => void;
  onAbortStream: () => void;
  onSelectRun: (runId: string) => void;
  onNavigateTab: (tab: "overview" | "traces" | "compare" | "datasets") => void;
}

const WATCHED_AGENTS = [
  { id: "planner", label: "Planner", Icon: Compass },
  { id: "researcher", label: "Researcher", Icon: Search },
  { id: "analyst", label: "Analyst", Icon: BrainCircuit },
  { id: "critic", label: "Critic", Icon: ShieldCheck },
] as const;

function StatusCircleIcon({ status }: { status: string }) {
  if (status === "breaker_triggered") {
    return (
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-amber-500/20 text-amber-300">
        <AlertTriangle className="h-4 w-4" aria-hidden={true} />
      </div>
    );
  }
  if (status === "crashed" || status === "failed") {
    return (
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-rose-500/20 text-rose-300">
        <XCircle className="h-4 w-4" aria-hidden={true} />
      </div>
    );
  }
  return (
    <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-emerald-500/20 text-emerald-300">
      <CheckCircle2 className="h-4 w-4" aria-hidden={true} />
    </div>
  );
}

export function OverviewBento({
  stats,
  runs,
  selectedRun,
  liveTimeline,
  liveTriggeredBy,
  liveTokens,
  activeNode,
  activePhaseLabel,
  liveEventLog,
  elapsedMs,
  activeQuery,
  isBusy,
  isStreaming,
  guardEnabled,
  halfOpenThreshold,
  openThreshold,
  defaultOpenThreshold,
  recursionLimit,
  modelLabel,
  onToggleGuard,
  onStepOpenThreshold,
  onResetThresholds,
  onQuickPlay,
  onQuickCompare,
  onAbortStream,
  onSelectRun,
  onNavigateTab,
}: OverviewBentoProps) {
  const timeline = isStreaming ? liveTimeline : (selectedRun?.timeline ?? []);
  const nodeReports = isStreaming ? {} : (selectedRun?.node_reports ?? {});
  const triggeredBy = isStreaming
    ? liveTriggeredBy
    : (selectedRun?.circuit_breaker_source ?? null);

  const sims = timeline
    .map((s) => s.similarity)
    .filter((v): v is number => v !== null);
  const peakSimilarity = sims.length > 0 ? Math.max(...sims) : null;

  const sparkData = timeline
    .filter((s) => s.similarity !== null)
    .map((s) => ({
      step: `#${s.step}`,
      node: s.node,
      similarity: Number((s.similarity ?? 0).toFixed(4)),
    }));

  // Compute empirical savings % strictly when SQLite holds both crashed & tripped averages
  const avgSavingsPct =
    stats?.avg_crashed_tokens &&
    stats?.avg_triggered_tokens &&
    stats.avg_crashed_tokens > 0
      ? ((stats.avg_crashed_tokens - stats.avg_triggered_tokens) / stats.avg_crashed_tokens) * 100
      : null;

  const culpritMap = new Map(
    (stats?.culprit_counts ?? []).map((item) => [item.node, item.count])
  );

  const activeTokens = isStreaming ? liveTokens : (selectedRun?.tokens_used ?? 0);
  const activeStepCount = timeline.length;
  const progressPct =
    recursionLimit && recursionLimit > 0
      ? Math.min(100, Math.round((activeStepCount / recursionLimit) * 100))
      : 0;

  const statusLabel = isBusy
    ? activeNode
      ? `Running · ${activeNode}`
      : "Starting..."
    : selectedRun?.status === "breaker_triggered"
      ? `Tripped · ${selectedRun.circuit_breaker_source ?? "Guard"}`
      : selectedRun?.status === "crashed"
        ? "Crashed Loop"
        : selectedRun?.status === "completed"
          ? "Completed Safely"
          : guardEnabled
            ? "Guard Armed"
            : "Baseline Mode";

  const recentFour = runs.slice(0, 4);

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      {/* ── COLUMN 1: Savings Summary, 2x2 Agent Tiles, Outcome Preview ────────── */}
      <div className="flex flex-col gap-4 lg:col-span-4">
        {/* Card 1: Clean Global Summary (like Clock/Weather Bento card) */}
        <section
          aria-labelledby="summary-card-heading"
          className="bento-card rounded-3xl p-5"
        >
          <div className="flex items-start justify-between gap-3">
            <div>
              <h2 id="summary-card-heading" className="text-xs font-medium text-[#94A3B8]">
                Protected Interceptions
              </h2>
              <div className="mt-1 flex items-baseline gap-2.5">
                <span className="font-heading text-4xl font-semibold tracking-tight text-white">
                  {stats ? stats.breaker_triggered_runs.toLocaleString() : "—"}
                </span>
                <span className="text-xs text-[#CBD5E1]">
                  of {stats ? stats.total_runs.toLocaleString() : "—"} runs
                </span>
              </div>
              <p className="mt-1.5 text-xs text-[#94A3B8]">
                {stats ? `${stats.crashed_runs} baseline crashes logged` : "Loading SQLite stats..."}
              </p>
            </div>

            <div className="text-right">
              <div className="inline-flex h-10 w-10 items-center justify-center rounded-2xl bg-emerald-500/15 text-emerald-300">
                <Zap className="h-5 w-5" aria-hidden={true} />
              </div>
              <div className="mt-2 font-heading text-xl font-semibold text-emerald-300">
                {avgSavingsPct !== null ? `${avgSavingsPct.toFixed(0)}%` : "—"}
              </div>
              <div className="text-[11px] text-[#94A3B8]">
                {avgSavingsPct !== null ? "Avg Crash vs Trip" : "Savings Delta"}
              </div>
            </div>
          </div>
        </section>

        {/* Card 2: 2x2 Watched Guard Nodes (like Smart Home 2x2 tiles) */}
        <div className="grid grid-cols-2 gap-3" aria-label="Watched pipeline agents">
          {WATCHED_AGENTS.map(({ id, label, Icon }) => {
            const report = nodeReports[id];
            const stepCalls = timeline.filter((s) => s.node === id).length;
            const calls = report?.call_count ?? stepCalls;
            const totalTrips = culpritMap.get(id) ?? 0;
            const isCulprit = triggeredBy === id;
            const isRunningNow = isBusy && activeNode === id;

            return (
              <div
                key={id}
                className={`bento-card rounded-2xl p-3.5 ${
                  isCulprit
                    ? "border-rose-400/50 bg-rose-500/12"
                    : isRunningNow
                      ? "border-sky-400/60 bg-sky-500/15"
                      : calls > 0
                        ? "border-white/15"
                        : ""
                }`}
              >
                <div className="mb-3 flex items-center justify-between gap-2">
                  <div
                    className={`flex h-8 w-8 items-center justify-center rounded-xl ${
                      isCulprit
                        ? "bg-rose-500/25 text-rose-200"
                        : isRunningNow
                          ? "bg-sky-500/25 text-sky-200"
                          : calls > 0
                            ? "bg-white/12 text-white"
                            : "bg-white/[0.06] text-[#94A3B8]"
                    }`}
                  >
                    {isRunningNow ? (
                      <Loader2 className="h-4 w-4 motion-safe:animate-spin" aria-hidden={true} />
                    ) : (
                      <Icon className="h-4 w-4" aria-hidden={true} />
                    )}
                  </div>
                  <span
                    className={`text-[11px] font-medium ${
                      isCulprit
                        ? "text-rose-300"
                        : isRunningNow
                          ? "text-sky-300"
                          : calls > 0
                            ? "text-emerald-300"
                            : "text-[#94A3B8]"
                    }`}
                  >
                    {isCulprit
                      ? "Tripped"
                      : isRunningNow
                        ? "Running..."
                        : calls > 0
                          ? "Active"
                          : "Idle"}
                  </span>
                </div>
                <div className="font-heading text-sm font-medium text-white">{label}</div>
                <div className="mt-0.5 text-[11px] text-[#94A3B8]">
                  {isRunningNow
                    ? `Step #${activeStepCount + 1} in progress`
                    : calls > 0
                      ? `${calls} calls in trace`
                      : `${totalTrips} lifetime trip${totalTrips === 1 ? "" : "s"}`}
                </div>
              </div>
            );
          })}
        </div>

        {/* Card 3: Output Synthesis Preview (like bottom AC card) */}
        <section
          aria-labelledby="output-preview-heading"
          className="bento-card flex flex-1 flex-col justify-between rounded-3xl p-4"
        >
          <div className="flex items-center justify-between gap-2">
            <h3 id="output-preview-heading" className="font-heading text-sm font-medium text-white">
              {selectedRun?.status === "crashed"
                ? "Crash Diagnostic"
                : selectedRun?.circuit_breaker_triggered
                  ? "Graceful Recovery"
                  : "Answer Output"}
            </h3>
            {selectedRun && <StateBadge value={selectedRun.status} />}
          </div>

          <p className="my-2.5 line-clamp-3 text-xs leading-relaxed text-[#CBD5E1]">
            {selectedRun?.error
              ? selectedRun.error
              : selectedRun?.output
                ? selectedRun.output.replace(/[#*`]/g, "")
                : "Select a trace or run a query to inspect its verified or gracefully recovered output."}
          </p>

          <button
            type="button"
            onClick={() => onNavigateTab("traces")}
            className="inline-flex w-fit cursor-pointer items-center gap-1.5 text-xs font-medium text-white hover:text-emerald-300 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
          >
            <span>Inspect full trace & snapshots</span>
            <ArrowRight className="h-3.5 w-3.5" aria-hidden={true} />
          </button>
        </section>
      </div>

      {/* ── COLUMN 2: Media-Style Execution Bar + Center Circular Loop Dial ────── */}
      <div className="flex flex-col gap-4 lg:col-span-4">
        {/* Card 4: Compact Run Controller (like Smart TV Media card) */}
        <section
          aria-labelledby="quick-controller-heading"
          className="bento-card rounded-3xl p-4"
        >
          <div className="flex items-center justify-between gap-3">
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-2">
                <h3
                  id="quick-controller-heading"
                  className="font-heading text-sm font-medium text-white"
                >
                  {isBusy ? (activePhaseLabel ?? "Executing Pipeline") : "Active Run Control"}
                </h3>
                <span className="truncate rounded-full bg-white/[0.08] px-2 py-0.5 text-[10px] text-[#CBD5E1]">
                  {isBusy ? `${(elapsedMs / 1000).toFixed(1)}s` : modelLabel}
                </span>
              </div>
              <p className="mt-1 truncate text-xs text-[#94A3B8]">
                {isBusy && liveEventLog
                  ? liveEventLog
                  : activeQuery || selectedRun?.query || "Type a query above or pick from Datasets"}
              </p>
            </div>

            <div className="flex shrink-0 items-center gap-2">
              {isStreaming ? (
                <button
                  type="button"
                  onClick={onAbortStream}
                  aria-label="Stop active run stream"
                  className="flex h-10 w-10 cursor-pointer items-center justify-center rounded-full bg-rose-500 text-white transition-transform hover:scale-105 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
                >
                  <Square className="h-4 w-4 fill-current" aria-hidden={true} />
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    disabled={isBusy || !activeQuery.trim()}
                    onClick={onQuickPlay}
                    aria-label={guardEnabled ? "Run query with Circuit Breaker guard" : "Run unprotected baseline"}
                    title={guardEnabled ? "Stream Protected Run" : "Run Unprotected Baseline"}
                    className="flex h-10 w-10 cursor-pointer items-center justify-center rounded-full bg-white text-[#090B10] shadow-md transition-transform hover:scale-105 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Play className="ml-0.5 h-4 w-4 fill-current" aria-hidden={true} />
                  </button>
                  <button
                    type="button"
                    disabled={isBusy || !activeQuery.trim()}
                    onClick={onQuickCompare}
                    aria-label="Compare Baseline vs Circuit Breaker"
                    title="Compare Baseline vs Protected"
                    className="flex h-10 w-10 cursor-pointer items-center justify-center rounded-full border border-white/15 bg-white/[0.07] text-white transition-colors hover:bg-white/[0.15] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <GitCompare className="h-4 w-4" aria-hidden={true} />
                  </button>
                </>
              )}
            </div>
          </div>

          {/* Step progress hairline */}
          <div className="mt-3.5 space-y-1">
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  isBusy && activeStepCount === 0
                    ? "bg-sky-400 motion-safe:animate-pulse"
                    : selectedRun?.status === "crashed"
                      ? "bg-rose-400"
                      : selectedRun?.status === "breaker_triggered"
                        ? "bg-amber-400"
                        : isBusy
                          ? "bg-sky-400"
                          : "bg-emerald-400"
                }`}
                style={{ width: `${Math.max(isBusy || activeStepCount > 0 ? 12 : 0, progressPct)}%` }}
              />
            </div>
            <div className="flex items-center justify-between font-mono-num text-[11px] text-[#94A3B8]">
              <span>
                Step {activeStepCount} / {recursionLimit ?? "—"}
              </span>
              <span>{activeTokens.toLocaleString()} tokens</span>
            </div>
          </div>
        </section>

        {/* Card 5: Hero Similarity Dial */}
        <SimilarityGauge
          peakSimilarity={peakSimilarity}
          measurementsCount={sims.length}
          halfOpenThreshold={halfOpenThreshold}
          openThreshold={openThreshold}
          defaultOpenThreshold={defaultOpenThreshold}
          guardEnabled={guardEnabled}
          statusLabel={statusLabel}
          onToggleGuard={onToggleGuard}
          onStepOpenThreshold={onStepOpenThreshold}
          onResetThresholds={onResetThresholds}
        />
      </div>

      {/* ── COLUMN 3: Smooth Similarity Trajectory + Recent Traces List ───────── */}
      <div className="flex flex-col gap-4 lg:col-span-4">
        {/* Card 6: Clean Trajectory Sparkline */}
        <section
          aria-labelledby="sparkline-card-heading"
          className="bento-card rounded-3xl p-5"
        >
          <div className="mb-2 flex items-start justify-between gap-2">
            <div>
              <h3 id="sparkline-card-heading" className="font-heading text-base font-medium text-white">
                Similarity Curve
              </h3>
              <p className="text-xs text-[#94A3B8]">
                {selectedRun
                  ? `${selectedRun.iterations} steps · ${
                      selectedRun.duration_ms !== null
                        ? `${(selectedRun.duration_ms / 1000).toFixed(1)}s`
                        : "—"
                    }`
                  : "No active trace"}
              </p>
            </div>
            {selectedRun && <StateBadge value={selectedRun.status} />}
          </div>

          <div className="h-32 w-full">
            {sparkData.length === 0 ? (
              <div className="flex h-full items-center justify-center gap-2 rounded-2xl border border-dashed border-white/10 px-3 text-center text-xs text-[#94A3B8]">
                {isBusy && (
                  <Loader2 className="h-3.5 w-3.5 shrink-0 text-sky-300 motion-safe:animate-spin" aria-hidden={true} />
                )}
                <span>
                  {isBusy
                    ? "Collecting step telemetry & turn similarities..."
                    : "Waiting for multi-step similarity points..."}
                </span>
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={sparkData} margin={{ top: 8, right: 6, left: 6, bottom: 2 }}>
                  <defs>
                    <linearGradient id="simAreaGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#34D399" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#34D399" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <YAxis domain={[0.45, 1.02]} hide={true} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#11131C",
                      borderColor: "rgba(255,255,255,0.16)",
                      borderRadius: "12px",
                      fontSize: "12px",
                      color: "#F8FAFC",
                    }}
                    formatter={(value: number, _n, item) => [
                      `${value.toFixed(4)}`,
                      `${item.payload.node} (${item.payload.step})`,
                    ]}
                  />
                  {openThreshold !== undefined && (
                    <ReferenceLine
                      y={openThreshold}
                      stroke="rgba(251,113,133,0.65)"
                      strokeDasharray="4 4"
                    />
                  )}
                  <Area
                    type="monotone"
                    dataKey="similarity"
                    stroke="#F8FAFC"
                    strokeWidth={2.2}
                    fill="url(#simAreaGrad)"
                    dot={{ r: 3, fill: "#F8FAFC", strokeWidth: 0 }}
                    activeDot={{ r: 5, fill: "#34D399", stroke: "#FFFFFF", strokeWidth: 2 }}
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            )}
          </div>
        </section>

        {/* Card 7: Clean Recent Runs List (matches Image 2 Browse card!) */}
        <section
          aria-labelledby="recent-runs-heading"
          className="bento-card flex flex-1 flex-col justify-between rounded-3xl p-5"
        >
          <div>
            <div className="mb-3 flex items-center justify-between">
              <h3 id="recent-runs-heading" className="font-heading text-base font-medium text-white">
                Recent Runs
              </h3>
              <span className="font-mono-num text-xs text-[#94A3B8]">
                {stats?.total_tokens ? `${stats.total_tokens.toLocaleString()} total tok` : ""}
              </span>
            </div>

            {recentFour.length === 0 ? (
              <div className="rounded-2xl border border-dashed border-white/10 p-6 text-center text-xs text-[#94A3B8]">
                No runs recorded in SQLite yet.
              </div>
            ) : (
              <div className="space-y-2">
                {recentFour.map((run) => {
                  const isSelected = run.run_id === selectedRun?.run_id;
                  return (
                    <button
                      key={run.run_id}
                      type="button"
                      onClick={() => onSelectRun(run.run_id)}
                      className={`flex w-full cursor-pointer items-center gap-3 rounded-2xl border p-2.5 text-left transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white ${
                        isSelected
                          ? "border-white/25 bg-white/[0.12]"
                          : "border-transparent bg-white/[0.04] hover:border-white/10 hover:bg-white/[0.08]"
                      }`}
                    >
                      <StatusCircleIcon status={run.status} />
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-xs font-medium text-white">
                          {run.query}
                        </div>
                        <div className="mt-0.5 flex items-center gap-2 font-mono-num text-[11px] text-[#94A3B8]">
                          <span>{run.tokens_used.toLocaleString()} tok</span>
                          <span>·</span>
                          <span>{run.iterations} steps</span>
                          {run.circuit_breaker_source && (
                            <>
                              <span>·</span>
                              <span className="text-amber-300">@{run.circuit_breaker_source}</span>
                            </>
                          )}
                        </div>
                      </div>
                      <Activity
                        className={`h-3.5 w-3.5 shrink-0 ${
                          isSelected ? "text-white" : "text-[#94A3B8]"
                        }`}
                        aria-hidden={true}
                      />
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => onNavigateTab("traces")}
            className="mt-4 flex min-h-[42px] w-full cursor-pointer items-center justify-center rounded-full bg-[#F8FAFC] px-4 py-2 text-xs font-semibold text-[#090B10] transition-colors hover:bg-white/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
          >
            EXPLORE ALL TRACES
          </button>
        </section>
      </div>
    </div>
  );
}
