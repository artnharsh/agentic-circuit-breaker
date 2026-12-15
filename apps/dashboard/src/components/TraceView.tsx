import { useState } from "react";
import { ChevronDown, ChevronRight, Loader2, RefreshCw } from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  IterationStep,
  RunResponse,
  RunStatus,
  RunSummaryItem,
} from "../services/api";
import { StateBadge } from "./StateBadge";

interface TraceViewProps {
  runs: RunSummaryItem[];
  totalPersistedRuns: number | null;
  selectedRun: RunResponse | null;
  liveTimeline: IterationStep[];
  activeNode?: string | null;
  isStreaming: boolean;
  isLoadingHistory: boolean;
  halfOpenThreshold: number | undefined;
  openThreshold: number | undefined;
  onSelectRun: (runId: string) => void;
  onRefresh: () => void;
}

export function TraceView({
  runs,
  totalPersistedRuns,
  selectedRun,
  liveTimeline,
  activeNode,
  isStreaming,
  isLoadingHistory,
  halfOpenThreshold,
  openThreshold,
  onSelectRun,
  onRefresh,
}: TraceViewProps) {
  const [filter, setFilter] = useState<RunStatus | "all">("all");
  const [expanded, setExpanded] = useState<Record<number, boolean>>({});

  const filteredRuns =
    filter === "all" ? runs : runs.filter((r) => r.status === filter);
  const timeline = isStreaming ? liveTimeline : (selectedRun?.timeline ?? []);
  const simData = timeline
    .filter((s) => s.similarity !== null)
    .map((s) => ({
      stepLabel: `#${s.step} ${s.node.slice(0, 4)}`,
      node: s.node,
      similarity: Number((s.similarity ?? 0).toFixed(4)),
      state: String(s.breaker_state ?? "CLOSED"),
    }));

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      {/* Left Run Selector */}
      <section
        aria-labelledby="trace-history-heading"
        className="bento-card flex flex-col rounded-3xl p-4 lg:col-span-4"
      >
        <div className="mb-3 flex items-center justify-between gap-2">
          <div>
            <h2 id="trace-history-heading" className="font-heading text-base font-medium text-white">
              Recorded Runs ({filteredRuns.length})
            </h2>
            <p className="text-[11px] text-[#94A3B8]">
              {totalPersistedRuns !== null
                ? `${totalPersistedRuns.toLocaleString()} persisted in SQLite`
                : "SQLite trace archive"}
            </p>
          </div>
          <button
            type="button"
            onClick={onRefresh}
            disabled={isLoadingHistory}
            aria-label="Refresh recorded runs"
            className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-full border border-white/12 bg-white/[0.06] text-[#CBD5E1] transition-colors hover:bg-white/[0.14] hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white disabled:opacity-40"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${isLoadingHistory ? "animate-spin" : ""}`}
              aria-hidden={true}
            />
          </button>
        </div>

        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Filter traces">
          {(
            [
              { key: "all", label: "All" },
              { key: "breaker_triggered", label: "Stopped" },
              { key: "crashed", label: "Crashed" },
              { key: "completed", label: "Completed" },
            ] as const
          ).map((tab) => (
            <button
              key={tab.key}
              type="button"
              onClick={() => setFilter(tab.key)}
              aria-pressed={filter === tab.key}
              className={`cursor-pointer rounded-full px-3 py-1 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white ${
                filter === tab.key
                  ? "bg-white text-[#090B10]"
                  : "bg-white/[0.06] text-[#CBD5E1] hover:bg-white/[0.12]"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="max-h-[560px] flex-1 space-y-2 overflow-y-auto pr-1">
          {filteredRuns.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-white/10 p-5 text-center text-xs text-[#94A3B8]">
              No traces match this filter.
            </div>
          ) : (
            filteredRuns.map((run) => {
              const selected = run.run_id === selectedRun?.run_id;
              return (
                <button
                  key={run.run_id}
                  type="button"
                  onClick={() => onSelectRun(run.run_id)}
                  className={`w-full cursor-pointer rounded-2xl border p-3 text-left transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white ${
                    selected
                      ? "border-white/30 bg-white/[0.12]"
                      : "border-transparent bg-white/[0.04] hover:border-white/10 hover:bg-white/[0.08]"
                  }`}
                >
                  <div className="mb-1.5 flex items-center justify-between gap-2">
                    <StateBadge value={run.status} />
                    <span className="truncate font-mono-num text-[11px] text-[#94A3B8]">
                      {run.llm_model ?? run.llm_provider ?? "mock"}
                    </span>
                  </div>
                  <p className="line-clamp-2 text-xs font-medium leading-relaxed text-white">
                    {run.query}
                  </p>
                  <div className="mt-2 flex items-center justify-between font-mono-num text-[11px] text-[#94A3B8]">
                    <span>{run.tokens_used.toLocaleString()} tok</span>
                    <span>{run.iterations} steps</span>
                    {run.circuit_breaker_source && (
                      <span className="text-amber-300">@{run.circuit_breaker_source}</span>
                    )}
                  </div>
                </button>
              );
            })
          )}
        </div>
      </section>

      {/* Right Detail View */}
      <div className="flex flex-col gap-4 lg:col-span-8">
        {/* Trajectory Chart + Final Answer */}
        <section className="bento-card rounded-3xl p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-heading text-base font-medium text-white">
                Step Similarity & Recovery Output
              </h3>
              <p className="text-xs text-[#94A3B8]">
                {selectedRun
                  ? `Trace ${selectedRun.run_id.slice(0, 8)} · ${selectedRun.iterations} steps · ${(selectedRun.tokens_used ?? 0).toLocaleString()} tokens`
                  : "Select any trace on the left"}
              </p>
            </div>
            {selectedRun && <StateBadge value={selectedRun.status} size="md" />}
          </div>

          <div className="h-44 w-full">
            {simData.length === 0 ? (
              <div className="flex h-full items-center justify-center rounded-2xl border border-dashed border-white/10 text-xs text-[#94A3B8]">
                No multi-turn similarity comparisons in this trace.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={simData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                  <defs>
                    <linearGradient id="traceAreaGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#60A5FA" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#60A5FA" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke="rgba(255,255,255,0.06)" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="stepLabel"
                    stroke="#94A3B8"
                    tick={{ fontSize: 10, fill: "#94A3B8" }}
                  />
                  <YAxis
                    domain={[0.45, 1.02]}
                    stroke="#94A3B8"
                    tick={{ fontSize: 10, fill: "#94A3B8" }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#11131C",
                      borderColor: "rgba(255,255,255,0.16)",
                      borderRadius: "12px",
                      fontSize: "12px",
                      color: "#F8FAFC",
                    }}
                  />
                  {halfOpenThreshold !== undefined && (
                    <ReferenceLine
                      y={halfOpenThreshold}
                      stroke="#FBBF24"
                      strokeDasharray="4 4"
                    />
                  )}
                  {openThreshold !== undefined && (
                    <ReferenceLine
                      y={openThreshold}
                      stroke="#FB7185"
                      strokeDasharray="4 4"
                    />
                  )}
                  <Area
                    type="monotone"
                    dataKey="similarity"
                    stroke="#93C5FD"
                    strokeWidth={2}
                    fill="url(#traceAreaGrad)"
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            )}
          </div>

          {selectedRun && (selectedRun.output || selectedRun.error) && (
            <div className="mt-4 rounded-2xl border border-white/10 bg-black/30 p-3.5">
              <div className="mb-1.5 text-xs font-medium text-[#CBD5E1]">
                {selectedRun.error
                  ? "Crash Report"
                  : selectedRun.circuit_breaker_triggered
                    ? "Graceful Forced Summary"
                    : "Final Answer"}
              </div>
              <pre
                className={`max-h-40 overflow-auto whitespace-pre-wrap text-xs leading-relaxed ${
                  selectedRun.error ? "text-rose-200" : "text-[#F8FAFC]"
                }`}
              >
                {selectedRun.error ?? selectedRun.output}
              </pre>
            </div>
          )}
        </section>

        {/* Expandable Step Inspection */}
        <section className="bento-card rounded-3xl p-5">
          <div className="mb-3 flex items-center justify-between gap-2">
            <h3 className="font-heading text-base font-medium text-white">
              Execution Steps ({timeline.length})
            </h3>
            {isStreaming && activeNode && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-400/35 bg-sky-500/15 px-3 py-1 text-xs font-medium capitalize text-sky-200">
                <Loader2 className="h-3 w-3 motion-safe:animate-spin" aria-hidden={true} />
                {activeNode} running...
              </span>
            )}
          </div>
          {timeline.length === 0 && !isStreaming ? (
            <div className="rounded-2xl border border-dashed border-white/10 p-6 text-center text-xs text-[#94A3B8]">
              Select a run or trigger an execution to inspect every node snapshot.
            </div>
          ) : (
            <div className="max-h-[340px] space-y-2 overflow-y-auto pr-1">
              {isStreaming && activeNode && (
                <div className="flex items-center justify-between rounded-2xl border border-sky-400/35 bg-sky-500/12 px-3.5 py-2.5 text-xs">
                  <div className="flex items-center gap-2.5">
                    <Loader2 className="h-3.5 w-3.5 text-sky-300 motion-safe:animate-spin" aria-hidden={true} />
                    <span className="font-mono-num text-[#94A3B8]">
                      #{timeline.length + 1}
                    </span>
                    <span className="font-semibold capitalize text-white">
                      {activeNode}
                    </span>
                  </div>
                  <span className="text-sky-200">Calling model / tools...</span>
                </div>
              )}
              {timeline.map((step) => {
                const isOpen = !!expanded[step.step];
                return (
                  <div
                    key={`${step.step}-${step.node}`}
                    className="overflow-hidden rounded-2xl border border-white/10 bg-white/[0.04]"
                  >
                    <button
                      type="button"
                      onClick={() =>
                        setExpanded((prev) => ({ ...prev, [step.step]: !prev[step.step] }))
                      }
                      aria-expanded={isOpen}
                      className="flex w-full cursor-pointer flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 text-left hover:bg-white/[0.06] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
                    >
                      <div className="flex items-center gap-2.5">
                        {isOpen ? (
                          <ChevronDown className="h-4 w-4 text-[#94A3B8]" aria-hidden={true} />
                        ) : (
                          <ChevronRight className="h-4 w-4 text-[#94A3B8]" aria-hidden={true} />
                        )}
                        <span className="font-mono-num text-xs text-[#94A3B8]">
                          #{step.step}
                        </span>
                        <span className="text-xs font-semibold capitalize text-white">
                          {step.node}
                        </span>
                        <StateBadge value={step.breaker_state} />
                      </div>

                      <div className="flex items-center gap-3 font-mono-num text-xs text-[#CBD5E1]">
                        <span>
                          sim:{" "}
                          {step.similarity !== null ? step.similarity.toFixed(3) : "—"}
                        </span>
                        <span className="text-emerald-300">
                          {step.total_tokens.toLocaleString()} tok
                        </span>
                      </div>
                    </button>

                    {isOpen && (
                      <div className="grid grid-cols-1 gap-3 border-t border-white/10 bg-black/35 p-3 text-xs md:grid-cols-2">
                        <div>
                          <div className="mb-1 text-[11px] font-medium text-[#94A3B8]">
                            Input Snapshot
                          </div>
                          <pre className="max-h-36 overflow-auto whitespace-pre-wrap rounded-xl bg-black/40 p-2.5 font-mono-num text-[11px] text-[#CBD5E1]">
                            {step.input_text || "(empty)"}
                          </pre>
                        </div>
                        <div>
                          <div className="mb-1 text-[11px] font-medium text-[#94A3B8]">
                            Output Snapshot
                          </div>
                          <pre className="max-h-36 overflow-auto whitespace-pre-wrap rounded-xl bg-black/40 p-2.5 font-mono-num text-[11px] text-white">
                            {step.output_text || "(empty)"}
                          </pre>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
