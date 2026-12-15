import { GitCompare, Loader2, Play, ShieldOff } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  CompareResponse,
  DetectionMode,
  EngineConfig,
  ResearchMode,
  RunStatsResponse,
} from "../services/api";
import { StateBadge } from "./StateBadge";

interface CompareViewProps {
  query: string;
  researchMode: ResearchMode;
  detectionMode: DetectionMode;
  halfOpenThreshold: number | undefined;
  openThreshold: number | undefined;
  similarityWindow: number | undefined;
  recursionLimit: number | undefined;
  enableHalfOpen: boolean;
  includeExactMatch: boolean;
  engineConfig: EngineConfig | null;
  comparison: CompareResponse | null;
  stats: RunStatsResponse | null;
  isBusy: boolean;
  activePhaseLabel?: string | null;
  elapsedMs?: number;
  onChangeQuery: (q: string) => void;
  onChangeResearchMode: (m: ResearchMode) => void;
  onChangeDetectionMode: (m: DetectionMode) => void;
  onChangeHalfOpen: (v: number | undefined) => void;
  onChangeOpen: (v: number | undefined) => void;
  onChangeWindow: (v: number | undefined) => void;
  onChangeRecursion: (v: number | undefined) => void;
  onChangeEnableHalfOpen: (v: boolean) => void;
  onChangeIncludeExactMatch: (v: boolean) => void;
  onRunCompare: () => void;
  onRunBaseline: () => void;
  onStreamProtected: () => void;
}

export function CompareView({
  query,
  researchMode,
  detectionMode,
  halfOpenThreshold,
  openThreshold,
  similarityWindow,
  recursionLimit,
  enableHalfOpen,
  includeExactMatch,
  engineConfig,
  comparison,
  stats,
  isBusy,
  activePhaseLabel,
  elapsedMs = 0,
  onChangeQuery,
  onChangeResearchMode,
  onChangeDetectionMode,
  onChangeHalfOpen,
  onChangeOpen,
  onChangeWindow,
  onChangeRecursion,
  onChangeEnableHalfOpen,
  onChangeIncludeExactMatch,
  onRunCompare,
  onRunBaseline,
  onStreamProtected,
}: CompareViewProps) {
  const barData = comparison
    ? [
        {
          name: "Baseline",
          prompt: comparison.baseline.prompt_tokens,
          completion: comparison.baseline.completion_tokens,
        },
        ...(comparison.exact_match
          ? [
              {
                name: "Exact-Match",
                prompt: comparison.exact_match.prompt_tokens,
                completion: comparison.exact_match.completion_tokens,
              },
            ]
          : []),
        {
          name: "Circuit Breaker",
          prompt: comparison.protected.prompt_tokens,
          completion: comparison.protected.completion_tokens,
        },
      ]
    : [];

  const totalTrips = (stats?.culprit_counts ?? []).reduce((a, b) => a + b.count, 0);

  return (
    <div className="space-y-4">
      {/* Experiment Tuning & Launch Card */}
      <section className="bento-card rounded-3xl p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-heading text-lg font-medium text-white">
              Baseline vs. Guard Experiments
            </h2>
            <p className="text-xs text-[#94A3B8]">
              Configure engine parameters and run controlled A/B or 3-arm comparisons
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={isBusy || !query.trim()}
              onClick={onStreamProtected}
              className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-semibold text-[#090B10] transition-colors hover:bg-white/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white disabled:opacity-40"
            >
              <Play className="h-3.5 w-3.5 fill-current" aria-hidden={true} />
              Stream Protected
            </button>
            <button
              type="button"
              disabled={isBusy || !query.trim()}
              onClick={onRunBaseline}
              className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-full border border-rose-400/35 bg-rose-500/15 px-4 py-2 text-xs font-medium text-rose-200 transition-colors hover:bg-rose-500/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white disabled:opacity-40"
            >
              <ShieldOff className="h-3.5 w-3.5" aria-hidden={true} />
              Run Baseline Only
            </button>
            <button
              type="button"
              disabled={isBusy || !query.trim()}
              onClick={onRunCompare}
              className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-full border border-white/15 bg-white/[0.08] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-white/[0.15] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white disabled:opacity-40"
            >
              <GitCompare className="h-3.5 w-3.5" aria-hidden={true} />
              Run Side-by-Side
            </button>
          </div>
        </div>

        <label className="mb-4 block">
          <span className="sr-only">Experiment prompt</span>
          <textarea
            rows={2}
            value={query}
            disabled={isBusy}
            onChange={(e) => onChangeQuery(e.target.value)}
            placeholder="Enter a multi-agent query for baseline vs guard comparison..."
            className="w-full rounded-2xl border border-white/12 bg-black/35 px-3.5 py-2.5 text-sm text-white placeholder-[#94A3B8]/60 focus:border-white/35 focus:outline-none"
          />
        </label>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <label className="space-y-1 text-xs">
            <span className="block text-[#94A3B8]">Research Source</span>
            <select
              value={researchMode}
              onChange={(e) => onChangeResearchMode(e.target.value as ResearchMode)}
              className="w-full rounded-xl border border-white/12 bg-black/40 px-3 py-2 text-white focus:border-white/35 focus:outline-none"
            >
              <option value="web">Live Web (DuckDuckGo / Wiki / arXiv)</option>
              <option value="rag">Isolated RAG / Uploaded Corpus</option>
              <option value="auto">Server Default</option>
            </select>
          </label>

          <label className="space-y-1 text-xs">
            <span className="block text-[#94A3B8]">Detection Mode</span>
            <select
              value={detectionMode}
              onChange={(e) => onChangeDetectionMode(e.target.value as DetectionMode)}
              className="w-full rounded-xl border border-white/12 bg-black/40 px-3 py-2 text-white focus:border-white/35 focus:outline-none"
            >
              <option value="semantic">Semantic Cosine FSM</option>
              <option value="exact_match">Exact-Match Baseline</option>
            </select>
          </label>

          <div className="space-y-1 text-xs">
            <span className="block text-[#94A3B8]">HALF_OPEN / OPEN</span>
            <div className="flex gap-2">
              <input
                type="number"
                aria-label="Half open threshold"
                step="0.01"
                min="0.5"
                max="0.98"
                value={halfOpenThreshold ?? ""}
                placeholder={engineConfig ? String(engineConfig.similarity_half_open) : "—"}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  onChangeHalfOpen(Number.isFinite(v) ? v : undefined);
                }}
                className="w-full rounded-xl border border-white/12 bg-black/40 px-3 py-2 font-mono-num text-white focus:border-white/35 focus:outline-none"
              />
              <input
                type="number"
                aria-label="Open threshold"
                step="0.01"
                min="0.6"
                max="1.0"
                value={openThreshold ?? ""}
                placeholder={engineConfig ? String(engineConfig.similarity_open) : "—"}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  onChangeOpen(Number.isFinite(v) ? v : undefined);
                }}
                className="w-full rounded-xl border border-white/12 bg-black/40 px-3 py-2 font-mono-num text-white focus:border-white/35 focus:outline-none"
              />
            </div>
          </div>

          <div className="space-y-1 text-xs">
            <span className="block text-[#94A3B8]">Window (W) / Recursion Limit</span>
            <div className="flex gap-2">
              <input
                type="number"
                aria-label="Window W"
                min="1"
                max="5"
                value={similarityWindow ?? ""}
                placeholder={engineConfig ? String(engineConfig.similarity_window) : "—"}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  onChangeWindow(Number.isFinite(v) ? v : undefined);
                }}
                className="w-full rounded-xl border border-white/12 bg-black/40 px-3 py-2 font-mono-num text-white focus:border-white/35 focus:outline-none"
              />
              <input
                type="number"
                aria-label="Recursion limit"
                min="4"
                max="60"
                value={recursionLimit ?? ""}
                placeholder={engineConfig ? String(engineConfig.recursion_limit) : "—"}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  onChangeRecursion(Number.isFinite(v) ? v : undefined);
                }}
                className="w-full rounded-xl border border-white/12 bg-black/40 px-3 py-2 font-mono-num text-white focus:border-white/35 focus:outline-none"
              />
            </div>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap gap-5 text-xs text-[#CBD5E1]">
          <label className="flex cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              checked={enableHalfOpen}
              onChange={(e) => onChangeEnableHalfOpen(e.target.checked)}
              className="h-4 w-4 rounded border-white/25 bg-black/50 accent-emerald-400"
            />
            <span>Enable 2-stage HALF_OPEN warning before breaking</span>
          </label>

          <label className="flex cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              checked={includeExactMatch}
              onChange={(e) => onChangeIncludeExactMatch(e.target.checked)}
              className="h-4 w-4 rounded border-white/25 bg-black/50 accent-sky-400"
            />
            <span>Include Exact-Match 3rd comparison arm</span>
          </label>
        </div>
      </section>

      {/* Bottom Bento Split: Arm Token Chart + Culprit Breakdown */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <section className="bento-card rounded-3xl p-5 lg:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-heading text-base font-medium text-white">
                Token Cost Comparison
              </h3>
              <p className="text-xs text-[#94A3B8]">
                {isBusy
                  ? `${activePhaseLabel ?? "Streaming arms..."} · ${(elapsedMs / 1000).toFixed(1)}s`
                  : comparison
                    ? `Saved ${comparison.tokens_saved.toLocaleString()} tokens (${comparison.tokens_saved_pct.toFixed(1)}%)`
                    : "Run a side-by-side comparison to see baseline vs protected savings"}
              </p>
            </div>
          </div>

          <div className="h-56 w-full">
            {barData.length === 0 ? (
              <div className="flex h-full items-center justify-center gap-2 rounded-2xl border border-dashed border-white/10 px-4 text-center text-xs text-[#94A3B8]">
                {isBusy && (
                  <Loader2 className="h-4 w-4 shrink-0 text-sky-300 motion-safe:animate-spin" aria-hidden={true} />
                )}
                <span>
                  {isBusy
                    ? `${activePhaseLabel ?? "Executing live arm stream..."}`
                    : "Click “Run Side-by-Side” above to compare runs on your active LLM provider."}
                </span>
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={barData} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="rgba(255,255,255,0.06)" strokeDasharray="3 3" />
                  <XAxis dataKey="name" stroke="#94A3B8" tick={{ fontSize: 11, fill: "#F8FAFC" }} />
                  <YAxis stroke="#94A3B8" tick={{ fontSize: 11, fill: "#94A3B8" }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#11131C",
                      borderColor: "rgba(255,255,255,0.16)",
                      borderRadius: "12px",
                      fontSize: "12px",
                      color: "#F8FAFC",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "11px", color: "#CBD5E1" }} />
                  <Bar
                    dataKey="prompt"
                    name="Prompt Tokens"
                    stackId="a"
                    fill="#60A5FA"
                    isAnimationActive={false}
                  />
                  <Bar
                    dataKey="completion"
                    name="Completion / Thinking"
                    stackId="a"
                    fill="#34D399"
                    radius={[4, 4, 0, 0]}
                    isAnimationActive={false}
                  />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>

          {comparison && (
            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-3">
              {[
                { label: "Baseline", run: comparison.baseline },
                ...(comparison.exact_match
                  ? [{ label: "Exact-Match", run: comparison.exact_match }]
                  : []),
                { label: "Circuit Breaker", run: comparison.protected },
              ].map((arm) => (
                <div
                  key={arm.label}
                  className="rounded-2xl border border-white/10 bg-white/[0.04] p-3 text-xs"
                >
                  <div className="mb-1 flex items-center justify-between">
                    <span className="font-medium text-white">{arm.label}</span>
                    <StateBadge value={arm.run.status} />
                  </div>
                  <div className="font-mono-num text-[#CBD5E1]">
                    {(arm.run.tokens_used ?? 0).toLocaleString()} tok · {arm.run.iterations} steps
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="bento-card rounded-3xl p-5 lg:col-span-5">
          <h3 className="font-heading text-base font-medium text-white">
            SQLite Culprit Breakdown
          </h3>
          <p className="mb-4 text-xs text-[#94A3B8]">
            {totalTrips > 0
              ? `Which agent triggered ${totalTrips} recorded loop interruptions`
              : "No circuit breaker interruptions logged yet"}
          </p>

          <div className="space-y-3">
            {(stats?.culprit_counts ?? []).length === 0 ? (
              <div className="rounded-2xl border border-dashed border-white/10 p-6 text-center text-xs text-[#94A3B8]">
                Run a thrashing query to populate node localization data.
              </div>
            ) : (
              (stats?.culprit_counts ?? []).map((item) => {
                const pct = totalTrips > 0 ? (item.count / totalTrips) * 100 : 0;
                return (
                  <div key={item.node} className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium capitalize text-white">{item.node}</span>
                      <span className="font-mono-num text-[#CBD5E1]">
                        {item.count} ({pct.toFixed(0)}%)
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-white/[0.08]">
                      <div
                        className="h-full rounded-full bg-amber-400"
                        style={{ width: `${Math.max(6, pct)}%` }}
                      />
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
