import { Minus, Plus, RotateCcw } from "lucide-react";

interface SimilarityGaugeProps {
  /** Highest observed cosine similarity for the active/selected run (0..1), or null if unavailable. */
  peakSimilarity: number | null;
  /** Number of similarity measurements recorded in the active trace. */
  measurementsCount: number;
  /** Configured HALF_OPEN threshold from engine .env or user override. */
  halfOpenThreshold: number | undefined;
  /** Configured OPEN threshold from engine .env or user override. */
  openThreshold: number | undefined;
  /** Default OPEN threshold from engine .env for dirty-state detection. */
  defaultOpenThreshold: number | undefined;
  /** Whether Circuit Breaker guard mode is enabled for quick runs. */
  guardEnabled: boolean;
  /** Current run status or breaker state summary label. */
  statusLabel: string;
  onToggleGuard: (enabled: boolean) => void;
  onStepOpenThreshold: (nextValue: number) => void;
  onResetThresholds: () => void;
}

function polarToCartesian(cx: number, cy: number, r: number, angleDeg: number) {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return {
    x: cx + r * Math.cos(rad),
    y: cy + r * Math.sin(rad),
  };
}

function describeArc(cx: number, cy: number, r: number, startAngle: number, endAngle: number) {
  const start = polarToCartesian(cx, cy, r, endAngle);
  const end = polarToCartesian(cx, cy, r, startAngle);
  const largeArc = endAngle - startAngle <= 180 ? "0" : "1";
  return `M ${start.x} ${start.y} A ${r} ${r} 0 ${largeArc} 0 ${end.x} ${end.y}`;
}

export function SimilarityGauge({
  peakSimilarity,
  measurementsCount,
  halfOpenThreshold,
  openThreshold,
  defaultOpenThreshold,
  guardEnabled,
  statusLabel,
  onToggleGuard,
  onStepOpenThreshold,
  onResetThresholds,
}: SimilarityGaugeProps) {
  const minVal = 0.5;
  const maxVal = 1.0;

  const toRatio = (v: number) => Math.max(0, Math.min(1, (v - minVal) / (maxVal - minVal)));
  // Sweep from 225deg (bottom-left) clockwise across top (360/0) to 135deg (bottom-right) => 270deg span
  const START_DEG = 225;
  const SWEEP_DEG = 270;
  const toAngle = (v: number) => START_DEG + toRatio(v) * SWEEP_DEG;

  const clampedPeak = peakSimilarity !== null ? Math.max(minVal, Math.min(maxVal, peakSimilarity)) : null;
  const peakAngle = clampedPeak !== null ? toAngle(clampedPeak) : START_DEG;

  const halfOpenAngle = halfOpenThreshold !== undefined ? toAngle(halfOpenThreshold) : null;
  const openAngle = openThreshold !== undefined ? toAngle(openThreshold) : null;

  const cx = 130;
  const cy = 128;
  const radius = 92;

  const trackPath = describeArc(cx, cy, radius, START_DEG, START_DEG + SWEEP_DEG);
  const valuePath =
    clampedPeak !== null && peakAngle > START_DEG + 1
      ? describeArc(cx, cy, radius, START_DEG, peakAngle)
      : "";

  const isTripped =
    peakSimilarity !== null && openThreshold !== undefined && peakSimilarity >= openThreshold;
  const isWarning =
    !isTripped &&
    peakSimilarity !== null &&
    halfOpenThreshold !== undefined &&
    peakSimilarity >= halfOpenThreshold;

  const activeStroke = isTripped
    ? "#FB7185"
    : isWarning
      ? "#FBBF24"
      : "#34D399";

  const knobPos = clampedPeak !== null ? polarToCartesian(cx, cy, radius, peakAngle) : null;
  const hoPos = halfOpenAngle !== null ? polarToCartesian(cx, cy, radius, halfOpenAngle) : null;
  const openPos = openAngle !== null ? polarToCartesian(cx, cy, radius, openAngle) : null;

  const isModified =
    openThreshold !== undefined &&
    defaultOpenThreshold !== undefined &&
    Math.abs(openThreshold - defaultOpenThreshold) > 0.001;

  return (
    <section
      aria-labelledby="similarity-gauge-title"
      className="bento-card flex h-full flex-col justify-between rounded-3xl p-5"
    >
      {/* Top Row: Clean Title + Guard Protection Toggle Switch */}
      <div className="flex items-center justify-between gap-2">
        <div>
          <h3 id="similarity-gauge-title" className="font-heading text-base font-medium text-white">
            Loop Guard Dial
          </h3>
          <p className="text-xs text-[#94A3B8]">
            {measurementsCount > 0
              ? `${measurementsCount} similarity check${measurementsCount === 1 ? "" : "s"}`
              : "Awaiting ≥ 2 turns on watched node"}
          </p>
        </div>

        <button
          type="button"
          role="switch"
          aria-checked={guardEnabled}
          aria-label="Toggle Circuit Breaker Guard"
          onClick={() => onToggleGuard(!guardEnabled)}
          className={`relative inline-flex h-7 w-12 shrink-0 cursor-pointer items-center rounded-full border transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white ${
            guardEnabled
              ? "border-emerald-400/50 bg-emerald-400/25"
              : "border-white/15 bg-white/10"
          }`}
        >
          <span
            className={`inline-block h-5 w-5 transform rounded-full bg-white shadow-md transition-transform ${
              guardEnabled ? "translate-x-6" : "translate-x-1"
            }`}
          />
        </button>
      </div>

      {/* Center Radial Gauge & Bright Focal Medallion */}
      <div className="relative my-2 flex flex-col items-center justify-center">
        <svg
          viewBox="0 0 260 225"
          className="h-52 w-full max-w-[260px] overflow-visible"
          role="img"
          aria-label={
            peakSimilarity !== null
              ? `Peak cosine similarity ${peakSimilarity.toFixed(3)}, status ${statusLabel}`
              : `No cosine similarity measured yet, guard threshold ${openThreshold ?? "unset"}`
          }
        >
          {/* Side scale labels */}
          <text
            x="24"
            y="196"
            fill="#94A3B8"
            fontSize="10"
            fontFamily="JetBrains Mono, monospace"
          >
            0.50
          </text>
          <text
            x="208"
            y="196"
            fill="#94A3B8"
            fontSize="10"
            fontFamily="JetBrains Mono, monospace"
          >
            1.00
          </text>

          {/* Inactive Arc Track */}
          <path
            d={trackPath}
            fill="none"
            stroke="rgba(255,255,255,0.14)"
            strokeWidth="10"
            strokeLinecap="round"
          />

          {/* Active Cosine Similarity Arc */}
          {valuePath && (
            <path
              d={valuePath}
              fill="none"
              stroke={activeStroke}
              strokeWidth="10"
              strokeLinecap="round"
            />
          )}

          {/* Configured HALF_OPEN Threshold Marker */}
          {hoPos && (
            <g>
              <circle cx={hoPos.x} cy={hoPos.y} r="4.5" fill="#FBBF24" stroke="#090B10" strokeWidth="1.5" />
            </g>
          )}

          {/* Configured OPEN Threshold Marker */}
          {openPos && (
            <g>
              <circle cx={openPos.x} cy={openPos.y} r="4.5" fill="#FB7185" stroke="#090B10" strokeWidth="1.5" />
            </g>
          )}

          {/* Active Peak Similarity Knob */}
          {knobPos && (
            <circle
              cx={knobPos.x}
              cy={knobPos.y}
              r="7.5"
              fill="#FFFFFF"
              stroke={activeStroke}
              strokeWidth="2.5"
            />
          )}
        </svg>

        {/* Bright Center Medallion matching Reference 4 */}
        <div className="pointer-events-none absolute top-[54%] flex h-[126px] w-[126px] -translate-y-1/2 flex-col items-center justify-center rounded-full bg-[#F8FAFC] text-[#090B10] shadow-[0_14px_40px_rgba(0,0,0,0.55)]">
          <span className="font-heading text-3xl font-bold tracking-tight">
            {peakSimilarity !== null ? peakSimilarity.toFixed(3) : "—"}
          </span>
          <span className="mt-0.5 text-[11px] font-semibold text-slate-600">
            {statusLabel}
          </span>
        </div>
      </div>

      {/* Bottom Interactive Threshold Stepper (matches Reference 4 minus / plus pills) */}
      <div className="space-y-3">
        <div className="flex items-center justify-center gap-2 text-[11px] text-[#CBD5E1]">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-white/[0.06] px-2.5 py-1">
            <span className="h-2 w-2 rounded-full bg-amber-400" />
            Warn {halfOpenThreshold !== undefined ? halfOpenThreshold.toFixed(2) : "—"}
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-white/[0.06] px-2.5 py-1">
            <span className="h-2 w-2 rounded-full bg-rose-400" />
            Trip {openThreshold !== undefined ? openThreshold.toFixed(2) : "—"}
          </span>
          {isModified && (
            <button
              type="button"
              onClick={onResetThresholds}
              aria-label="Reset thresholds to backend config defaults"
              className="inline-flex cursor-pointer items-center gap-1 rounded-full bg-white/10 px-2 py-1 text-[10px] font-medium text-white hover:bg-white/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
            >
              <RotateCcw className="h-2.5 w-2.5" aria-hidden={true} />
              Reset
            </button>
          )}
        </div>

        <div className="flex items-center justify-center gap-4">
          <button
            type="button"
            disabled={openThreshold === undefined || openThreshold <= 0.65}
            aria-label="Decrease OPEN similarity threshold by 0.01"
            onClick={() => {
              if (openThreshold !== undefined) {
                onStepOpenThreshold(Number((Math.max(0.65, openThreshold - 0.01)).toFixed(2)));
              }
            }}
            className="flex h-11 w-14 cursor-pointer items-center justify-center rounded-full border border-white/12 bg-white/[0.07] text-white transition-colors hover:bg-white/[0.15] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Minus className="h-4 w-4" aria-hidden={true} />
          </button>

          <button
            type="button"
            disabled={openThreshold === undefined || openThreshold >= 0.99}
            aria-label="Increase OPEN similarity threshold by 0.01"
            onClick={() => {
              if (openThreshold !== undefined) {
                onStepOpenThreshold(Number((Math.min(0.99, openThreshold + 0.01)).toFixed(2)));
              }
            }}
            className="flex h-11 w-14 cursor-pointer items-center justify-center rounded-full border border-white/12 bg-white/[0.07] text-white transition-colors hover:bg-white/[0.15] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Plus className="h-4 w-4" aria-hidden={true} />
          </button>
        </div>
      </div>
    </section>
  );
}
