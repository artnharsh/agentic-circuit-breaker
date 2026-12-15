interface StateBadgeProps {
  value: string | null | undefined;
  size?: "sm" | "md";
}

interface PillStyle {
  label: string;
  classes: string;
  dotColor: string;
}

const PILL_MAP: Record<string, PillStyle> = {
  CLOSED: {
    label: "Healthy",
    classes: "bg-emerald-500/15 text-emerald-200 border-emerald-400/25",
    dotColor: "bg-emerald-400",
  },
  HALF_OPEN: {
    label: "Warning",
    classes: "bg-amber-500/15 text-amber-200 border-amber-400/30",
    dotColor: "bg-amber-400",
  },
  OPEN: {
    label: "Tripped",
    classes: "bg-rose-500/20 text-rose-200 border-rose-400/35",
    dotColor: "bg-rose-400",
  },
  UNREACHED: {
    label: "Idle",
    classes: "bg-white/[0.06] text-slate-300 border-white/10",
    dotColor: "bg-slate-400",
  },
  SYNTHESIS: {
    label: "Synthesis",
    classes: "bg-sky-500/15 text-sky-200 border-sky-400/25",
    dotColor: "bg-sky-400",
  },
  completed: {
    label: "Completed",
    classes: "bg-emerald-500/15 text-emerald-200 border-emerald-400/25",
    dotColor: "bg-emerald-400",
  },
  breaker_triggered: {
    label: "Guard Stopped",
    classes: "bg-amber-500/15 text-amber-200 border-amber-400/30",
    dotColor: "bg-amber-400",
  },
  crashed: {
    label: "Crashed Loop",
    classes: "bg-rose-500/20 text-rose-200 border-rose-400/35",
    dotColor: "bg-rose-400",
  },
  failed: {
    label: "Failed",
    classes: "bg-rose-500/20 text-rose-200 border-rose-400/35",
    dotColor: "bg-rose-400",
  },
  running: {
    label: "Streaming",
    classes: "bg-sky-500/20 text-sky-200 border-sky-400/35",
    dotColor: "bg-sky-400",
  },
};

export function StateBadge({ value, size = "sm" }: StateBadgeProps) {
  const key = value || "CLOSED";
  const cfg = PILL_MAP[key] ?? {
    label: key,
    classes: "bg-white/[0.06] text-slate-200 border-white/15",
    dotColor: "bg-slate-300",
  };

  const sizing =
    size === "md"
      ? "px-3 py-1 text-xs gap-2"
      : "px-2.5 py-0.5 text-[11px] gap-1.5";

  return (
    <span
      className={`inline-flex items-center whitespace-nowrap rounded-full border font-medium ${sizing} ${cfg.classes}`}
      aria-label={`Status: ${cfg.label}`}
    >
      <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${cfg.dotColor}`} aria-hidden={true} />
      <span>{cfg.label}</span>
    </span>
  );
}
