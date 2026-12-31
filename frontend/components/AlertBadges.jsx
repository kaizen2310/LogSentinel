import { CATEGORY_META, SEVERITY_META } from "@/lib/constants";

export function SeverityBadge({ severity }) {
  const meta = SEVERITY_META[severity] || SEVERITY_META.Low;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${meta.badge}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${meta.dot}`} />
      {severity}
    </span>
  );
}

export function CategoryBadge({ category, confidence }) {
  const meta = CATEGORY_META[category] || CATEGORY_META.novel_unknown;
  const pct =
    typeof confidence === "number" ? `${Math.round(confidence * 100)}%` : null;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-mono ${meta.badge}`}
      title={meta.label}
    >
      <span>{category}</span>
      {pct !== null && (
        <span className="border-l border-current/25 pl-1.5 opacity-90">{pct}</span>
      )}
    </span>
  );
}

export function ErrorSplitBar({ pointError = 0, seqError = 0 }) {
  const total = pointError + seqError || 1;
  const pointPct = Math.round((pointError / total) * 100);
  const seqPct = 100 - pointPct;

  return (
    <div className="min-w-[140px]">
      <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 mb-1">
        <span className="text-cyan-300">P: {pointError.toFixed(2)}</span>
        <span className="text-violet-300">S: {seqError.toFixed(2)}</span>
      </div>
      <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className="bg-cyan-400 transition-all"
          style={{ width: `${pointPct}%` }}
          title={`point_error: ${pointError.toFixed(3)}`}
        />
        <div
          className="bg-violet-400 transition-all"
          style={{ width: `${seqPct}%` }}
          title={`seq_error: ${seqError.toFixed(3)}`}
        />
      </div>
    </div>
  );
}

export function KpiCard({ title, value, subtitle, icon: Icon, accent = "cyan" }) {
  const accents = {
    cyan: "text-cyan-400 bg-cyan-500/10 border-cyan-500/20",
    rose: "text-rose-400 bg-rose-500/10 border-rose-500/20",
    teal: "text-teal-400 bg-teal-500/10 border-teal-500/20",
    amber: "text-amber-400 bg-amber-500/10 border-amber-500/20",
  };

  return (
    <div className="rounded-xl border border-slate-800/90 bg-[#0d1524] p-5 shadow-sm">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            {title}
          </p>
          <p className="mt-2 text-3xl font-semibold tracking-tight text-slate-100">
            {value}
          </p>
          {subtitle && (
            <p className="mt-1 text-xs text-slate-400">{subtitle}</p>
          )}
        </div>
        {Icon && (
          <div className={`rounded-lg border p-2.5 ${accents[accent] || accents.cyan}`}>
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>
    </div>
  );
}
