import { Sparkles } from "lucide-react";
import { XAI_METHOD_LABELS } from "@/lib/constants";

function weightToStyle(weight) {
  const w = Math.max(0, Math.min(1, Number(weight) || 0));
  if (w >= 0.8) {
    return "bg-rose-500/25 border-rose-400/50 text-rose-200";
  }
  if (w >= 0.6) {
    return "bg-amber-500/20 border-amber-400/40 text-amber-200";
  }
  return "bg-cyan-500/15 border-cyan-400/35 text-cyan-200";
}

export default function XaiHighlights({ xai }) {
  if (!xai) return null;

  const method = xai.method || "heuristic";
  const methodLabel = XAI_METHOD_LABELS[method] || method;
  const tokens = Array.isArray(xai.top_tokens) ? xai.top_tokens : [];

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-medium text-slate-300">
          <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
          Explainability Attribution
        </div>
        <span className="inline-flex items-center rounded-md border border-slate-700 bg-slate-800/80 px-2 py-0.5 text-[11px] font-mono text-slate-300">
          {method} · {methodLabel}
        </span>
      </div>

      {tokens.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {tokens.map((item, idx) => (
            <span
              key={`${item.token}-${idx}`}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-mono ${weightToStyle(
                item.weight
              )}`}
            >
              <span>{item.token}</span>
              <span className="opacity-75">{Number(item.weight).toFixed(2)}</span>
            </span>
          ))}
        </div>
      )}

      {xai.recommendation && (
        <div className="rounded-lg border border-cyan-500/25 bg-cyan-500/10 p-3 text-xs text-cyan-100 leading-relaxed">
          <span className="font-semibold text-cyan-300">Recommendation: </span>
          {xai.recommendation}
        </div>
      )}
    </div>
  );
}
