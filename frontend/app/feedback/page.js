"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Check,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Tag,
  XCircle,
} from "lucide-react";
import { fetchAlerts, getAlertId, submitFeedback } from "@/lib/api";
import { CATEGORIES } from "@/lib/constants";
import {
  CategoryBadge,
  ErrorSplitBar,
  SeverityBadge,
} from "@/components/AlertBadges";
import XaiHighlights from "@/components/XaiHighlights";

function sortReviewQueue(items) {
  return [...items].sort((a, b) => {
    const aReviewed = a.analyst_verdict != null ? 1 : 0;
    const bReviewed = b.analyst_verdict != null ? 1 : 0;
    if (aReviewed !== bReviewed) return aReviewed - bReviewed;

    const aNovel = a.category === "novel_unknown" ? 0 : 1;
    const bNovel = b.category === "novel_unknown" ? 0 : 1;
    if (aNovel !== bNovel) return aNovel - bNovel;

    const aConf =
      typeof a.category_confidence === "number" ? a.category_confidence : 1;
    const bConf =
      typeof b.category_confidence === "number" ? b.category_confidence : 1;
    if (aConf !== bConf) return aConf - bConf;

    return new Date(b.timestamp) - new Date(a.timestamp);
  });
}

export default function FeedbackQueuePage() {
  const [alerts, setAlerts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [savingId, setSavingId] = useState(null);
  const [toast, setToast] = useState(null);
  const [activeTab, setActiveTab] = useState("pending");
  const [selectedCategories, setSelectedCategories] = useState({});

  const loadQueue = useCallback(async () => {
    setLoading(true);
    try {
      const data = await fetchAlerts();
      setAlerts(data);
      setError(null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadQueue();
  }, [loadQueue]);

  const reviewedAlerts = useMemo(
    () => sortReviewQueue(alerts).filter((a) => a.analyst_verdict != null),
    [alerts],
  );

  const pendingAlerts = useMemo(
    () => sortReviewQueue(alerts).filter((a) => a.analyst_verdict == null),
    [alerts],
  );

  const queue = activeTab === "reviewed" ? reviewedAlerts : pendingAlerts;
  const unreviewedCount = pendingAlerts.length;
  const reviewedCount = reviewedAlerts.length;

  const handleFeedback = async (alert, payload, label) => {
    const id = getAlertId(alert);
    setSavingId(id);
    setError(null);
    try {
      await submitFeedback(id, payload);
      setAlerts((prev) =>
        prev.map((item) =>
          getAlertId(item) === id
            ? {
                ...item,
                analyst_verdict:
                  payload.analyst_verdict !== undefined
                    ? payload.analyst_verdict
                    : item.analyst_verdict,
                corrected_category:
                  payload.corrected_category !== undefined
                    ? payload.corrected_category
                    : item.corrected_category,
              }
            : item,
        ),
      );
      setToast(`${label} saved for ${alert.node_id} / ${alert.service}`);
      setTimeout(() => setToast(null), 3000);
    } catch (err) {
      setError(err.message);
    } finally {
      setSavingId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
            Review Queue
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Prioritizes{" "}
            <code className="font-mono text-teal-300">novel_unknown</code> and
            lowest-confidence alerts first for analyst feedback.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setActiveTab("pending")}
              className={`rounded-md px-3 py-1 font-medium transition-colors ${
                activeTab === "pending"
                  ? "bg-cyan-500/20 text-cyan-300"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Pending ({unreviewedCount})
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("reviewed")}
              className={`rounded-md px-3 py-1 font-medium transition-colors ${
                activeTab === "reviewed"
                  ? "bg-emerald-500/20 text-emerald-300"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Reviewed ({reviewedCount})
            </button>
          </div>
          <button
            type="button"
            onClick={loadQueue}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
            />
            Refresh
          </button>
        </div>
      </div>

      <div className="flex items-center justify-between rounded-xl border border-slate-800/90 bg-[#0d1524] px-5 py-3 text-xs text-slate-400">
        <span className="inline-flex items-center gap-2">
          <ShieldAlert className="h-4 w-4 text-teal-400" />
          <strong className="text-slate-100">{unreviewedCount}</strong> pending
          triage · <strong className="text-slate-200">{queue.length}</strong>{" "}
          shown
        </span>
        {toast && <span className="text-emerald-300 font-medium">{toast}</span>}
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      <div className="space-y-4">
        {queue.map((alert) => {
          const id = getAlertId(alert);
          const isSaving = savingId === id;
          const dropdownValue =
            selectedCategories[id] ??
            alert.corrected_category ??
            alert.category;

          return (
            <div
              key={id}
              className={`rounded-xl border p-5 space-y-4 transition-colors ${
                alert.analyst_verdict != null
                  ? "border-slate-800/70 bg-[#0b121e] opacity-80"
                  : alert.category === "novel_unknown"
                    ? "border-teal-500/35 bg-[#0d1524]"
                    : "border-slate-800/90 bg-[#0d1524]"
              }`}
            >
              {/* Header row */}
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  <SeverityBadge severity={alert.severity} />
                  <CategoryBadge
                    category={alert.category}
                    confidence={alert.category_confidence}
                  />
                  {alert.analyst_verdict && (
                    <span
                      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                        alert.analyst_verdict === "confirmed"
                          ? "border-emerald-500/35 bg-emerald-500/15 text-emerald-300"
                          : "border-slate-600 bg-slate-800 text-slate-300"
                      }`}
                    >
                      verdict: {alert.analyst_verdict}
                    </span>
                  )}
                  {alert.corrected_category && (
                    <span className="inline-flex items-center gap-1 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-0.5 text-[11px] font-mono text-cyan-300">
                      <Tag className="h-3 w-3" />
                      corrected: {alert.corrected_category}
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-4 text-xs font-mono text-slate-400">
                  <span>
                    {alert.node_id} / {alert.service}
                  </span>
                  <ErrorSplitBar
                    pointError={alert.point_error}
                    seqError={alert.seq_error}
                  />
                </div>
              </div>

              {/* Raw message */}
              <pre className="rounded-lg border border-slate-800 bg-[#070b12] p-3 text-xs font-mono text-slate-200 whitespace-pre-wrap break-all">
                {alert.raw_message}
              </pre>

              {/* XAI */}
              <XaiHighlights xai={alert.xai} />

              {/* Actions */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-3 border-t border-slate-800/80">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={isSaving}
                    onClick={() =>
                      handleFeedback(
                        alert,
                        { analyst_verdict: "confirmed" },
                        "Confirmed",
                      )
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/35 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-50 transition-colors"
                  >
                    <Check className="h-3.5 w-3.5" />
                    Confirm
                  </button>

                  <button
                    type="button"
                    disabled={isSaving}
                    onClick={() =>
                      handleFeedback(
                        alert,
                        { analyst_verdict: "false_positive" },
                        "False Positive",
                      )
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/25 disabled:opacity-50 transition-colors"
                  >
                    <XCircle className="h-3.5 w-3.5" />
                    False Positive
                  </button>
                  {alert.analyst_verdict != null && (
                    <button
                      type="button"
                      disabled={isSaving}
                      onClick={() => {
                        setSelectedCategories((prev) => {
                          const next = { ...prev };
                          delete next[id];
                          return next;
                        });
                        handleFeedback(
                          alert,
                          { analyst_verdict: null, corrected_category: null },
                          "Review reverted",
                        );
                      }}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-600 bg-slate-800/70 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-700 disabled:opacity-50 transition-colors"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      Revert Review
                    </button>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <label
                    htmlFor={`cat-${id}`}
                    className="text-xs text-slate-400"
                  >
                    Fix Category:
                  </label>
                  <select
                    id={`cat-${id}`}
                    value={dropdownValue}
                    onChange={(e) =>
                      setSelectedCategories((prev) => ({
                        ...prev,
                        [id]: e.target.value,
                      }))
                    }
                    className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-mono text-slate-200 focus:border-cyan-500/60 focus:outline-none"
                  >
                    {CATEGORIES.map((cat) => (
                      <option key={cat} value={cat}>
                        {cat}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    disabled={isSaving}
                    onClick={() =>
                      handleFeedback(
                        alert,
                        {
                          analyst_verdict: alert.analyst_verdict || "confirmed",
                          corrected_category: dropdownValue,
                        },
                        `Category fixed to ${dropdownValue}`,
                      )
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/35 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-300 hover:bg-cyan-500/25 disabled:opacity-50 transition-colors"
                  >
                    Apply Fix
                  </button>
                </div>
              </div>
            </div>
          );
        })}

        {!loading && queue.length === 0 && (
          <div className="rounded-xl border border-slate-800 bg-[#0d1524] p-10 text-center text-sm text-slate-400">
            {activeTab === "reviewed"
              ? "No reviewed alerts yet."
              : "All alerts in the review queue have been triaged."}
          </div>
        )}
      </div>
    </div>
  );
}
