"use client";

import { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  Loader2,
  UploadCloud,
} from "lucide-react";
import { auditLogFile, validateAuditFile } from "@/lib/api";
import {
  ALLOWED_AUDIT_EXTENSIONS,
  MAX_AUDIT_FILE_MB,
} from "@/lib/constants";
import {
  CategoryBadge,
  ErrorSplitBar,
  SeverityBadge,
} from "@/components/AlertBadges";
import XaiHighlights from "@/components/XaiHighlights";

function normalizeAuditAlerts(result) {
  if (!result) return [];
  if (Array.isArray(result)) return result;
  if (Array.isArray(result.alerts)) return result.alerts;
  if (Array.isArray(result.anomalies)) return result.anomalies;
  if (result.raw_message || result.xai) return [result];
  return [];
}

export default function AuditPage() {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const handleFileSelect = (file) => {
    const validationError = validateAuditFile(file);
    if (validationError) {
      setError(validationError);
      setSelectedFile(null);
      return;
    }
    setError(null);
    setSelectedFile(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFileSelect(file);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!selectedFile) {
      setError("Please select a .log or .txt file first.");
      return;
    }

    setSubmitting(true);
    setError(null);
    try {
      const data = await auditLogFile(selectedFile);
      setResult(data);
    } catch (err) {
      setError(err.message);
      setResult(null);
    } finally {
      setSubmitting(false);
    }
  };

  const auditAlerts = normalizeAuditAlerts(result);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
          Log File Audit
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Upload a <code className="font-mono text-slate-300">.log</code> or{" "}
          <code className="font-mono text-slate-300">.txt</code> file to{" "}
          <code className="font-mono text-cyan-300">POST /api/audit</code> for on-demand
          anomaly scoring and XAI attribution.
        </p>
      </div>

      {/* Upload Form */}
      <form
        onSubmit={handleSubmit}
        className="rounded-xl border border-slate-800/90 bg-[#0d1524] p-6 space-y-5"
      >
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-12 text-center cursor-pointer transition-colors ${
            dragging
              ? "border-cyan-400 bg-cyan-500/10"
              : "border-slate-700 bg-slate-950/50 hover:border-slate-500"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept={ALLOWED_AUDIT_EXTENSIONS.join(",")}
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) handleFileSelect(file);
            }}
          />
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-cyan-500/10 border border-cyan-500/25 text-cyan-400">
            <UploadCloud className="h-6 w-6" />
          </div>
          <p className="mt-4 text-sm font-medium text-slate-200">
            Drag and drop a log file here, or click to browse
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Allowed: {ALLOWED_AUDIT_EXTENSIONS.join(", ")} · Max {MAX_AUDIT_FILE_MB} MB
          </p>
        </div>

        {selectedFile && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-900/70 px-4 py-3 text-xs">
            <div className="flex items-center gap-2.5 text-slate-200 font-mono">
              <FileText className="h-4 w-4 text-cyan-400 shrink-0" />
              <span className="break-all">{selectedFile.name}</span>
              <span className="text-slate-500">
                ({(selectedFile.size / 1024).toFixed(1)} KB)
              </span>
            </div>
            <button
              type="button"
              onClick={() => {
                setSelectedFile(null);
                if (inputRef.current) inputRef.current.value = "";
              }}
              className="text-slate-400 hover:text-rose-300"
            >
              Remove
            </button>
          </div>
        )}

        {error && (
          <div className="flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 mt-0.5 text-rose-400" />
            <span>{error}</span>
          </div>
        )}

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={!selectedFile || submitting}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-5 py-2.5 text-sm font-medium text-slate-950 hover:bg-cyan-400 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            {submitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Auditing...
              </>
            ) : (
              "Run Audit"
            )}
          </button>
        </div>
      </form>

      {/* Audit Results */}
      {result && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-5 py-4">
            <div className="flex items-center gap-2.5 text-sm text-emerald-200">
              <CheckCircle2 className="h-5 w-5 text-emerald-400 shrink-0" />
              <span>
                Audit complete
                {result.file_name ? (
                  <>
                    {" "}
                    for <strong className="font-mono">{result.file_name}</strong>
                  </>
                ) : null}
              </span>
            </div>
            <div className="flex items-center gap-4 text-xs font-mono text-emerald-300">
              {result.total_lines != null && (
                <span>{result.total_lines} lines scanned</span>
              )}
              <span>{auditAlerts.length} anomalies flagged</span>
            </div>
          </div>

          {auditAlerts.length === 0 && (
            <div className="rounded-xl border border-slate-800 bg-[#0d1524] p-8 text-center text-sm text-slate-400">
              No anomalies were detected in the uploaded log file.
            </div>
          )}

          {auditAlerts.map((alert, index) => (
            <div
              key={`${alert.timestamp || "audit"}-${index}`}
              className="rounded-xl border border-slate-800/90 bg-[#0d1524] p-5 space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  <SeverityBadge severity={alert.severity || "Medium"} />
                  <CategoryBadge
                    category={alert.category || "novel_unknown"}
                    confidence={alert.category_confidence}
                  />
                </div>
                <ErrorSplitBar
                  pointError={alert.point_error || 0}
                  seqError={alert.seq_error || 0}
                />
              </div>

              <div>
                <div className="text-[11px] uppercase tracking-wider text-slate-500 mb-1">
                  raw_message
                </div>
                <pre className="rounded-lg border border-slate-800 bg-[#070b12] p-3 text-xs font-mono text-slate-200 whitespace-pre-wrap break-all">
                  {alert.raw_message}
                </pre>
              </div>

              <XaiHighlights xai={alert.xai} />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
