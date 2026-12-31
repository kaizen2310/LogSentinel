"use client";

import { Fragment, useCallback, useEffect, useMemo, useState } from "react";
import { io } from "socket.io-client";
import {
  ChevronDown,
  ChevronRight,
  Radio,
  RefreshCw,
  Search,
  WifiOff,
} from "lucide-react";
import { USE_MOCKS, fetchAlerts, getAlertId, getSocketUrl } from "@/lib/api";
import { CATEGORIES, SEVERITIES } from "@/lib/constants";
import {
  CategoryBadge,
  ErrorSplitBar,
  SeverityBadge,
} from "@/components/AlertBadges";
import XaiHighlights from "@/components/XaiHighlights";

export default function LiveAlertsPage() {
  const [alerts, setAlerts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [socketStatus, setSocketStatus] = useState(USE_MOCKS ? "mock" : "connecting");
  const [expandedId, setExpandedId] = useState(null);

  const [nodeFilter, setNodeFilter] = useState("");
  const [serviceFilter, setServiceFilter] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("");
  const [severityFilter, setSeverityFilter] = useState("");

  const loadAlerts = useCallback(async () => {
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
    loadAlerts();
  }, [loadAlerts]);

  useEffect(() => {
    if (USE_MOCKS) {
      setSocketStatus("mock");
      return;
    }

    const url = getSocketUrl();
    if (!url) {
      setSocketStatus("disconnected");
      return;
    }

    const socket = io(url, {
      transports: ["websocket", "polling"],
      reconnectionAttempts: 5,
    });

    const handleIncoming = (incoming) => {
      if (!incoming) return;
      const incomingId = getAlertId(incoming);
      setAlerts((prev) => {
        if (prev.some((a) => getAlertId(a) === incomingId)) return prev;
        return [incoming, ...prev];
      });
    };

    socket.on("connect", () => setSocketStatus("connected"));
    socket.on("disconnect", () => setSocketStatus("disconnected"));
    socket.on("connect_error", () => setSocketStatus("disconnected"));
    socket.on("new_alert", handleIncoming);
    socket.on("alert", handleIncoming);

    return () => {
      socket.disconnect();
    };
  }, []);

  const filteredAlerts = useMemo(() => {
    return alerts
      .filter((item) => {
        if (
          nodeFilter &&
          !item.node_id?.toLowerCase().includes(nodeFilter.trim().toLowerCase())
        ) {
          return false;
        }
        if (
          serviceFilter &&
          !item.service?.toLowerCase().includes(serviceFilter.trim().toLowerCase())
        ) {
          return false;
        }
        if (categoryFilter && item.category !== categoryFilter) return false;
        if (severityFilter && item.severity !== severityFilter) return false;
        return true;
      })
      .sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp));
  }, [alerts, nodeFilter, serviceFilter, categoryFilter, severityFilter]);

  const statusBadge = {
    connected: {
      label: "Socket Live",
      cls: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
      Icon: Radio,
    },
    connecting: {
      label: "Connecting",
      cls: "border-amber-500/30 bg-amber-500/10 text-amber-300",
      Icon: Radio,
    },
    disconnected: {
      label: "Disconnected",
      cls: "border-rose-500/30 bg-rose-500/10 text-rose-300",
      Icon: WifiOff,
    },
    mock: {
      label: "Mock Stream",
      cls: "border-amber-500/30 bg-amber-500/10 text-amber-300",
      Icon: Radio,
    },
  }[socketStatus];

  const StatusIcon = statusBadge.Icon;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
            Live Alerts
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Filterable anomaly stream with real-time Socket.IO updates.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium ${statusBadge.cls}`}
          >
            <StatusIcon className="h-3.5 w-3.5" />
            {statusBadge.label}
          </span>
          <button
            type="button"
            onClick={loadAlerts}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* Filters */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 rounded-xl border border-slate-800/90 bg-[#0d1524] p-4">
        <div className="relative">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
          <input
            type="text"
            value={nodeFilter}
            onChange={(e) => setNodeFilter(e.target.value)}
            placeholder="Filter node_id..."
            className="w-full rounded-lg border border-slate-700/80 bg-slate-950/70 pl-9 pr-3 py-2 text-xs text-slate-200 placeholder:text-slate-500 focus:border-cyan-500/60 focus:outline-none"
          />
        </div>
        <div className="relative">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
          <input
            type="text"
            value={serviceFilter}
            onChange={(e) => setServiceFilter(e.target.value)}
            placeholder="Filter service..."
            className="w-full rounded-lg border border-slate-700/80 bg-slate-950/70 pl-9 pr-3 py-2 text-xs text-slate-200 placeholder:text-slate-500 focus:border-cyan-500/60 focus:outline-none"
          />
        </div>
        <select
          value={categoryFilter}
          onChange={(e) => setCategoryFilter(e.target.value)}
          className="w-full rounded-lg border border-slate-700/80 bg-slate-950/70 px-3 py-2 text-xs text-slate-200 focus:border-cyan-500/60 focus:outline-none"
        >
          <option value="">All categories</option>
          {CATEGORIES.map((cat) => (
            <option key={cat} value={cat}>
              {cat}
            </option>
          ))}
        </select>
        <select
          value={severityFilter}
          onChange={(e) => setSeverityFilter(e.target.value)}
          className="w-full rounded-lg border border-slate-700/80 bg-slate-950/70 px-3 py-2 text-xs text-slate-200 focus:border-cyan-500/60 focus:outline-none"
        >
          <option value="">All severities</option>
          {SEVERITIES.map((sev) => (
            <option key={sev} value={sev}>
              {sev}
            </option>
          ))}
        </select>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Alerts table */}
      <div className="rounded-xl border border-slate-800/90 bg-[#0d1524] overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3 border-b border-slate-800/80 text-xs text-slate-400">
          <span>
            Showing <strong className="text-slate-200">{filteredAlerts.length}</strong> of{" "}
            {alerts.length} alerts
          </span>
          {(nodeFilter || serviceFilter || categoryFilter || severityFilter) && (
            <button
              type="button"
              onClick={() => {
                setNodeFilter("");
                setServiceFilter("");
                setCategoryFilter("");
                setSeverityFilter("");
              }}
              className="text-cyan-400 hover:text-cyan-300"
            >
              Clear filters
            </button>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-900/60 text-slate-400 uppercase tracking-wider text-[11px]">
              <tr>
                <th className="w-8 px-3 py-3" />
                <th className="px-4 py-3 font-medium">Severity</th>
                <th className="px-4 py-3 font-medium">node_id / service</th>
                <th className="px-4 py-3 font-medium">Category & Confidence</th>
                <th className="px-4 py-3 font-medium">point_error vs seq_error</th>
                <th className="px-4 py-3 font-medium">Score</th>
                <th className="px-4 py-3 font-medium">Timestamp</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {filteredAlerts.map((alert) => {
                const id = getAlertId(alert);
                const isExpanded = expandedId === id;
                return (
                  <Fragment key={id}>
                    <tr
                      onClick={() => setExpandedId(isExpanded ? null : id)}
                      className="cursor-pointer hover:bg-slate-800/35 transition-colors"
                    >
                      <td className="px-3 py-3 text-slate-500">
                        {isExpanded ? (
                          <ChevronDown className="h-4 w-4" />
                        ) : (
                          <ChevronRight className="h-4 w-4" />
                        )}
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap">
                        <SeverityBadge severity={alert.severity} />
                      </td>
                      <td className="px-4 py-3 font-mono whitespace-nowrap">
                        <div className="text-slate-200">{alert.node_id}</div>
                        <div className="text-[11px] text-slate-400">{alert.service}</div>
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap">
                        <CategoryBadge
                          category={alert.category}
                          confidence={alert.category_confidence}
                        />
                      </td>
                      <td className="px-4 py-3">
                        <ErrorSplitBar
                          pointError={alert.point_error}
                          seqError={alert.seq_error}
                        />
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-200 whitespace-nowrap">
                        {Number(alert.anomaly_score).toFixed(2)}
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-400 whitespace-nowrap">
                        {new Date(alert.timestamp).toLocaleString()}
                      </td>
                    </tr>

                    {isExpanded && (
                      <tr className="bg-slate-950/60">
                        <td colSpan={7} className="px-6 py-4 space-y-4">
                          <div>
                            <div className="text-[11px] uppercase tracking-wider text-slate-500 mb-1">
                              raw_message
                            </div>
                            <pre className="rounded-lg border border-slate-800 bg-[#070b12] p-3 text-xs font-mono text-slate-200 whitespace-pre-wrap break-all">
                              {alert.raw_message}
                            </pre>
                          </div>

                          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                            <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3">
                              <div className="text-[11px] text-slate-500">event_template</div>
                              <div className="mt-1 font-mono text-slate-300 break-words">
                                {alert.event_template || "—"}
                              </div>
                            </div>
                            <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3">
                              <div className="text-[11px] text-slate-500">trace_id</div>
                              <div className="mt-1 font-mono text-slate-300">
                                {alert.trace_id || "null"}
                              </div>
                            </div>
                            <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3">
                              <div className="text-[11px] text-slate-500">delta_t_sec</div>
                              <div className="mt-1 font-mono text-slate-300">
                                {typeof alert.delta_t_sec === "number"
                                  ? `${alert.delta_t_sec.toFixed(2)}s`
                                  : "—"}
                              </div>
                            </div>
                          </div>

                          <XaiHighlights xai={alert.xai} />
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}

              {!loading && filteredAlerts.length === 0 && (
                <tr>
                  <td colSpan={7} className="px-5 py-10 text-center text-slate-500">
                    No alerts match the current filters.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
