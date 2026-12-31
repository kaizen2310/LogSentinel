"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  Chart as ChartJS,
  ArcElement,
  BarElement,
  CategoryScale,
  Legend,
  LinearScale,
  Tooltip,
} from "chart.js";
import { Bar, Doughnut } from "react-chartjs-2";
import {
  AlertTriangle,
  ArrowRight,
  Flame,
  HelpCircle,
  ShieldCheck,
} from "lucide-react";
import { fetchAlerts, getAlertId } from "@/lib/api";
import { CATEGORIES, CATEGORY_META } from "@/lib/constants";
import { CategoryBadge, KpiCard, SeverityBadge } from "@/components/AlertBadges";

ChartJS.register(ArcElement, BarElement, CategoryScale, LinearScale, Tooltip, Legend);

export default function OverviewPage() {
  const [alerts, setAlerts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let active = true;
    fetchAlerts()
      .then((data) => {
        if (active) {
          setAlerts(data);
          setError(null);
        }
      })
      .catch((err) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const stats = useMemo(() => {
    const total = alerts.length;
    const critical = alerts.filter((a) => a.severity === "Critical").length;
    const novel = alerts.filter((a) => a.category === "novel_unknown").length;
    const reviewed = alerts.filter((a) => a.analyst_verdict != null).length;
    const falsePositives = alerts.filter(
      (a) => a.analyst_verdict === "false_positive"
    ).length;
    const fpr =
      reviewed > 0 ? `${Math.round((falsePositives / reviewed) * 100)}%` : "0%";

    const countsByCategory = CATEGORIES.map(
      (cat) => alerts.filter((a) => a.category === cat).length
    );

    const avgPointByCategory = CATEGORIES.map((cat) => {
      const items = alerts.filter((a) => a.category === cat);
      if (!items.length) return 0;
      return Number(
        (items.reduce((sum, a) => sum + (a.point_error || 0), 0) / items.length).toFixed(3)
      );
    });

    const avgSeqByCategory = CATEGORIES.map((cat) => {
      const items = alerts.filter((a) => a.category === cat);
      if (!items.length) return 0;
      return Number(
        (items.reduce((sum, a) => sum + (a.seq_error || 0), 0) / items.length).toFixed(3)
      );
    });

    return {
      total,
      critical,
      novel,
      reviewed,
      falsePositives,
      fpr,
      countsByCategory,
      avgPointByCategory,
      avgSeqByCategory,
    };
  }, [alerts]);

  const categoryChartData = useMemo(
    () => ({
      labels: CATEGORIES.map((c) => CATEGORY_META[c].label),
      datasets: [
        {
          label: "Alerts",
          data: stats.countsByCategory,
          backgroundColor: CATEGORIES.map((c) => CATEGORY_META[c].color),
          borderColor: "#0d1524",
          borderWidth: 2,
        },
      ],
    }),
    [stats.countsByCategory]
  );

  const errorChartData = useMemo(
    () => ({
      labels: CATEGORIES.map((c) => c.replace("_", "\n")),
      datasets: [
        {
          label: "Avg point_error",
          data: stats.avgPointByCategory,
          backgroundColor: "rgba(34, 211, 238, 0.8)",
          borderRadius: 4,
        },
        {
          label: "Avg seq_error",
          data: stats.avgSeqByCategory,
          backgroundColor: "rgba(167, 139, 250, 0.8)",
          borderRadius: 4,
        },
      ],
    }),
    [stats.avgPointByCategory, stats.avgSeqByCategory]
  );

  const recentAlerts = useMemo(
    () =>
      [...alerts]
        .sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp))
        .slice(0, 5),
    [alerts]
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
            Security Overview
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            HybridAttentionLSTMAutoencoder detections and analyst triage metrics.
          </p>
        </div>
        <div className="flex gap-2">
          <Link
            href="/alerts"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors"
          >
            Live Alerts
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
          <Link
            href="/feedback"
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500/15 border border-cyan-500/30 px-3 py-2 text-xs font-medium text-cyan-300 hover:bg-cyan-500/25 transition-colors"
          >
            Review Queue ({stats.novel} novel)
          </Link>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <KpiCard
          title="Total Alerts"
          value={loading ? "—" : stats.total}
          subtitle="Anomalies stored (no raw normal logs)"
          icon={AlertTriangle}
          accent="cyan"
        />
        <KpiCard
          title="Critical"
          value={loading ? "—" : stats.critical}
          subtitle="Immediate triage required"
          icon={Flame}
          accent="rose"
        />
        <KpiCard
          title="novel_unknown"
          value={loading ? "—" : stats.novel}
          subtitle="Confidence below 0.55 cutoff"
          icon={HelpCircle}
          accent="teal"
        />
        <KpiCard
          title="False Positive Rate"
          value={loading ? "—" : stats.fpr}
          subtitle={`${stats.falsePositives} FP of ${stats.reviewed} reviewed`}
          icon={ShieldCheck}
          accent="amber"
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        <div className="lg:col-span-2 rounded-xl border border-slate-800/90 bg-[#0d1524] p-5">
          <h2 className="text-sm font-semibold text-slate-100">Alerts by Category</h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Distribution across the 6 canonical fault IDs
          </p>
          <div className="mt-4 h-64 flex items-center justify-center">
            {!loading && stats.total > 0 ? (
              <Doughnut
                data={categoryChartData}
                options={{
                  responsive: true,
                  maintainAspectRatio: false,
                  cutout: "62%",
                  plugins: {
                    legend: {
                      position: "bottom",
                      labels: { color: "#94a3b8", boxWidth: 10, padding: 12, font: { size: 11 } },
                    },
                  },
                }}
              />
            ) : (
              <p className="text-xs text-slate-500">
                {loading ? "Loading chart..." : "No alert data available"}
              </p>
            )}
          </div>
        </div>

        <div className="lg:col-span-3 rounded-xl border border-slate-800/90 bg-[#0d1524] p-5">
          <h2 className="text-sm font-semibold text-slate-100">
            Point vs. Sequence Error Breakdown
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Mean Stage 1 reconstruction errors per category
          </p>
          <div className="mt-4 h-64">
            {!loading && stats.total > 0 ? (
              <Bar
                data={errorChartData}
                options={{
                  responsive: true,
                  maintainAspectRatio: false,
                  scales: {
                    x: {
                      ticks: { color: "#94a3b8", font: { size: 10 } },
                      grid: { color: "rgba(30, 41, 59, 0.5)" },
                    },
                    y: {
                      beginAtZero: true,
                      ticks: { color: "#94a3b8", font: { size: 11 } },
                      grid: { color: "rgba(30, 41, 59, 0.6)" },
                    },
                  },
                  plugins: {
                    legend: {
                      position: "top",
                      labels: { color: "#cbd5e1", boxWidth: 12, font: { size: 11 } },
                    },
                  },
                }}
              />
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                {loading ? "Loading chart..." : "No alert data available"}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Recent alerts preview */}
      <div className="rounded-xl border border-slate-800/90 bg-[#0d1524] overflow-hidden">
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-800/80">
          <h2 className="text-sm font-semibold text-slate-100">Recent Anomalies</h2>
          <Link
            href="/alerts"
            className="text-xs font-medium text-cyan-400 hover:text-cyan-300"
          >
            View all
          </Link>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-900/60 text-slate-400 uppercase tracking-wider text-[11px]">
              <tr>
                <th className="px-5 py-3 font-medium">Severity</th>
                <th className="px-5 py-3 font-medium">Node / Service</th>
                <th className="px-5 py-3 font-medium">Category</th>
                <th className="px-5 py-3 font-medium">Score</th>
                <th className="px-5 py-3 font-medium">Timestamp</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {recentAlerts.map((alert) => (
                <tr key={getAlertId(alert)} className="hover:bg-slate-800/30">
                  <td className="px-5 py-3">
                    <SeverityBadge severity={alert.severity} />
                  </td>
                  <td className="px-5 py-3 font-mono text-slate-200">
                    {alert.node_id}
                    <span className="text-slate-500"> / </span>
                    <span className="text-slate-400">{alert.service}</span>
                  </td>
                  <td className="px-5 py-3">
                    <CategoryBadge
                      category={alert.category}
                      confidence={alert.category_confidence}
                    />
                  </td>
                  <td className="px-5 py-3 font-mono text-slate-300">
                    {Number(alert.anomaly_score).toFixed(2)}
                  </td>
                  <td className="px-5 py-3 font-mono text-slate-400">
                    {new Date(alert.timestamp).toLocaleString()}
                  </td>
                </tr>
              ))}
              {!loading && recentAlerts.length === 0 && (
                <tr>
                  <td colSpan={5} className="px-5 py-8 text-center text-slate-500">
                    No anomalies recorded yet.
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
