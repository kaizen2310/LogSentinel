export const CATEGORIES = [
  "security_auth",
  "resource_exhaustion",
  "network_connectivity",
  "storage_io",
  "service_crash",
  "novel_unknown",
];

export const SEVERITIES = ["Critical", "High", "Medium", "Low"];

export const XAI_METHODS = ["attention", "captum_ig", "lime", "heuristic"];

export const CATEGORY_META = {
  security_auth: {
    label: "Security & Auth",
    color: "#f43f5e",
    badge: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  },
  resource_exhaustion: {
    label: "Resource Exhaustion",
    color: "#f59e0b",
    badge: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  },
  network_connectivity: {
    label: "Network Connectivity",
    color: "#38bdf8",
    badge: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  },
  storage_io: {
    label: "Storage I/O",
    color: "#a78bfa",
    badge: "bg-violet-500/15 text-violet-300 border-violet-500/30",
  },
  service_crash: {
    label: "Service Crash",
    color: "#fb7185",
    badge: "bg-red-500/15 text-red-300 border-red-500/30",
  },
  novel_unknown: {
    label: "Novel / Unknown",
    color: "#2dd4bf",
    badge: "bg-teal-500/15 text-teal-300 border-teal-500/30",
  },
};

export const SEVERITY_META = {
  Critical: {
    badge: "bg-rose-500/20 text-rose-300 border-rose-500/40",
    dot: "bg-rose-400",
  },
  High: {
    badge: "bg-orange-500/20 text-orange-300 border-orange-500/40",
    dot: "bg-orange-400",
  },
  Medium: {
    badge: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    dot: "bg-amber-400",
  },
  Low: {
    badge: "bg-slate-500/20 text-slate-300 border-slate-500/30",
    dot: "bg-slate-400",
  },
};

export const XAI_METHOD_LABELS = {
  attention: "Attention Weights",
  captum_ig: "Captum IG",
  lime: "LIME (Cached)",
  heuristic: "Heuristic Fallback",
};

export const ALLOWED_AUDIT_EXTENSIONS = [".log", ".txt"];
export const MAX_AUDIT_FILE_MB = 10;
