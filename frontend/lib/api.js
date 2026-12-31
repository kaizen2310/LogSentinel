import { ALLOWED_AUDIT_EXTENSIONS, MAX_AUDIT_FILE_MB } from "./constants";
import { INITIAL_MOCK_ALERTS, buildMockAuditResult } from "./mockData";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "").replace(/\/$/, "");
export const ML_API_URL = (process.env.NEXT_PUBLIC_ML_API_URL || "").replace(/\/$/, "");
export const API_KEY = process.env.NEXT_PUBLIC_API_KEY || "";
export const USE_MOCKS = process.env.NEXT_PUBLIC_USE_MOCKS === "true";

let mockAlertsStore = INITIAL_MOCK_ALERTS.map((a) => ({ ...a }));

function buildHeaders(extra = {}) {
  const headers = { ...extra };
  if (API_KEY) {
    headers["X-API-Key"] = API_KEY;
  }
  return headers;
}

export function getAlertId(alert) {
  return alert.id || alert._id || `${alert.timestamp}-${alert.node_id}-${alert.service}`;
}

export function getSocketUrl() {
  return API_URL || null;
}

export async function fetchAlerts(filters = {}) {
  const { node_id, service, category, severity } = filters;

  if (USE_MOCKS) {
    return mockAlertsStore.filter((item) => {
      if (node_id && !item.node_id.toLowerCase().includes(node_id.toLowerCase())) return false;
      if (service && !item.service.toLowerCase().includes(service.toLowerCase())) return false;
      if (category && item.category !== category) return false;
      if (severity && item.severity !== severity) return false;
      return true;
    });
  }

  if (!API_URL) {
    throw new Error("NEXT_PUBLIC_API_URL is not configured.");
  }

  const params = new URLSearchParams();
  if (node_id) params.set("node_id", node_id);
  if (service) params.set("service", service);
  if (category) params.set("category", category);
  if (severity) params.set("severity", severity);

  const query = params.toString();
  const res = await fetch(`${API_URL}/api/logs${query ? `?${query}` : ""}`, {
    headers: buildHeaders(),
    cache: "no-store",
  });

  if (!res.ok) {
    throw new Error(`Failed to fetch alerts (${res.status})`);
  }

  const data = await res.json();
  return Array.isArray(data) ? data : data.alerts || data.logs || [];
}

export async function submitFeedback(id, payload) {
  if (USE_MOCKS) {
    mockAlertsStore = mockAlertsStore.map((item) =>
      getAlertId(item) === id
        ? {
            ...item,
            analyst_verdict: payload.analyst_verdict ?? item.analyst_verdict,
            corrected_category:
              payload.corrected_category !== undefined
                ? payload.corrected_category
                : item.corrected_category,
          }
        : item
    );
    return mockAlertsStore.find((item) => getAlertId(item) === id) || null;
  }

  if (!API_URL) {
    throw new Error("NEXT_PUBLIC_API_URL is not configured.");
  }

  const res = await fetch(`${API_URL}/api/logs/${encodeURIComponent(id)}/feedback`, {
    method: "PATCH",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });

  if (!res.ok) {
    throw new Error(`Failed to submit feedback (${res.status})`);
  }

  return res.json();
}

export function validateAuditFile(file) {
  if (!file) return "Select a .log or .txt file to audit.";
  const lower = file.name.toLowerCase();
  const validExt = ALLOWED_AUDIT_EXTENSIONS.some((ext) => lower.endsWith(ext));
  if (!validExt) {
    return `Unsupported file type. Allowed: ${ALLOWED_AUDIT_EXTENSIONS.join(", ")}`;
  }
  const maxBytes = MAX_AUDIT_FILE_MB * 1024 * 1024;
  if (file.size > maxBytes) {
    return `File exceeds ${MAX_AUDIT_FILE_MB} MB limit.`;
  }
  return null;
}

export async function auditLogFile(file) {
  const validationError = validateAuditFile(file);
  if (validationError) {
    throw new Error(validationError);
  }

  if (USE_MOCKS) {
    await new Promise((resolve) => setTimeout(resolve, 450));
    return buildMockAuditResult(file.name);
  }

  if (!ML_API_URL) {
    throw new Error("NEXT_PUBLIC_ML_API_URL is not configured.");
  }

  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${ML_API_URL}/api/audit`, {
    method: "POST",
    headers: buildHeaders(),
    body: formData,
  });

  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(detail || `Audit request failed (${res.status})`);
  }

  return res.json();
}
