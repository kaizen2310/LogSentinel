'use strict';

const mongoose = require('mongoose');

const CANONICAL_CATEGORIES = Object.freeze([
  'security_auth',
  'resource_exhaustion',
  'network_connectivity',
  'storage_io',
  'service_crash',
  'novel_unknown',
]);

const SEVERITIES = Object.freeze(['Low', 'Medium', 'High', 'Critical']);

const XAI_METHODS = Object.freeze(['attention', 'captum_ig', 'lime', 'heuristic']);

const ANALYST_VERDICTS = Object.freeze(['confirmed', 'false_positive']);

const topTokenSchema = new mongoose.Schema(
  {
    token: { type: String, required: true },
    weight: { type: Number, required: true },
  },
  { _id: false, strict: 'throw' }
);

const xaiSchema = new mongoose.Schema(
  {
    method: { type: String, enum: XAI_METHODS },
    top_tokens: { type: [topTokenSchema], default: undefined },
    recommendation: { type: String },
  },
  { _id: false, strict: 'throw' }
);

const alertSchema = new mongoose.Schema(
  {
    timestamp: { type: Date, required: true, index: true },
    node_id: { type: String, required: true, index: true },
    service: { type: String, required: true, index: true },
    trace_id: { type: String, default: null },
    event_template: { type: String },
    raw_message: { type: String, required: true },
    severity: { type: String, enum: SEVERITIES, required: true },
    category: { type: String, enum: CANONICAL_CATEGORIES, required: true, index: true },
    category_confidence: { type: Number, required: true, min: 0, max: 1 },
    point_error: { type: Number, required: true, min: 0 },
    seq_error: { type: Number, required: true, min: 0 },
    anomaly_score: { type: Number, required: true, min: 0 },
    delta_t_sec: { type: Number, min: 0 },
    xai: { type: xaiSchema, default: undefined },
    analyst_verdict: {
      type: String,
      enum: [...ANALYST_VERDICTS, null],
      default: null,
      index: true,
    },
    corrected_category: {
      type: String,
      enum: [...CANONICAL_CATEGORIES, null],
      default: null,
    },
  },
  {
    collection: 'alerts',
    strict: 'throw',
    versionKey: false,
  }
);

// Optional MongoDB TTL index for Low/Medium alerts (keeps High/Critical forever).
// Enable in production by setting ALERT_TTL_DAYS=30 (or 90) in .env.
const alertTtlDays = Number(process.env.ALERT_TTL_DAYS || 0);
if (Number.isFinite(alertTtlDays) && alertTtlDays > 0) {
  alertSchema.index(
    { timestamp: 1 },
    {
      name: 'low_medium_ttl',
      expireAfterSeconds: Math.floor(alertTtlDays * 86400),
      partialFilterExpression: { severity: { $in: ['Low', 'Medium'] } },
    }
  );
}

const Alert = mongoose.models.Alert || mongoose.model('Alert', alertSchema);

module.exports = {
  Alert,
  CANONICAL_CATEGORIES,
  SEVERITIES,
  XAI_METHODS,
  ANALYST_VERDICTS,
};
