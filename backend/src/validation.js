'use strict';

const { z } = require('zod');
const {
  CANONICAL_CATEGORIES,
  SEVERITIES,
  XAI_METHODS,
  ANALYST_VERDICTS,
} = require('./models/Alert');

const MAX_BATCH_SIZE = 200;
const MAX_QUERY_LIMIT = 200;
const DEFAULT_QUERY_LIMIT = 50;

const topTokenSchema = z
  .object({
    token: z.string(),
    weight: z.number(),
  })
  .strict();

const xaiSchema = z
  .object({
    method: z.enum(XAI_METHODS).optional(),
    top_tokens: z.array(topTokenSchema).optional(),
    recommendation: z.string().optional(),
  })
  .strict();

const alertInputSchema = z
  .object({
    timestamp: z.iso.datetime({ offset: true }),
    node_id: z.string().min(1),
    service: z.string().min(1),
    trace_id: z.string().nullable().optional(),
    event_template: z.string().optional(),
    raw_message: z.string(),
    severity: z.enum(SEVERITIES),
    category: z.enum(CANONICAL_CATEGORIES),
    category_confidence: z.number().min(0).max(1),
    point_error: z.number().min(0),
    seq_error: z.number().min(0),
    anomaly_score: z.number().min(0),
    delta_t_sec: z.number().min(0).optional(),
    xai: xaiSchema.optional(),
    analyst_verdict: z.enum(ANALYST_VERDICTS).nullable().optional(),
    corrected_category: z.enum(CANONICAL_CATEGORIES).nullable().optional(),
  })
  .strict();

const createAlertsSchema = z.array(alertInputSchema).min(1).max(MAX_BATCH_SIZE);

const feedbackSchema = z
  .object({
    analyst_verdict: z.enum(ANALYST_VERDICTS).nullable(),
    corrected_category: z.enum(CANONICAL_CATEGORIES).nullable().optional(),
  })
  .strict();

const logsQuerySchema = z.object({
  category: z.enum(CANONICAL_CATEGORIES).optional(),
  severity: z.enum(SEVERITIES).optional(),
  service: z.string().min(1).optional(),
  node_id: z.string().min(1).optional(),
  verdict: z.enum(ANALYST_VERDICTS).optional(),
  limit: z.coerce.number().int().min(1).max(MAX_QUERY_LIMIT).default(DEFAULT_QUERY_LIMIT),
});

module.exports = {
  MAX_BATCH_SIZE,
  MAX_QUERY_LIMIT,
  DEFAULT_QUERY_LIMIT,
  alertInputSchema,
  createAlertsSchema,
  feedbackSchema,
  logsQuerySchema,
};
