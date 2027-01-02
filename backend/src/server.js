'use strict';

const http = require('http');
const express = require('express');
const helmet = require('helmet');
const cors = require('cors');
const mongoose = require('mongoose');
const { Server } = require('socket.io');

const { loadConfig } = require('./config');
const { createApiKeyAuth } = require('./middleware/auth');
const { createRateLimiter } = require('./middleware/rateLimit');
const { Alert } = require('./models/Alert');
const {
  createAlertsSchema,
  feedbackSchema,
  logsQuerySchema,
} = require('./validation');

const READY_STATE_LABELS = Object.freeze({
  0: 'disconnected',
  1: 'connected',
  2: 'connecting',
  3: 'disconnecting',
});

function serializeAlert(doc) {
  if (!doc) return null;
  if (typeof doc.toObject === 'function') {
    return doc.toObject();
  }
  return doc;
}

function createApp(config, options = {}) {
  const alertModel = options.alertModel || Alert;
  const connection = options.connection || mongoose.connection;

  const app = express();
  const server = http.createServer(app);
  const corsOptions = {
    origin: config.allowedOrigins,
    credentials: true,
  };
  const io = options.io || new Server(server, { cors: corsOptions });
  const requireApiKey = createApiKeyAuth(config.apiKey);
  const apiRateLimit = createRateLimiter();

  app.use(helmet());
  app.use(cors(corsOptions));
  app.use(express.json({ limit: '1mb' }));
  app.use('/api', apiRateLimit);

  app.get('/health', (_req, res) => {
    const state = connection.readyState;
    const dbStatus = READY_STATE_LABELS[state] || 'unknown';
    const isConnected = state === 1;
    res.status(isConnected ? 200 : 503).json({
      status: isConnected ? 'ok' : 'degraded',
      db: dbStatus,
    });
  });

  app.get('/api/logs', async (req, res, next) => {
    try {
      const parsed = logsQuerySchema.safeParse(req.query);
      if (!parsed.success) {
        return res.status(400).json({
          error: 'Invalid query parameters.',
          details: parsed.error.issues,
        });
      }

      const { category, severity, service, node_id, verdict, limit } = parsed.data;
      const filter = {};
      if (category) filter.category = category;
      if (severity) filter.severity = severity;
      if (service) filter.service = service;
      if (node_id) filter.node_id = node_id;
      if (verdict) filter.analyst_verdict = verdict;

      const logs = await alertModel
        .find(filter)
        .sort({ timestamp: -1 })
        .limit(limit)
        .lean();

      return res.json({ logs, count: logs.length });
    } catch (err) {
      return next(err);
    }
  });

  app.post('/api/logs', requireApiKey, async (req, res, next) => {
    try {
      const parsed = createAlertsSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({
          error: 'Invalid alert payload.',
          details: parsed.error.issues,
        });
      }

      const docs = parsed.data.map((entry) => ({
        ...entry,
        timestamp: new Date(entry.timestamp),
      }));

      const saved = await alertModel.insertMany(docs, { ordered: true });
      const serialized = saved.map(serializeAlert);

      for (const alert of serialized) {
        io.emit('new_alert', alert);
      }

      return res.status(201).json({
        inserted: serialized.length,
        logs: serialized,
      });
    } catch (err) {
      return next(err);
    }
  });

  app.patch('/api/logs/:id/feedback', requireApiKey, async (req, res, next) => {
    try {
      const { id } = req.params;
      if (!mongoose.isValidObjectId(id)) {
        return res.status(400).json({ error: 'Invalid alert ID.' });
      }

      const parsed = feedbackSchema.safeParse(req.body);
      if (!parsed.success) {
        return res.status(400).json({
          error: 'Invalid feedback payload.',
          details: parsed.error.issues,
        });
      }

      const update = { analyst_verdict: parsed.data.analyst_verdict };
      if (Object.prototype.hasOwnProperty.call(parsed.data, 'corrected_category')) {
        update.corrected_category = parsed.data.corrected_category;
      }

      const updated = await alertModel.findByIdAndUpdate(
        id,
        { $set: update },
        { returnDocument: 'after', runValidators: true }
      );

      if (!updated) {
        return res.status(404).json({ error: 'Alert not found.' });
      }

      const serialized = serializeAlert(updated);
      io.emit('alert_updated', serialized);

      return res.json(serialized);
    } catch (err) {
      return next(err);
    }
  });

  // eslint-disable-next-line no-unused-vars
  app.use((err, _req, res, _next) => {
    if (err && err.type === 'entity.parse.failed') {
      return res.status(400).json({ error: 'Malformed JSON body.' });
    }
    if (err && err.name === 'ValidationError') {
      return res.status(400).json({ error: 'Database validation failed.' });
    }
    return res.status(500).json({ error: 'Internal server error.' });
  });

  return { app, server, io };
}

async function startServer() {
  const config = loadConfig();
  await mongoose.connect(config.mongoUri);
  const { server } = createApp(config);

  server.listen(config.port, () => {
    console.log(`LogSentinel backend listening on port ${config.port}`);
  });

  return server;
}

if (require.main === module) {
  startServer().catch((err) => {
    console.error('Failed to start backend:', err.message);
    process.exit(1);
  });
}

module.exports = { createApp, startServer };
