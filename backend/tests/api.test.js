'use strict';

const request = require('supertest');
const mongoose = require('mongoose');
const { loadConfig } = require('../src/config');
const { Alert } = require('../src/models/Alert');
const { createApp } = require('../src/server');

const TEST_API_KEY = 'test-only-api-key-value';
const TEST_CONFIG = Object.freeze({
  mongoUri: 'mongodb://localhost:27017/logsentinel_test',
  port: 5000,
  allowedOrigins: ['http://localhost:3000'],
  apiKey: TEST_API_KEY,
});

function buildValidAlert(overrides = {}) {
  return {
    timestamp: '2027-01-01T00:00:00.000Z',
    node_id: 'node-01',
    service: 'auth-service',
    trace_id: 'trace-123',
    event_template: 'Failed login for user <*>',
    raw_message: 'Failed login for user admin',
    severity: 'High',
    category: 'security_auth',
    category_confidence: 0.91,
    point_error: 0.82,
    seq_error: 0.34,
    anomaly_score: 0.71,
    delta_t_sec: 1.25,
    xai: {
      method: 'attention',
      top_tokens: [{ token: 'Failed', weight: 0.63 }],
      recommendation: 'Inspect authentication rate limits and source IP.',
    },
    analyst_verdict: null,
    corrected_category: null,
    ...overrides,
  };
}

function createMocks(readyState = 1) {
  const io = { emit: jest.fn() };
  const connection = { readyState };
  const leanMock = jest.fn().mockResolvedValue([]);
  const limitMock = jest.fn().mockReturnValue({ lean: leanMock });
  const sortMock = jest.fn().mockReturnValue({ limit: limitMock });

  const alertModel = {
    find: jest.fn().mockReturnValue({ sort: sortMock }),
    insertMany: jest.fn().mockImplementation(async (docs) =>
      docs.map((doc, idx) => ({
        _id: new mongoose.Types.ObjectId(),
        ...doc,
        toObject() {
          return { _id: this._id, ...doc };
        },
        _idx: idx,
      }))
    ),
    findByIdAndUpdate: jest.fn(),
  };

  return { io, connection, alertModel, sortMock, limitMock, leanMock };
}

describe('Configuration', () => {
  test('fails fast when required env vars are missing', () => {
    expect(() => loadConfig({})).toThrow(/missing required environment variable/i);
  });

  test('rejects wildcard "*" in ALLOWED_ORIGINS', () => {
    expect(() =>
      loadConfig({
        MONGO_URI: 'mongodb://localhost:27017/test',
        ALLOWED_ORIGINS: '*',
        API_KEY: 'abc',
      })
    ).toThrow(/wildcard/i);
  });
});

describe('Alert schema indexes', () => {
  test('defines indexes on timestamp, node_id, service, category, and analyst_verdict', () => {
    const paths = Alert.schema.paths;
    for (const field of ['timestamp', 'node_id', 'service', 'category', 'analyst_verdict']) {
      expect(paths[field]).toBeDefined();
      expect(paths[field].options.index).toBe(true);
    }
  });
});

describe('LogSentinel backend API', () => {
  test('GET /health is unauthenticated and reports DB status', async () => {
    const connected = createMocks(1);
    const { app: appOk } = createApp(TEST_CONFIG, connected);
    const resOk = await request(appOk).get('/health');
    expect(resOk.status).toBe(200);
    expect(resOk.body).toEqual({ status: 'ok', db: 'connected' });

    const disconnected = createMocks(0);
    const { app: appDown } = createApp(TEST_CONFIG, disconnected);
    const resDown = await request(appDown).get('/health');
    expect(resDown.status).toBe(503);
    expect(resDown.body).toEqual({ status: 'degraded', db: 'disconnected' });
  });

  test('GET /health enforces strict CORS from ALLOWED_ORIGINS', async () => {
    const mocks = createMocks(1);
    const { app } = createApp(TEST_CONFIG, mocks);

    const allowed = await request(app)
      .get('/health')
      .set('Origin', 'http://localhost:3000');
    expect(allowed.headers['access-control-allow-origin']).toBe('http://localhost:3000');

    const disallowed = await request(app)
      .get('/health')
      .set('Origin', 'http://evil.example');
    expect(disallowed.headers['access-control-allow-origin']).toBeUndefined();
  });

  test('GET /api/logs applies query filters and rejects invalid limit', async () => {
    const mocks = createMocks(1);
    const sample = [{ ...buildValidAlert(), _id: '1' }];
    mocks.leanMock.mockResolvedValue(sample);
    const { app } = createApp(TEST_CONFIG, mocks);

    const res = await request(app).get(
      '/api/logs?category=security_auth&severity=High&service=auth-service&node_id=node-01&verdict=confirmed&limit=25'
    );
    expect(res.status).toBe(200);
    expect(res.body).toEqual({ logs: sample, count: 1 });
    expect(mocks.alertModel.find).toHaveBeenCalledWith({
      category: 'security_auth',
      severity: 'High',
      service: 'auth-service',
      node_id: 'node-01',
      analyst_verdict: 'confirmed',
    });
    expect(mocks.limitMock).toHaveBeenCalledWith(25);

    const badLimit = await request(app).get('/api/logs?limit=201');
    expect(badLimit.status).toBe(400);
  });

  test('POST /api/logs returns 401 when X-API-Key is missing or invalid', async () => {
    const mocks = createMocks(1);
    const { app } = createApp(TEST_CONFIG, mocks);

    const missing = await request(app).post('/api/logs').send([buildValidAlert()]);
    expect(missing.status).toBe(401);

    const invalid = await request(app)
      .post('/api/logs')
      .set('X-API-Key', 'wrong-key')
      .send([buildValidAlert()]);
    expect(invalid.status).toBe(401);

    expect(mocks.alertModel.insertMany).not.toHaveBeenCalled();
  });

  test('POST /api/logs rejects invalid category and unknown fields with 400', async () => {
    const mocks = createMocks(1);
    const { app } = createApp(TEST_CONFIG, mocks);

    const badCategory = await request(app)
      .post('/api/logs')
      .set('X-API-Key', TEST_API_KEY)
      .send([buildValidAlert({ category: 'not_a_real_category' })]);
    expect(badCategory.status).toBe(400);

    const extraField = await request(app)
      .post('/api/logs')
      .set('X-API-Key', TEST_API_KEY)
      .send([buildValidAlert({ unexpected: true })]);
    expect(extraField.status).toBe(400);

    expect(mocks.alertModel.insertMany).not.toHaveBeenCalled();
  });

  test('POST /api/logs persists valid alerts and emits new_alert', async () => {
    const mocks = createMocks(1);
    const { app } = createApp(TEST_CONFIG, mocks);

    const res = await request(app)
      .post('/api/logs')
      .set('X-API-Key', TEST_API_KEY)
      .send([buildValidAlert()]);

    expect(res.status).toBe(201);
    expect(res.body.inserted).toBe(1);
    expect(res.body.logs).toHaveLength(1);
    expect(mocks.alertModel.insertMany).toHaveBeenCalledTimes(1);
    expect(mocks.io.emit).toHaveBeenCalledWith('new_alert', expect.objectContaining({
      category: 'security_auth',
      node_id: 'node-01',
    }));
  });

  test('PATCH /api/logs/:id/feedback enforces API key and validation', async () => {
    const mocks = createMocks(1);
    const { app } = createApp(TEST_CONFIG, mocks);
    const validId = new mongoose.Types.ObjectId().toString();

    const unauth = await request(app)
      .patch(`/api/logs/${validId}/feedback`)
      .send({ analyst_verdict: 'confirmed' });
    expect(unauth.status).toBe(401);

    const badId = await request(app)
      .patch('/api/logs/not-an-object-id/feedback')
      .set('X-API-Key', TEST_API_KEY)
      .send({ analyst_verdict: 'confirmed' });
    expect(badId.status).toBe(400);

    const badCategory = await request(app)
      .patch(`/api/logs/${validId}/feedback`)
      .set('X-API-Key', TEST_API_KEY)
      .send({ analyst_verdict: 'false_positive', corrected_category: 'invalid_cat' });
    expect(badCategory.status).toBe(400);
  });

  test('PATCH /api/logs/:id/feedback updates alert and emits alert_updated', async () => {
    const mocks = createMocks(1);
    const validId = new mongoose.Types.ObjectId().toString();
    const updatedDoc = {
      ...buildValidAlert(),
      _id: validId,
      analyst_verdict: 'false_positive',
      corrected_category: 'network_connectivity',
    };
    mocks.alertModel.findByIdAndUpdate.mockResolvedValue({
      toObject: () => updatedDoc,
    });

    const { app } = createApp(TEST_CONFIG, mocks);
    const res = await request(app)
      .patch(`/api/logs/${validId}/feedback`)
      .set('X-API-Key', TEST_API_KEY)
      .send({
        analyst_verdict: 'false_positive',
        corrected_category: 'network_connectivity',
      });

    expect(res.status).toBe(200);
    expect(res.body.analyst_verdict).toBe('false_positive');
    expect(res.body.corrected_category).toBe('network_connectivity');
    expect(mocks.alertModel.findByIdAndUpdate).toHaveBeenCalledWith(
      validId,
      {
        $set: {
          analyst_verdict: 'false_positive',
          corrected_category: 'network_connectivity',
        },
      },
      { returnDocument: 'after', runValidators: true }
    );
    expect(mocks.io.emit).toHaveBeenCalledWith('alert_updated', updatedDoc);
  });

  test('PATCH /api/logs/:id/feedback returns 404 when alert does not exist', async () => {
    const mocks = createMocks(1);
    mocks.alertModel.findByIdAndUpdate.mockResolvedValue(null);
    const { app } = createApp(TEST_CONFIG, mocks);
    const validId = new mongoose.Types.ObjectId().toString();

    const res = await request(app)
      .patch(`/api/logs/${validId}/feedback`)
      .set('X-API-Key', TEST_API_KEY)
      .send({ analyst_verdict: 'confirmed' });

    expect(res.status).toBe(404);
  });
});
