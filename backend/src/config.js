'use strict';

const path = require('path');
const dotenv = require('dotenv');

// Load root .env first (shared monorepo config), then optional backend/.env
dotenv.config({ path: path.resolve(__dirname, '../../.env'), quiet: true });
dotenv.config({ path: path.resolve(__dirname, '../.env'), quiet: true });

const REQUIRED_VARS = ['MONGO_URI', 'ALLOWED_ORIGINS', 'API_KEY'];

function parseAllowedOrigins(rawOrigins) {
  const origins = rawOrigins
    .split(',')
    .map((origin) => origin.trim())
    .filter(Boolean);

  if (origins.length === 0) {
    throw new Error('Configuration error: ALLOWED_ORIGINS must contain at least one origin.');
  }

  if (origins.includes('*')) {
    throw new Error('Configuration error: ALLOWED_ORIGINS must not contain wildcard "*".');
  }

  return origins;
}

function parsePort(rawPort) {
  if (rawPort === undefined || rawPort === '') {
    return 5000;
  }
  const port = Number(rawPort);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`Configuration error: BACKEND_PORT must be an integer between 1 and 65535.`);
  }
  return port;
}

function loadConfig(env = process.env) {
  const missing = REQUIRED_VARS.filter((name) => !env[name] || !String(env[name]).trim());
  if (missing.length > 0) {
    throw new Error(`Configuration error: missing required environment variable(s): ${missing.join(', ')}`);
  }

  return Object.freeze({
    mongoUri: String(env.MONGO_URI).trim(),
    port: parsePort(env.BACKEND_PORT),
    allowedOrigins: parseAllowedOrigins(String(env.ALLOWED_ORIGINS)),
    apiKey: String(env.API_KEY).trim(),
  });
}

module.exports = {
  loadConfig,
  parseAllowedOrigins,
  parsePort,
};
