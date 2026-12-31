'use strict';

const crypto = require('crypto');

function sha256(value) {
  return crypto.createHash('sha256').update(value, 'utf8').digest();
}

function createApiKeyAuth(expectedApiKey) {
  if (typeof expectedApiKey !== 'string' || expectedApiKey.length === 0) {
    throw new Error('API key middleware requires a non-empty API key.');
  }

  const expectedDigest = sha256(expectedApiKey);

  return function requireApiKey(req, res, next) {
    const provided = req.get('X-API-Key');
    if (typeof provided !== 'string' || provided.length === 0) {
      return res.status(401).json({ error: 'Unauthorized: missing X-API-Key header.' });
    }

    const providedDigest = sha256(provided);
    if (!crypto.timingSafeEqual(providedDigest, expectedDigest)) {
      return res.status(401).json({ error: 'Unauthorized: invalid X-API-Key header.' });
    }

    return next();
  };
}

module.exports = { createApiKeyAuth };
