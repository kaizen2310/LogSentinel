'use strict';

/**
 * Lightweight zero-dependency sliding-window rate limiter per client IP.
 */
function createRateLimiter({
  windowMs = Number(process.env.RATE_LIMIT_WINDOW_MS || 60000),
  maxRequests = Number(process.env.RATE_LIMIT_MAX_REQ || 120),
} = {}) {
  const hits = new Map();

  return function rateLimit(req, res, next) {
    if (!Number.isFinite(maxRequests) || maxRequests <= 0) {
      return next();
    }
    const now = Date.now();
    const cutoff = now - windowMs;
    const ip = req.ip || req.socket?.remoteAddress || 'unknown';

    let timestamps = hits.get(ip);
    if (!timestamps) {
      timestamps = [];
      hits.set(ip, timestamps);
    }

    while (timestamps.length > 0 && timestamps[0] < cutoff) {
      timestamps.shift();
    }

    if (timestamps.length >= maxRequests) {
      const retryAfterSec = Math.max(1, Math.ceil((timestamps[0] + windowMs - now) / 1000));
      res.set('Retry-After', String(retryAfterSec));
      return res.status(429).json({
        error: 'Too many requests. Please slow down.',
        retry_after_sec: retryAfterSec,
      });
    }

    timestamps.push(now);
    return next();
  };
}

module.exports = { createRateLimiter };
