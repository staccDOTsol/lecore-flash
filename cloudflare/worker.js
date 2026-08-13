/**
 * lecore public front door.
 *
 * RunPod's load balancer rejects every request that does not carry a RunPod
 * API key, and that key is full account access — it can never be handed to
 * OpenRouter or any client. This Worker is the public edge: it holds the
 * RunPod key as a secret, authenticates callers with our own sk-lecore-*
 * keys, answers metadata itself so the GPU endpoint stays scaled to zero,
 * and streams everything else through.
 *
 * Secrets (wrangler secret put):
 *   RUNPOD_API_KEY    - RunPod account key, sent upstream, never exposed
 *   GATEWAY_API_KEYS  - comma-separated sk-lecore-* keys we accept
 * Vars (wrangler.toml):
 *   UPSTREAM_BASE_URL, MODEL_ID, CLIENT_CONTEXT_LENGTH
 */

const LOCAL_GET = new Set(['/', '/v1', '/ping', '/healthz', '/v1/models']);

// Hop-by-hop headers must not be forwarded (RFC 7230 6.1).
const DROP = new Set([
  'host',
  'connection',
  'keep-alive',
  'proxy-authenticate',
  'proxy-authorization',
  'te',
  'trailer',
  'transfer-encoding',
  'upgrade',
  'content-length',
]);

function json(body, status = 200, extra = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json', ...extra },
  });
}

function apiError(message, code, status) {
  return json({ error: { message, type: 'invalid_request_error', code } }, status);
}

function modelsPayload(env) {
  const id = env.MODEL_ID || 'deepseek-v4-flash';
  const ctx = Number(env.CLIENT_CONTEXT_LENGTH || '8000000');
  return {
    object: 'list',
    data: [
      {
        id,
        object: 'model',
        created: 1710000000,
        owned_by: 'lecore',
        context_length: ctx,
        max_model_len: ctx,
        architecture: { modality: 'text->text', instruct_type: 'deepseek' },
        top_provider: {
          context_length: ctx,
          max_completion_tokens: 8192,
          is_moderated: false,
        },
      },
    ],
  };
}

/** Constant-time-ish compare so a wrong key cannot be probed byte by byte. */
function safeEqual(a, b) {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

function callerKey(request) {
  const auth = request.headers.get('authorization') || '';
  if (!auth.toLowerCase().startsWith('bearer ')) return '';
  return auth.slice(7).trim();
}

function keyAccepted(env, token) {
  if (!token) return false;
  const allowed = (env.GATEWAY_API_KEYS || '')
    .split(',')
    .map((k) => k.trim())
    .filter(Boolean);
  return allowed.some((k) => safeEqual(k, token));
}

/**
 * Preemptively start a GPU worker so the first chat is not a cold 156GB load.
 *
 * COST: idleTimeout on the endpoint is 600s, so every warm keeps 2xH200 alive
 * for at least ten minutes whether or not a chat follows. Unthrottled warming
 * on /v1/models would let a polling client hold the GPU up permanently, so
 * this is gated two ways:
 *   WARM_MODE=auth (default) - only callers holding a valid gateway key warm
 *                              it; anonymous discovery pollers do not
 *   WARM_MODE=all            - any /v1/models hit warms it (expensive)
 *   WARM_MODE=off            - never warm; first chat pays the cold start
 * plus a KV cooldown so bursts collapse into one wake.
 */
const WARM_MARKER = 'https://lecore.invalid/warm-marker';

async function warmUpstream(env) {
  const cooldown = Number(env.WARM_COOLDOWN_S || '600');
  // Cache API, not KV: KV's free-tier daily write cap makes the throttle the
  // most likely thing to fail, and a failed throttle must not block the warm.
  // The cache is per-colo so several colos may each warm once, which is
  // harmless — workersMax is 1, so RunPod cannot start a second worker.
  let cache = null;
  try {
    cache = caches.default;
    if (await cache.match(WARM_MARKER)) return; // still cooling down
  } catch {
    cache = null; // no cache available: warm anyway rather than not at all
  }

  const base = env.UPSTREAM_BASE_URL.replace(/\/+$/, '');
  try {
    // /healthz, NOT /ping: /ping is the load balancer's own health path and
    // may be answered by RunPod's proxy without ever reaching a worker, which
    // would scale nothing. /healthz is a plain gateway route (no auth), so
    // serving it requires a live worker — that is what forces the scale-up.
    await fetch(`${base}/healthz`, {
      headers: { Authorization: `Bearer ${env.RUNPOD_API_KEY}` },
    });
  } catch {
    // Warming is best-effort; a failure must never affect the client response.
    return;
  }

  if (cache) {
    try {
      await cache.put(
        WARM_MARKER,
        new Response('1', {
          headers: { 'cache-control': `max-age=${Math.max(60, cooldown)}` },
        }),
      );
    } catch {
      // Losing the marker only means we may warm again sooner than intended.
    }
  }
}

function shouldWarm(env, request) {
  const mode = (env.WARM_MODE || 'auth').toLowerCase();
  if (mode === 'off') return false;
  if (!env.UPSTREAM_BASE_URL || !env.RUNPOD_API_KEY) return false;
  if (mode === 'all') return true;
  return keyAccepted(env, callerKey(request));
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const path = url.pathname.replace(/\/+$/, '') || '/';

    // Metadata and health: answered at the edge, GPU endpoint stays asleep.
    if (request.method === 'GET' && LOCAL_GET.has(path)) {
      if (path === '/v1/models') {
        // Discovery is a signal that a chat is probably coming. Fire the wake
        // in the background so the listing still returns in ~100ms.
        if (shouldWarm(env, request)) ctx.waitUntil(warmUpstream(env));
        return json(modelsPayload(env));
      }
      if (path === '/ping' || path === '/healthz') {
        return json({ status: 'ok', ready: true });
      }
      return json({ ok: true, service: 'lecore', model: env.MODEL_ID || 'deepseek-v4-flash' });
    }

    if (!env.UPSTREAM_BASE_URL) {
      return apiError('Inference upstream not configured.', 'upstream_unconfigured', 503);
    }
    if (!env.RUNPOD_API_KEY) {
      return apiError('Front door missing upstream credential.', 'upstream_unconfigured', 503);
    }

    // Authenticate the caller here so an unauthenticated request never wakes
    // a GPU worker — waking one costs real money.
    const token = callerKey(request);
    if (!keyAccepted(env, token)) {
      return apiError(
        'Missing or invalid API key. Expected Authorization: Bearer sk-lecore-...',
        'invalid_api_key',
        401,
      );
    }

    // Cloudflare caps request bodies (~100MB on Free/Pro) well below the
    // gateway's 512MB. Say so plainly instead of letting the edge return an
    // opaque 413 that looks like the model choked.
    const declared = Number(request.headers.get('content-length') || '0');
    const cap = Number(env.MAX_BODY_BYTES || String(95 * 1024 * 1024));
    if (declared && declared > cap) {
      return apiError(
        `Request body ${declared} bytes exceeds the ${cap}-byte edge limit. ` +
          'Prompts this large must go direct to the inference endpoint.',
        'body_too_large',
        413,
      );
    }

    const headers = new Headers();
    for (const [k, v] of request.headers) {
      if (!DROP.has(k.toLowerCase())) headers.set(k, v);
    }
    // RunPod's LB consumes Authorization; the gateway reads the caller's key
    // from X-Client-Authorization (see require_tenant in app.py).
    headers.set('Authorization', `Bearer ${env.RUNPOD_API_KEY}`);
    headers.set('X-Client-Authorization', `Bearer ${token}`);

    const target = `${env.UPSTREAM_BASE_URL.replace(/\/+$/, '')}${url.pathname}${url.search}`;
    const init = { method: request.method, headers };
    if (!['GET', 'HEAD'].includes(request.method)) {
      init.body = request.body;
      init.duplex = 'half'; // required to stream a request body
    }

    let upstream;
    try {
      upstream = await fetch(target, init);
    } catch (err) {
      return apiError(`Inference upstream unreachable: ${err}`, 'upstream_unreachable', 502);
    }

    const out = new Headers();
    for (const [k, v] of upstream.headers) {
      if (!DROP.has(k.toLowerCase())) out.set(k, v);
    }
    return new Response(upstream.body, { status: upstream.status, headers: out });
  },
};
