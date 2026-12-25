const ALLOWED_KWB_ROUTE = /^(glb_(blend|ecmwf|gdps|gfs)_d[12]\.kwb|reg_(blend|ecmwf|gdps|gfs)\.kwb)$/;

const IST_OFFSET_MS = 330 * 60 * 1000;
const SLOT_MS = 3 * 60 * 60 * 1000;
const PHASE_MS = 60 * 60 * 1000; // 01:00, 04:00, 07:00, 10:00, ... IST
const FRESH_WINDOW_LEAD_MS = 70 * 60 * 1000; // cron 25 */3 * * * UTC (~65m before unlock) + 5m margin
const STALE_MANIFEST_TTL_SEC = 120; // 2 min when any model file is still old
const KWB_CACHE_TTL_SEC = 86400; // 24h (keyed by content-hash ?v=<ver>)

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Expose-Headers": "ETag",
  "Vary": "Accept-Encoding",
};

function normalizeEtagToken(token) {
  let s = token.trim();
  if (s.startsWith("W/")) {
    s = s.slice(2).trim();
  }
  if (s.length >= 2 && s.startsWith('"') && s.endsWith('"')) {
    s = s.slice(1, -1);
  }
  return s;
}

function ifNoneMatchMatches(ifNoneMatchHeader, currentEtag) {
  if (!ifNoneMatchHeader || !currentEtag) return false;
  const target = normalizeEtagToken(currentEtag);
  if (!target) return false;
  for (const rawPart of ifNoneMatchHeader.split(",")) {
    const part = rawPart.trim();
    if (part === "*") return true;
    if (normalizeEtagToken(part) === target) return true;
  }
  return false;
}

function computeSimpleEtag(text) {
  // Fast deterministic FNV-1a 64-bit-like hex pair + byte length for tiny manifest.json
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b1;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= c + i;
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  }
  return `"m-${text.length.toString(16)}-${h1.toString(16)}-${h2.toString(16)}"`;
}

function notModifiedResponse(etag, cacheControl) {
  const headers = {
    ...CORS_HEADERS,
    "Cache-Control": cacheControl,
  };
  if (etag) headers["ETag"] = etag;
  return new Response(null, { status: 304, headers });
}

function computeManifestCacheTtlSec(manifestJson, nowMs) {
  const istNow = nowMs + IST_OFFSET_MS;
  const lastIstSlot = Math.floor((istNow - PHASE_MS) / SLOT_MS) * SLOT_MS + PHASE_MS;
  const lastUnlockMs = lastIstSlot - IST_OFFSET_MS;
  const nextUnlockMs = lastUnlockMs + SLOT_MS;

  const files = manifestJson?.files;
  const entries = files && typeof files === "object" ? Object.values(files) : [];
  if (entries.length === 0) return STALE_MANIFEST_TTL_SEC;

  const freshThresholdMs = lastUnlockMs - FRESH_WINDOW_LEAD_MS;
  const allFilesFresh = entries.every((entry) => {
    const ts = Date.parse(entry?.generatedAtUtc || "");
    return Number.isFinite(ts) && ts >= freshThresholdMs;
  });

  if (!allFilesFresh) return STALE_MANIFEST_TTL_SEC;

  const remainingSec = Math.floor((nextUnlockMs - nowMs) / 1000);
  return Math.min(10800, Math.max(5, remainingSec));
}

async function readManifestJson(url, env, ctx) {
  const cache = caches.default;
  const cacheKey = new Request(`${url.origin}/manifest.json`, { method: "GET" });

  try {
    const cached = await cache.match(cacheKey);
    if (cached) {
      const rawText = await cached.text();
      const json = JSON.parse(rawText);
      const etag = cached.headers.get("ETag") || computeSimpleEtag(rawText);
      return { text: rawText, etag, json };
    }
  } catch (_) {}

  const rawText = await env.WEATHER_KV.get("manifest.json", { type: "text" });
  if (!rawText) return null;

  let json;
  try {
    json = JSON.parse(rawText);
  } catch (_) {
    return null;
  }

  const etag = computeSimpleEtag(rawText);
  const ttlSec = computeManifestCacheTtlSec(json, Date.now());
  const cacheResp = new Response(rawText, {
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": `public, max-age=${ttlSec}`,
      "ETag": etag,
    },
  });
  try {
    ctx.waitUntil(cache.put(cacheKey, cacheResp).catch(() => {}));
  } catch (_) {}

  return { text: rawText, etag, json };
}

export default {
  async fetch(request, env, ctx) {
    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          ...CORS_HEADERS,
          "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
          "Access-Control-Allow-Headers": "If-None-Match, Accept, Accept-Encoding",
        },
      });
    }

    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method Not Allowed", { status: 405, headers: CORS_HEADERS });
    }

    const url = new URL(request.url);
    const kvKey = url.pathname.replace(/^\/+/, "");
    const ifNoneMatch = request.headers.get("If-None-Match");

    // Route 1: /manifest.json (smart edge cache; client always receives no-store)
    if (kvKey === "manifest.json") {
      const manifest = await readManifestJson(url, env, ctx);
      if (!manifest) {
        return new Response("Manifest warming up", { status: 503, headers: CORS_HEADERS });
      }
      if (ifNoneMatchMatches(ifNoneMatch, manifest.etag)) {
        return notModifiedResponse(manifest.etag, "no-store");
      }
      const headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "ETag": manifest.etag,
        ...CORS_HEADERS,
      };
      return new Response(request.method === "HEAD" ? null : manifest.text, { headers });
    }

    // Route 2: /glb_<m>_d1.kwb, /glb_<m>_d2.kwb, /reg_<m>.kwb ONLY
    if (!ALLOWED_KWB_ROUTE.test(kvKey)) {
      return new Response("Not Found", { status: 404, headers: CORS_HEADERS });
    }

    const acceptEncoding = request.headers.get("Accept-Encoding") || "";
    const clientSupportsGzip = acceptEncoding.toLowerCase().includes("gzip");

    // Check manifest.json first so matching ETags and HEAD requests skip reading the .kwb blob
    const manifest = await readManifestJson(url, env, ctx);
    const fileMeta = manifest?.json?.files?.[kvKey];
    const ver = fileMeta?.ver;
    const etag = ver ? `"${ver}"` : null;
    if (etag && ifNoneMatchMatches(ifNoneMatch, etag)) {
      return notModifiedResponse(etag, "no-store");
    }

    const headers = {
      "Content-Type": "application/octet-stream",
      "Cache-Control": "no-store",
      ...CORS_HEADERS,
    };
    if (etag) {
      headers["ETag"] = etag;
    }

    // HEAD requests avoid opening the .kwb KV stream
    if (request.method === "HEAD") {
      if (!fileMeta) {
        return new Response("Weather data warming up", { status: 503, headers: CORS_HEADERS });
      }
      if (clientSupportsGzip) {
        headers["Content-Encoding"] = "gzip";
      }
      return new Response(null, { status: 200, headers });
    }

    const cache = caches.default;
    const kwbCacheKey = ver
      ? new Request(`${url.origin}/${kvKey}?v=${encodeURIComponent(ver)}`, { method: "GET" })
      : null;

    let gzStream = null;
    if (kwbCacheKey) {
      try {
        const cached = await cache.match(kwbCacheKey);
        if (cached && cached.body) {
          gzStream = cached.body;
        }
      } catch (_) {}
    }

    if (!gzStream) {
      const kvStream = await env.WEATHER_KV.get(kvKey, { type: "stream" });
      if (!kvStream) {
        return new Response("Weather data warming up", { status: 503, headers: CORS_HEADERS });
      }
      if (kwbCacheKey) {
        try {
          const [toCache, toClient] = kvStream.tee();
          gzStream = toClient;
          // Store raw gzip bytes WITHOUT Content-Encoding so cache.match() returns them verbatim
          const cacheResp = new Response(toCache, {
            headers: {
              "Content-Type": "application/octet-stream",
              "Cache-Control": `public, max-age=${KWB_CACHE_TTL_SEC}`,
              ...(etag ? { ETag: etag } : {}),
            },
          });
          ctx.waitUntil(cache.put(kwbCacheKey, cacheResp).catch(() => {}));
        } catch (_) {
          gzStream = kvStream;
        }
      } else {
        gzStream = kvStream;
      }
    }

    if (clientSupportsGzip) {
      headers["Content-Encoding"] = "gzip";
      // Prevent Cloudflare from double-gzipping pre-compressed KV bytes
      return new Response(gzStream, { headers, encodeBody: "manual" });
    }
    const plainStream = gzStream.pipeThrough(new DecompressionStream("gzip"));
    return new Response(plainStream, { headers });
  },

  async scheduled(event, env, ctx) {
    const dispatch = async () => {
      if (!env.GH_DISPATCH_TOKEN) {
        console.warn("Cron dispatch skipped: GH_DISPATCH_TOKEN secret is not configured.");
        return;
      }

      const repo = env.GH_REPO || "satheesh2424/kadalodi-weather-data";
      const workflowFile = env.GH_WORKFLOW_FILE || "update_wind.yml";
      const ref = env.GH_WORKFLOW_REF || "main";
      const dispatchUrl = `https://api.github.com/repos/${repo}/actions/workflows/${workflowFile}/dispatches`;

      try {
        const res = await fetch(dispatchUrl, {
          method: "POST",
          headers: {
            "Authorization": `Bearer ${env.GH_DISPATCH_TOKEN}`,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "Kadalodi-Cron-Trigger/1.0",
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ ref }),
        });

        if (res.status === 204) {
          console.log(
            `Cron dispatch succeeded: ${repo}/${workflowFile}@${ref} (cron=${event?.cron || "manual"}, HTTP 204)`
          );
          return;
        }

        const errText = (await res.text()).slice(0, 300);
        console.error(
          `Cron dispatch failed: ${repo}/${workflowFile}@${ref} (HTTP ${res.status}): ${errText}`
        );
      } catch (err) {
        console.error(`Cron dispatch error for ${repo}/${workflowFile}@${ref}: ${err?.message || err}`);
      }
    };

    ctx.waitUntil(dispatch());
  },
};
