const ALLOWED_KWB_ROUTE = /^(glb_(blend|ecmwf|gdps|gfs)_d[12]\.kwb|reg_(blend|ecmwf|gdps|gfs)\.kwb)$/;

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

async function readManifestJson(env, cache, ctx) {
  const manifestCacheKey = new Request("https://kadalodi-internal.local/manifest.json", {
    method: "GET",
  });
  let cached = await cache.match(manifestCacheKey);
  if (cached) {
    try {
      const text = await cached.text();
      return {
        text,
        etag: cached.headers.get("ETag") || computeSimpleEtag(text),
        json: JSON.parse(text),
      };
    } catch (_) {
      // Fall through to KV read if cache entry is unreadable
    }
  }

  const rawText = await env.WEATHER_KV.get("manifest.json", { type: "text" });
  if (!rawText) return null;

  let json;
  try {
    json = JSON.parse(rawText);
  } catch (_) {
    return null;
  }

  const etag = computeSimpleEtag(rawText);
  const cacheResp = new Response(rawText, {
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "public, max-age=120",
      "ETag": etag,
      ...CORS_HEADERS,
    },
  });
  ctx.waitUntil(cache.put(manifestCacheKey, cacheResp));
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
    const cache = caches.default;

    // Route 1: /manifest.json
    if (kvKey === "manifest.json") {
      const manifest = await readManifestJson(env, cache, ctx);
      if (!manifest) {
        return new Response("Manifest warming up", { status: 503, headers: CORS_HEADERS });
      }
      if (ifNoneMatchMatches(ifNoneMatch, manifest.etag)) {
        return notModifiedResponse(manifest.etag, "public, max-age=120");
      }
      const headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "public, max-age=120",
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

    const cacheUrl = new URL(`${url.origin}/${kvKey}`);
    cacheUrl.searchParams.set("_gz", clientSupportsGzip ? "1" : "0");
    const cacheKey = new Request(cacheUrl.toString(), { method: "GET" });

    // Edge cache HIT: validate ETag without touching KV
    const cached = await cache.match(cacheKey);
    if (cached) {
      const cachedEtag = cached.headers.get("ETag");
      if (cachedEtag && ifNoneMatchMatches(ifNoneMatch, cachedEtag)) {
        return notModifiedResponse(cachedEtag, "public, max-age=900");
      }
      if (request.method === "HEAD") {
        return new Response(null, { status: cached.status, headers: cached.headers });
      }
      return cached;
    }

    // Edge cache MISS: inspect tiny manifest.json first so matching ETags skip reading the .kwb blob
    const manifest = await readManifestJson(env, cache, ctx);
    const ver = manifest?.json?.files?.[kvKey]?.ver;
    const etag = ver ? `"${ver}"` : null;
    if (etag && ifNoneMatchMatches(ifNoneMatch, etag)) {
      return notModifiedResponse(etag, "public, max-age=900");
    }

    const gzStream = await env.WEATHER_KV.get(kvKey, { type: "stream" });
    if (!gzStream) {
      return new Response("Weather data warming up", { status: 503, headers: CORS_HEADERS });
    }

    const headers = {
      "Content-Type": "application/octet-stream",
      "Cache-Control": "public, max-age=900",
      ...CORS_HEADERS,
    };
    if (etag) {
      headers["ETag"] = etag;
    }

    let response;
    if (clientSupportsGzip) {
      headers["Content-Encoding"] = "gzip";
      // Prevent Cloudflare from double-gzipping pre-compressed KV bytes
      response = new Response(gzStream, { headers, encodeBody: "manual" });
    } else {
      const plainStream = gzStream.pipeThrough(new DecompressionStream("gzip"));
      response = new Response(plainStream, { headers });
    }

    ctx.waitUntil(cache.put(cacheKey, response.clone()));
    if (request.method === "HEAD") {
      return new Response(null, { status: 200, headers });
    }
    return response;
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
