const MODEL_KEYS = {
  blend: "global_wind_uv.json",
  ecmwf: "wind_ecmwf.json",
  gdps: "wind_gdps.json",
  gfs: "wind_gfs.json",
};

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const modelParam = (url.searchParams.get("model") || "blend").toLowerCase();
    const kvKey = MODEL_KEYS[modelParam] || MODEL_KEYS.blend;

    const acceptEncoding = request.headers.get("Accept-Encoding") || "";
    const clientSupportsGzip = acceptEncoding.includes("gzip");

    const cache = caches.default;
    const cacheUrl = new URL(request.url);
    cacheUrl.searchParams.set("_m", kvKey);
    cacheUrl.searchParams.set("_gz", clientSupportsGzip ? "1" : "0");
    const cacheKey = new Request(cacheUrl.toString(), { method: "GET" });

    let cached = await cache.match(cacheKey);
    if (cached) {
      return cached;
    }

    const gzStream = await env.WEATHER_KV.get(kvKey, { type: "stream" });
    if (!gzStream) {
      return new Response("Weather data warming up", { status: 503 });
    }

    const headers = {
      "Content-Type": "application/json; charset=utf-8",
      "Access-Control-Allow-Origin": "*",
      "Cache-Control": "public, max-age=900",
      "Vary": "Accept-Encoding",
    };

    let response;
    if (clientSupportsGzip) {
      headers["Content-Encoding"] = "gzip";
      response = new Response(gzStream, { headers });
    } else {
      const plainStream = gzStream.pipeThrough(new DecompressionStream("gzip"));
      response = new Response(plainStream, { headers });
    }

    ctx.waitUntil(cache.put(cacheKey, response.clone()));
    return response;
  },
};
