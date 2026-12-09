/**
 * Cloudflare Worker entrypoint serving Vite SPA static assets and proxying
 * `/api/*` + `/health` to the configured FastAPI backend (`env.BACKEND_URL`).
 */

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

function normalizeBackendUrl(rawUrl) {
  const trimmed = typeof rawUrl === "string" ? rawUrl.trim().replace(/\/+$/, "") : "";
  if (!trimmed) {
    return null;
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return null;
    }
    return parsed.origin + parsed.pathname.replace(/\/+$/, "");
  } catch {
    return null;
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const isApiRoute = url.pathname === "/api" || url.pathname.startsWith("/api/");
    const isHealthRoute = url.pathname === "/health";

    if (!isApiRoute && !isHealthRoute) {
      return env.ASSETS.fetch(request);
    }

    const backendBase = normalizeBackendUrl(env.BACKEND_URL);
    if (!backendBase) {
      console.log(
        JSON.stringify({
          level: "warn",
          message: "backend_unconfigured",
          method: request.method,
          path: url.pathname,
        }),
      );
      if (isHealthRoute) {
        return jsonResponse(
          {
            status: "backend_unconfigured",
            message:
              "FastAPI backend URL is not connected yet. Set BACKEND_URL on this Cloudflare Worker or rebuild with VITE_API_URL.",
            models: {
              cnn: "not found",
              yolo: "not found",
              classic: "not found",
            },
          },
          503,
        );
      }
      return jsonResponse(
        {
          detail:
            "Backend API is not connected yet. Configure BACKEND_URL on the Cloudflare Worker with your Render/FastAPI URL.",
        },
        503,
      );
    }

    const upstreamUrl = `${backendBase}${url.pathname}${url.search}`;
    const headers = new Headers(request.headers);
    headers.delete("host");
    headers.delete("cf-connecting-ip");
    headers.set("x-forwarded-host", url.host);
    headers.set("x-forwarded-proto", url.protocol.replace(":", ""));

    try {
      const hasBody = request.method !== "GET" && request.method !== "HEAD";
      const upstreamResponse = await fetch(upstreamUrl, {
        method: request.method,
        headers,
        body: hasBody ? request.body : undefined,
        redirect: "manual",
      });
      return new Response(upstreamResponse.body, {
        status: upstreamResponse.status,
        statusText: upstreamResponse.statusText,
        headers: upstreamResponse.headers,
      });
    } catch (error) {
      console.error(
        JSON.stringify({
          level: "error",
          message: "backend_proxy_failed",
          path: url.pathname,
          error: error instanceof Error ? error.message : String(error),
        }),
      );
      return jsonResponse(
        { detail: "Upstream backend unreachable. Please check backend health and retry." },
        502,
      );
    }
  },
};
