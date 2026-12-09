import { describe, expect, it, vi, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { csvEscape } from "../utils/export";
import { API_BASE } from "../services/api";
import AccessGate from "../components/AccessGate";
import ModelSelector from "../components/ModelSelector";
import ResultsDisplay from "../components/ResultsDisplay";
import Analyzer from "../pages/Analyzer";
import worker from "../../worker.js";

describe("Frontend utilities and API config", () => {
  it("csvEscape neutralizes formula prefixes and quotes commas", () => {
    expect(csvEscape("E.coli")).toBe("E.coli");
    expect(csvEscape("=CMD()")).toBe("'=CMD()");
    expect(csvEscape("+SUM(A1)")).toBe("'+SUM(A1)");
    expect(csvEscape("a,b")).toBe('"a,b"');
    expect(csvEscape('say "hi"')).toBe('"say ""hi"""');
  });

  it("resolves API_BASE cleanly without trailing slash", () => {
    expect(API_BASE.endsWith("/")).toBe(false);
    expect(API_BASE).toContain("/api");
  });
});

describe("AccessGate", () => {
  it("renders children directly when VITE_ACCESS_CODE is unset", () => {
    render(
      <AccessGate>
        <div>Unlocked App</div>
      </AccessGate>
    );
    expect(screen.getByText("Unlocked App")).toBeTruthy();
  });
});

describe("ModelSelector", () => {
  it("allows selecting yolo, cnn, and classic models", () => {
    const selected = [];
    render(
      <ModelSelector
        modelType="yolo"
        onModelChange={(m) => selected.push(m)}
      />
    );
    fireEvent.click(screen.getByText("CNN"));
    fireEvent.click(screen.getByText("Classic CV"));
    expect(selected).toEqual(["cnn", "classic"]);
  });
});

describe("ResultsDisplay", () => {
  it("renders normalized bounding boxes without mutating input props", () => {
    const classCounts = [
      { name: "S.aureus", count: 2, confidence: 0.9 },
      { name: "E.coli", count: 5, confidence: 0.95 },
    ];
    const result = {
      total_count: 7,
      model_used: "yolo",
      class_counts: classCounts,
      processed_image: "data:image/png;base64,iVBORw0KGgo=",
      annotated_image: null,
      heatmap_image: null,
      detections: [
        { x: 10, y: 20, w: 30, h: 40, xn: 0.1, yn: 0.2, wn: 0.3, hn: 0.4, label: "E.coli", confidence: 0.95 },
      ],
    };

    const { container } = render(<ResultsDisplay result={result} />);
    expect(screen.getByText("7")).toBeTruthy();
    // Ensure input classCounts array order was not mutated in place
    expect(classCounts[0].name).toBe("S.aureus");
    // Ensure normalized detection box rendered with percentage coordinates (not NaN%)
    const boxEl = container.querySelector('[title*="E.coli"]');
    expect(boxEl).toBeTruthy();
    expect(boxEl.style.left).toBe("10%");
    expect(boxEl.style.top).toBe("20%");
  });
});

describe("Analyzer model fallback", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("defaults to Classic CV when backend /health reports YOLO unavailable", async () => {
    const store = new Map([["tutorialSeen", "true"]]);
    vi.stubGlobal("localStorage", {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => store.set(k, String(v)),
      removeItem: (k) => store.delete(k),
      clear: () => store.clear(),
    });
    vi.spyOn(globalThis, "fetch").mockResolvedValue({
      ok: true,
      json: async () => ({
        status: "healthy",
        models: { cnn: "not found", yolo: "not found", classic: "loaded" },
      }),
    });

    render(
      <MemoryRouter>
        <Analyzer />
      </MemoryRouter>
    );

    await waitFor(() => {
      const classicCard = screen.getByText("Classic CV").closest(".model-option");
      expect(classicCard?.className).toContain("selected");
    });
  });
});

describe("Cloudflare Worker entrypoint", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("returns 503 JSON when BACKEND_URL is unset and serves static assets otherwise", async () => {
    const assetsFetch = vi.fn(async () => new Response("<html>SPA</html>", { status: 200 }));
    const env = { ASSETS: { fetch: assetsFetch }, BACKEND_URL: "" };

    const healthResp = await worker.fetch(new Request("https://app.workers.dev/health"), env);
    expect(healthResp.status).toBe(503);
    const healthJson = await healthResp.json();
    expect(healthJson.status).toBe("backend_unconfigured");

    const apiResp = await worker.fetch(
      new Request("https://app.workers.dev/api/predict", { method: "POST" }),
      env
    );
    expect(apiResp.status).toBe(503);
    const apiJson = await apiResp.json();
    expect(apiJson.detail).toContain("BACKEND_URL");

    const pageResp = await worker.fetch(new Request("https://app.workers.dev/analyzer"), env);
    expect(pageResp.status).toBe(200);
    expect(assetsFetch).toHaveBeenCalledTimes(1);
  });

  it("proxies /api/* requests to configured BACKEND_URL", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ total_count: 3 }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );
    const env = {
      ASSETS: { fetch: vi.fn() },
      BACKEND_URL: "https://api.onrender.com/",
    };

    const resp = await worker.fetch(
      new Request("https://app.workers.dev/api/history/?limit=5", {
        headers: { Host: "app.workers.dev" },
      }),
      env
    );

    expect(resp.status).toBe(200);
    expect(await resp.json()).toEqual({ total_count: 3 });
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(fetchSpy.mock.calls[0][0]).toBe("https://api.onrender.com/api/history/?limit=5");
  });
});
