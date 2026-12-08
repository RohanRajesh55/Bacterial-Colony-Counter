import { describe, expect, it } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { csvEscape } from "../utils/export";
import { API_BASE } from "../services/api";
import AccessGate from "../components/AccessGate";
import ModelSelector from "../components/ModelSelector";
import ResultsDisplay from "../components/ResultsDisplay";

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
