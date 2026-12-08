import { API_BASE } from "../services/api";

/**
 * Escape a single CSV cell per RFC 4180 and protect against formula injection.
 */
export function csvEscape(value) {
  const str = String(value ?? "");
  const safe = /^[=+\-@]/.test(str) ? `'${str}` : str;
  if (/[",\n\r]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function exportToCSV(result) {
  const timestamp = new Date().toISOString().split("T")[0];
  const rows = [
    ["Bacterial Colony Counter - Export"],
    [`Date: ${timestamp}`],
    [`Model: ${(result.model_used || "unknown").toUpperCase()}`],
    [""],
    ["Total Colony Count", result.total_count ?? 0],
    [""],
    ["Class Distribution"],
    ["Class Name", "Count", "Avg Confidence"],
  ];

  (result.class_counts || []).forEach((cls) => {
    const conf =
      cls.confidence !== null && cls.confidence !== undefined
        ? `${(cls.confidence * 100).toFixed(1)}%`
        : "-";
    rows.push([cls.name, cls.count, conf]);
  });

  const csvContent = rows
    .map((row) => row.map(csvEscape).join(","))
    .join("\n");
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);

  const link = document.createElement("a");
  link.href = url;
  link.download = `colony_analysis_${timestamp}.csv`;
  link.click();

  URL.revokeObjectURL(url);
}

export function downloadImage(base64Image, filename = "annotated_result.png") {
  const byteCharacters = atob(base64Image.split(",")[1] || base64Image);
  const byteNumbers = new Array(byteCharacters.length);
  for (let i = 0; i < byteCharacters.length; i++) {
    byteNumbers[i] = byteCharacters.charCodeAt(i);
  }
  const byteArray = new Uint8Array(byteNumbers);
  const blob = new Blob([byteArray], { type: "image/png" });

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();

  URL.revokeObjectURL(url);
}

export async function downloadPDF(analysisId, labName, researcherName) {
  if (!analysisId) return;

  const params = new URLSearchParams();
  if (labName) params.append("lab_name", labName);
  if (researcherName) params.append("researcher_name", researcherName);

  const query = params.toString();
  const url = `${API_BASE}/reports/${analysisId}/pdf${query ? `?${query}` : ""}`;

  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error("Failed to generate PDF");

    const blob = await response.blob();
    const blobUrl = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = blobUrl;
    link.download = `report_${analysisId}_${Date.now()}.pdf`;
    link.click();
    URL.revokeObjectURL(blobUrl);
  } catch (e) {
    console.error("Download failed", e);
    alert("Failed to download PDF report");
  }
}
