export function money(n: number | null | undefined, digits = 2): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "–";
  return n.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function pct(n: number | null | undefined, digits = 1): string {
  if (n === null || n === undefined) return "–";
  return `${(n * 100).toFixed(digits)}%`;
}

export const sourceLabel: Record<string, string> = {
  csv: "From your file",
  classifier: "ML classifier",
  local: "Local rules",
  claude: "Claude",
  ollama: "Ollama (local model)",
  classifier_low_confidence: "Classifier (low confidence)",
  unresolved: "Unresolved",
};

// Name of the model provider that wrote a result, for "answered by" and "written by" labels.
export function providerName(provider: string | null | undefined): string {
  switch (provider) {
    case "claude": return "Claude";
    case "ollama": return "Ollama (local model)";
    default: return "local rules";
  }
}
