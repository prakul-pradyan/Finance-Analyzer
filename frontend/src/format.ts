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
  classifier_low_confidence: "Classifier (low confidence)",
  unresolved: "Unresolved",
};
