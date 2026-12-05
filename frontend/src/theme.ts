// Chart colours. These must match the --data-* tokens in styles.css; Recharts sets
// colours as SVG attributes, which cannot read CSS variables.
export const DATA_COLORS = ["#a78bfa", "#38bdf8", "#f472b6", "#fbbf24", "#94a3b8"] as const;

export const SERIES = {
  primary: DATA_COLORS[0],
  compare: "#f5f3ff",
  forecast: DATA_COLORS[0],
  band: DATA_COLORS[0],
  predicted: DATA_COLORS[2],
} as const;

export function seriesColor(i: number): string {
  return DATA_COLORS[i % DATA_COLORS.length];
}

// Recharts axis, grid and tooltip styling for the dark theme (mirrors the --line, --muted
// and --surface tokens in styles.css).
export const CHART = {
  grid: "#2a2540",
  cursor: { fill: "rgba(139, 92, 246, 0.12)" },
  tick: { fill: "#958eb0", fontSize: 12 },
  tooltip: {
    background: "#171425",
    border: "1px solid #3b3558",
    borderRadius: 10,
    color: "#f5f3ff",
    fontSize: 13,
  },
} as const;
