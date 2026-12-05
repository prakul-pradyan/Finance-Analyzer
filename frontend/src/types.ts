export interface User {
  id: number;
  email: string;
  role: "user" | "admin";
}

export interface UploadInfo {
  id: number;
  filename: string;
  num_rows: number;
  status: "processing" | "completed" | "failed";
  error: string | null;
  created_at: string;
  mlflow_run_id: string | null;
}

export interface CategorySpend {
  category: string;
  amount: number;
  count: number;
}

export interface Summary {
  total_transactions: number;
  expense_count: number;
  total_spending: number;
  total_income: number;
  avg_expense: number;
  num_anomalies: number;
  top_category: string | null;
  category_spending: CategorySpend[];
  monthly_spending: { month: string; amount: number }[];
  recent_transactions: { date: string; description: string; amount: number; category: string }[];
}

export interface ModelMetrics {
  mae: number;
  rmse: number;
  mase: number;
}

export interface Forecast {
  available: boolean;
  reason?: string;
  horizon_days?: number;
  best_model?: string;
  total_predicted_30d?: number;
  avg_predicted_daily?: number;
  backtest?: { folds: number; origins: string[]; models: Record<string, ModelMetrics>; scale_mae_naive: number };
  conformal?: {
    nominal_coverage: number;
    empirical_coverage: number | null;
    interval_halfwidth: number | null;
    alpha: number;
  };
  forecast?: { date: string; predicted: number; lower: number; upper: number }[];
  backtest_series?: { date: string; actual: number; predicted: number; fold: number }[];
}

export interface Flagged {
  row_index: number;
  date: string;
  amount: number;
  description: string;
  category: string | null;
  score: number;
  explanation: { top_features: { feature: string; value: number; contribution: number }[] } | null;
}

export interface Anomaly {
  available: boolean;
  reason?: string;
  total_expense_rows?: number;
  total_anomalies?: number;
  anomaly_rate?: number;
  threshold?: number;
  flagged?: Flagged[];
}

export interface Segmentation {
  available: boolean;
  reason?: string;
  best_k?: number;
  silhouette_score?: number;
  cluster_profiles?: {
    cluster_id: number;
    label: string;
    num_months: number;
    avg_total_spending: number;
    avg_transactions: number;
    avg_transaction_size: number;
    top_categories: { category: string; amount: number }[];
    months: string[];
  }[];
  points?: { x: number; y: number; cluster: number; label: string; total_spending: number }[];
}

export interface Categorization {
  best_model?: string;
  holdout_accuracy?: number;
  holdout_macro_f1?: number;
  majority_baseline?: { accuracy: number; macro_f1: number };
  model_comparison?: Record<string, { accuracy: number; macro_f1: number }>;
  source_counts: Record<string, number>;
  provider: string;
  skipped?: string;
}

export interface RecurringItem {
  merchant: string;
  cadence: "weekly" | "monthly" | "yearly";
  occurrences: number;
  regularity: number;
  typical_amount: number;
  amount_type: "fixed" | "variable";
  monthly_cost: number;
  last_charged: string;
  next_expected: string;
}

export interface Recurring {
  available: boolean;
  reason?: string;
  items: RecurringItem[];
  monthly_total: number;
  count?: number;
}

export interface Drift {
  available: boolean;
  reason?: string;
  feature?: string;
  psi?: number;
  status?: "stable" | "moderate" | "significant";
  reference_rows?: number;
  upload_rows?: number;
  message?: string | null;
}

export interface Meta {
  warnings: string[];
  llm_fallbacks: number;
  llm_last_error: string | null;
}

export interface TransactionItem {
  id: number;
  date: string | null;
  amount: number;
  description: string | null;
  category: string | null;
  category_source: string | null;
  category_confidence: number | null;
  is_anomaly: boolean;
  anomaly_score: number | null;
  anomaly_explanation: Flagged["explanation"];
}

export interface ChatResponse {
  answer: string;
  provider: string;
  tool_calls: { name: string; input: Record<string, unknown>; output: unknown }[];
}

export interface Insights {
  bullets: string[];
  provider: string;
  ungrounded_numbers: string[];
}
