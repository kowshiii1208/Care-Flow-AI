import type {
  AlertItem,
  BenchmarkRow,
  CapacitySnapshot,
  DashboardResponse,
  DemandResponse,
  ForecastResponse,
  ModelSelectionSummary,
  ProvenanceNotice,
  RecommendationItem,
} from '../types/careflow';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API error (${res.status}): ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => fetchJson<{ status: string; is_simulated: boolean; departments: string[] }>('/api/v1/health'),
  getDashboard: () => fetchJson<DashboardResponse>('/api/v1/dashboard'),
  getDemand: (department?: string, days = 90) => {
    const params = new URLSearchParams({ days: String(days) });
    if (department) params.set('department', department);
    return fetchJson<DemandResponse>(`/api/v1/demand?${params.toString()}`);
  },
  getForecasts: (department: string, model: string, horizon: number) => {
    const params = new URLSearchParams({ department, model, horizon: String(horizon) });
    return fetchJson<ForecastResponse>(`/api/v1/forecasts?${params.toString()}`);
  },
  getCapacity: (opdMultiplier: number, bedAdmissionRate: number, department?: string) => {
    const params = new URLSearchParams({
      opd_multiplier: String(opdMultiplier),
      bed_admission_rate: String(bedAdmissionRate),
    });
    if (department) params.set('department', department);
    return fetchJson<{
      provenance: ProvenanceNotice;
      is_heuristic_score: boolean;
      is_calibrated_probability: boolean;
      items: CapacitySnapshot[];
    }>(`/api/v1/capacity?${params.toString()}`);
  },
  getAlerts: () =>
    fetchJson<{
      provenance: ProvenanceNotice;
      heuristic_notice: string;
      forward_alerts: AlertItem[];
      historical_false_alarm_audit: {
        alerts: AlertItem[];
        triggered_warning_count: number;
        false_alarm_count: number;
        false_alarm_rate_pct: number;
      };
    }>('/api/v1/alerts'),
  getRecommendations: (status?: string) => {
    const params = new URLSearchParams();
    if (status && status !== 'ALL') params.set('status', status);
    const qs = params.toString();
    return fetchJson<{ provenance: ProvenanceNotice; items: RecommendationItem[] }>(
      `/api/v1/recommendations${qs ? `?${qs}` : ''}`
    );
  },
  decideRecommendation: (
    id: string,
    decision: 'APPROVED' | 'REJECTED',
    reviewerNote: string,
    reviewedBy = 'Operations Director'
  ) =>
    fetchJson<RecommendationItem>(`/api/v1/recommendations/${encodeURIComponent(id)}/decision`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        decision,
        reviewer_note: reviewerNote,
        reviewed_by: reviewedBy,
      }),
    }),
  getBenchmarks: () =>
    fetchJson<{
      provenance: ProvenanceNotice;
      summary: {
        horizon_days: number;
        model_name: string;
        mae: number;
        rmse: number;
        mape_pct: number | null;
        coverage_80: number;
        coverage_95: number;
      }[];
      rows: BenchmarkRow[];
      selection?: ModelSelectionSummary;
    }>('/api/v1/models/benchmarks'),
};
