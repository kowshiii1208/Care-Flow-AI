export interface ProvenanceNotice {
  is_simulated: boolean;
  data_source: string;
  scope_notice: string;
}

export interface CapacitySnapshot {
  date: string;
  department: string;
  expected_demand: number;
  upper_95_demand: number;
  opd_capacity: number | null;
  available_beds: number | null;
  staff_availability: number | null;
  configured_slots_per_staff?: number | null;
  workforce_supported_opd_capacity?: number | null;
  workforce_headroom_slots?: number;
  opd_gap: number | null;
  upper_95_opd_gap?: number | null;
  opd_utilization_pct: number | null;
  estimated_bed_demand: number;
  bed_gap: number | null;
  bed_utilization_pct: number | null;
  staff_gap?: number | null;
  staff_utilization_pct?: number | null;
  bottleneck_resource?: string;
  resource_info_sufficient?: boolean;
  severity: 'NORMAL' | 'WATCH' | 'WARNING' | 'CRITICAL';
  is_simulated: boolean;
}

export interface AlertItem {
  id: string;
  date: string;
  department: string;
  expected_demand: number;
  upper_95_demand: number;
  opd_capacity: number | null;
  opd_gap: number | null;
  utilization_pct: number;
  bottleneck_resource?: string;
  severity: 'NORMAL' | 'WATCH' | 'WARNING' | 'CRITICAL';
  actual_demand: number | null;
  is_false_alarm: boolean;
  is_heuristic_score: boolean;
  is_calibrated_probability: boolean;
  is_simulated: boolean;
}

export interface RecommendationItem {
  id: string;
  department: string;
  target_date: string;
  title: string;
  action_type: string;
  trigger_rule: string;
  rationale: string;
  severity: string;
  expected_demand_gap?: number | null;
  upper_bound_demand_gap?: number | null;
  safety_buffer?: number;
  uncapped_additional_capacity?: number;
  workforce_supported_additional_capacity?: number;
  recommended_additional_capacity?: number;
  insufficient_resource_info?: boolean;
  requires_admin_review?: boolean;
  status: 'PENDING' | 'APPROVED' | 'REJECTED';
  reviewer_note: string;
  reviewed_by: string;
  updated_at?: string | null;
  requires_admin_approval: boolean;
  is_simulated: boolean;
}

export interface DashboardResponse {
  provenance: ProvenanceNotice;
  total_departments: number;
  latest_date: string;
  forecast_start_date: string;
  forecast_end_date: string;
  latest_total_demand: number;
  forecast_7d_total_demand: number;
  avg_opd_utilization_pct: number;
  active_warnings_count: number;
  pending_recommendations_count: number;
  department_snapshots: CapacitySnapshot[];
  upcoming_warnings: AlertItem[];
  recent_recommendations: RecommendationItem[];
}

export interface ForecastPoint {
  date: string;
  predicted_demand: number;
  lower_80: number;
  upper_80: number;
  lower_95: number;
  upper_95: number;
  opd_capacity?: number | null;
}

export interface ForecastResponse {
  provenance: ProvenanceNotice;
  department: string;
  model_name: string;
  horizon: number;
  overall_selected_model?: string;
  model_metadata?: Record<string, unknown>;
  limitation_notice: string;
  history: { date: string; patient_count: number; opd_capacity: number }[];
  forward_forecast: ForecastPoint[];
  test_window_forecast: ForecastPoint[];
}

export interface DemandResponse {
  provenance: ProvenanceNotice;
  correlation_notice: string;
  daily_series: {
    date: string;
    patient_count: number;
    opd_capacity: number;
    avg_temp_c: number;
    aqi: number;
    is_weekend: boolean;
  }[];
  ailment_breakdown: { ailment_category: string; patient_count: number }[];
  weekday_profile: { day_of_week: number; weekday: string; patient_count: number }[];
  monthly_profile: { month: number; patient_count: number }[];
}

export interface BenchmarkRow {
  department: string;
  eval_split: string;
  model_name: string;
  horizon_days: number;
  mae: number;
  rmse: number;
  mape_pct: number | null;
  coverage_80: number;
  coverage_95: number;
  selected_on_val?: boolean;
}

export interface ModelSelectionSummary {
  selection_criterion?: string;
  overall_selected_model?: string;
  overall_mean_val_mae?: number;
  overall_mean_val_rmse?: number;
  overall_runner_up?: string;
  per_department?: {
    department: string;
    selected_model: string;
    mean_val_mae: number;
    mean_val_rmse: number;
    runner_up_model?: string;
    runner_up_mae?: number;
  }[];
}
