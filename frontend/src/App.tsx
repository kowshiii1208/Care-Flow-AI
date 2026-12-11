import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CalendarDays,
  CheckCircle2,
  ClipboardCheck,
  Download,
  Gauge,
  ShieldAlert,
  TrendingUp,
  XCircle,
} from 'lucide-react';
import { api } from './api/client';
import { BarChartCard } from './components/BarChartCard';
import { ForecastChart } from './components/ForecastChart';
import type {
  AlertItem,
  BenchmarkRow,
  CapacitySnapshot,
  DashboardResponse,
  DemandResponse,
  ForecastResponse,
  ModelSelectionSummary,
  RecommendationItem,
} from './types/careflow';

type TabKey = 'overview' | 'forecast' | 'seasonal' | 'capacity' | 'recommendations' | 'benchmarks';

const SEVERITY_BADGE: Record<string, string> = {
  CRITICAL: 'bg-rose-100 text-rose-800 border-rose-200',
  WARNING: 'bg-amber-100 text-amber-800 border-amber-200',
  WATCH: 'bg-sky-100 text-sky-800 border-sky-200',
  NORMAL: 'bg-emerald-100 text-emerald-800 border-emerald-200',
};

const STATUS_BADGE: Record<string, string> = {
  PENDING: 'bg-amber-50 text-amber-800 border-amber-200',
  APPROVED: 'bg-emerald-50 text-emerald-800 border-emerald-200',
  REJECTED: 'bg-slate-100 text-slate-600 border-slate-300',
};

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [departments, setDepartments] = useState<string[]>([]);
  const [selectedDept, setSelectedDept] = useState<string>('General Medicine');
  const [selectedModel, setSelectedModel] = useState<string>('sarimax');
  const [selectedHorizon, setSelectedHorizon] = useState<number>(14);

  const [opdMultiplier, setOpdMultiplier] = useState<number>(1.0);
  const [bedRate, setBedRate] = useState<number>(0.28);
  const [recFilter, setRecFilter] = useState<string>('ALL');
  const [benchHorizon, setBenchHorizon] = useState<number>(14);

  const [dashboard, setDashboard] = useState<DashboardResponse | null>(null);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [demand, setDemand] = useState<DemandResponse | null>(null);
  const [capacityItems, setCapacityItems] = useState<CapacitySnapshot[]>([]);
  const [alertsData, setAlertsData] = useState<{
    heuristic_notice: string;
    forward_alerts: AlertItem[];
    historical_false_alarm_audit: {
      triggered_warning_count: number;
      false_alarm_count: number;
      false_alarm_rate_pct: number;
    };
  } | null>(null);
  const [recommendations, setRecommendations] = useState<RecommendationItem[]>([]);
  const [benchmarks, setBenchmarks] = useState<{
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
  } | null>(null);
  const [benchDeptFilter, setBenchDeptFilter] = useState<string>('ALL');

  const [busyId, setBusyId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([
      api.getHealth(),
      api.getDashboard(),
      api.getAlerts(),
      api.getBenchmarks(),
    ])
      .then(([health, dash, alerts, bench]) => {
        setDepartments(health.departments);
        setDashboard(dash);
        setAlertsData(alerts);
        setBenchmarks(bench);
      })
      .catch((err) => setErrorMsg(String(err)));
  }, []);

  useEffect(() => {
    api
      .getForecasts(selectedDept, selectedModel, selectedHorizon)
      .then(setForecast)
      .catch((err) => setErrorMsg(String(err)));
  }, [selectedDept, selectedModel, selectedHorizon]);

  useEffect(() => {
    api
      .getDemand(activeTab === 'seasonal' ? selectedDept : undefined, 90)
      .then(setDemand)
      .catch((err) => setErrorMsg(String(err)));
  }, [activeTab, selectedDept]);

  useEffect(() => {
    api
      .getCapacity(opdMultiplier, bedRate)
      .then((res) => setCapacityItems(res.items))
      .catch((err) => setErrorMsg(String(err)));
  }, [opdMultiplier, bedRate]);

  useEffect(() => {
    api
      .getRecommendations(recFilter)
      .then((res) => setRecommendations(res.items))
      .catch((err) => setErrorMsg(String(err)));
  }, [recFilter]);

  async function handleDecision(id: string, decision: 'APPROVED' | 'REJECTED') {
    setBusyId(id);
    try {
      const updated = await api.decideRecommendation(
        id,
        decision,
        decision === 'APPROVED'
          ? 'Approved for operational schedule staging.'
          : 'Deferred by operations administrator.'
      );
      setRecommendations((prev) => prev.map((r) => (r.id === id ? updated : r)));
      const dash = await api.getDashboard();
      setDashboard(dash);
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setBusyId(null);
    }
  }

  const navItems: { key: TabKey; label: string; icon: React.ReactNode }[] = [
    { key: 'overview', label: 'Executive Dashboard', icon: <Activity className="w-4 h-4" /> },
    { key: 'forecast', label: 'Demand Forecasting', icon: <TrendingUp className="w-4 h-4" /> },
    { key: 'seasonal', label: 'Seasonal Intelligence', icon: <CalendarDays className="w-4 h-4" /> },
    { key: 'capacity', label: 'Capacity & Warnings', icon: <Gauge className="w-4 h-4" /> },
    { key: 'recommendations', label: 'Recommendations', icon: <ClipboardCheck className="w-4 h-4" /> },
    { key: 'benchmarks', label: 'Benchmarks & Reports', icon: <BarChart3 className="w-4 h-4" /> },
  ];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Persistent Top Provenance & Safety Banner */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-teal-700 text-white font-bold text-sm">
              CF
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-900">CareFlow AI</h1>
                <span className="rounded-full border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800">
                  SIMULATED DATA · is_simulated = true
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Predict. Prepare. Prevent Hospital Overload. · Operational Planning Only (No Clinical Diagnosis/Triage)
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <a
              href="/docs"
              target="_blank"
              rel="noreferrer"
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              FastAPI OpenAPI Docs
            </a>
          </div>
        </div>
      </header>

      <div className="mx-auto flex w-full max-w-7xl flex-1 flex-col gap-6 px-4 py-5 sm:px-6 lg:flex-row">
        {/* Sidebar Navigation */}
        <aside className="w-full shrink-0 lg:w-60">
          <nav className="flex flex-row gap-1 overflow-x-auto pb-2 lg:flex-col lg:pb-0">
            {navItems.map((item) => {
              const active = activeTab === item.key;
              return (
                <button
                  key={item.key}
                  onClick={() => setActiveTab(item.key)}
                  className={`flex shrink-0 items-center gap-2.5 rounded-lg px-3 py-2.5 text-xs font-medium transition ${
                    active
                      ? 'bg-teal-700 text-white shadow-xs'
                      : 'text-slate-600 hover:bg-white hover:text-slate-900 border border-transparent hover:border-slate-200'
                  }`}
                >
                  {item.icon}
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="mt-4 hidden rounded-xl border border-slate-200 bg-white p-3.5 text-xs text-slate-600 lg:block space-y-1.5">
            <div className="font-semibold text-slate-800 flex items-center gap-1.5">
              <ShieldAlert className="w-3.5 h-3.5 text-teal-700" />
              Operational Guardrails
            </div>
            <p className="leading-relaxed">
              Recommendations never alter hospital schedules automatically. All actions require administrator approval.
            </p>
          </div>
        </aside>

        {/* Main Workspace */}
        <main className="flex-1 min-w-0 space-y-5">
          {errorMsg && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
              {errorMsg}
            </div>
          )}

          {/* TAB 1: EXECUTIVE OVERVIEW */}
          {activeTab === 'overview' && dashboard && (
            <div className="space-y-5">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
                <div className="rounded-xl border border-slate-200 bg-white p-4">
                  <div className="text-xs text-slate-500">Latest Simulated Daily Visits</div>
                  <div className="mt-1 text-2xl font-bold tabular-nums">{dashboard.latest_total_demand}</div>
                  <div className="mt-1 text-xs text-slate-500">As of {dashboard.latest_date} · {dashboard.total_departments} depts</div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-white p-4">
                  <div className="text-xs text-slate-500">Next 7-Day Forecasted Load</div>
                  <div className="mt-1 text-2xl font-bold tabular-nums text-indigo-700">
                    {dashboard.forecast_7d_total_demand.toLocaleString()}
                  </div>
                  <div className="mt-1 text-xs text-slate-500">SARIMAX · Window {dashboard.forecast_start_date} to {dashboard.forecast_end_date}</div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-white p-4">
                  <div className="text-xs text-slate-500">Next-Day Avg OPD Utilization</div>
                  <div className="mt-1 text-2xl font-bold tabular-nums">{dashboard.avg_opd_utilization_pct}%</div>
                  <div className="mt-1 text-xs text-slate-500">{dashboard.active_warnings_count} upcoming warnings (14d)</div>
                </div>
                <div className="rounded-xl border border-slate-200 bg-white p-4">
                  <div className="text-xs text-slate-500">Pending Admin Approvals</div>
                  <div className="mt-1 text-2xl font-bold tabular-nums text-amber-700">
                    {dashboard.pending_recommendations_count}
                  </div>
                  <div className="mt-1 text-xs text-slate-500">Human-in-the-loop queue</div>
                </div>
              </div>

              {/* Department Utilization Matrix */}
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="mb-3 flex items-center justify-between">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">Next-Day Department Capacity Readiness</h2>
                    <p className="text-xs text-slate-500">
                      SARIMAX expected demand vs. configured OPD slots, beds, and staff shifts.
                    </p>
                  </div>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500">
                        <th className="py-2 pr-3 font-medium">Department</th>
                        <th className="py-2 px-3 font-medium text-right">Predicted</th>
                        <th className="py-2 px-3 font-medium text-right">OPD Cap</th>
                        <th className="py-2 px-3 font-medium text-right">OPD Gap</th>
                        <th className="py-2 px-3 font-medium text-right">OPD Util %</th>
                        <th className="py-2 px-3 font-medium text-right">Beds / Staff</th>
                        <th className="py-2 pl-3 font-medium text-right">Heuristic Tier</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {dashboard.department_snapshots.map((s) => (
                        <tr key={s.department} className="hover:bg-slate-50">
                          <td className="py-2.5 pr-3 font-medium text-slate-900">{s.department}</td>
                          <td className="py-2.5 px-3 text-right font-mono">{s.expected_demand.toFixed(1)}</td>
                          <td className="py-2.5 px-3 text-right font-mono">{s.opd_capacity ?? '—'}</td>
                          <td
                            className={`py-2.5 px-3 text-right font-mono font-medium ${
                              (s.opd_gap ?? 0) < 0 ? 'text-rose-700' : 'text-emerald-700'
                            }`}
                          >
                            {s.opd_gap !== null ? (s.opd_gap >= 0 ? `+${s.opd_gap.toFixed(1)}` : s.opd_gap.toFixed(1)) : '—'}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono">
                            {s.opd_utilization_pct !== null ? `${s.opd_utilization_pct.toFixed(1)}%` : '—'}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono text-slate-600">
                            {s.available_beds ?? '—'} / {s.staff_availability ?? '—'}
                          </td>
                          <td className="py-2.5 pl-3 text-right">
                            <span
                              className={`inline-block rounded-full border px-2 py-0.5 text-[11px] font-semibold ${
                                SEVERITY_BADGE[s.severity]
                              }`}
                            >
                              {s.severity}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Warnings + Recommendations Preview */}
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <h2 className="text-sm font-semibold flex items-center gap-1.5">
                      <AlertTriangle className="w-4 h-4 text-amber-600" />
                      Upcoming Capacity Warnings
                    </h2>
                    <button
                      onClick={() => setActiveTab('capacity')}
                      className="text-xs font-medium text-teal-700 hover:underline"
                    >
                      Open Gap Analyzer
                    </button>
                  </div>
                  <div className="space-y-2">
                    {dashboard.upcoming_warnings.slice(0, 4).map((w) => (
                      <div key={w.id} className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 text-xs">
                        <div>
                          <div className="font-semibold text-slate-900">{w.department} · {w.date}</div>
                          <div className="text-slate-500">
                            Expected {w.expected_demand.toFixed(1)} vs {w.opd_capacity ?? '—'} OPD slots ({w.utilization_pct.toFixed(1)}% peak{w.bottleneck_resource ? ` · ${w.bottleneck_resource}` : ''})
                          </div>
                        </div>
                        <span className={`rounded-full border px-2 py-0.5 text-[11px] font-semibold ${SEVERITY_BADGE[w.severity]}`}>
                          {w.severity}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <h2 className="text-sm font-semibold">Recent Recommendations</h2>
                    <button
                      onClick={() => setActiveTab('recommendations')}
                      className="text-xs font-medium text-teal-700 hover:underline"
                    >
                      Review Queue
                    </button>
                  </div>
                  <div className="space-y-2">
                    {dashboard.recent_recommendations.slice(0, 4).map((r) => (
                      <div key={r.id} className="rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 text-xs space-y-1">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-slate-900 truncate">{r.title}</span>
                          <span className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${STATUS_BADGE[r.status]}`}>
                            {r.status}
                          </span>
                        </div>
                        <div className="text-slate-500">{r.department} · Target {r.target_date}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 2: PREDICTIVE DEMAND */}
          {activeTab === 'forecast' && (
            <div className="space-y-4">
              <div className="rounded-xl border border-slate-200 bg-white p-4 flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-3">
                  <label className="text-xs text-slate-600 flex items-center gap-2">
                    Department
                    <select
                      value={selectedDept}
                      onChange={(e) => setSelectedDept(e.target.value)}
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-900"
                    >
                      {departments.map((d) => (
                        <option key={d} value={d}>
                          {d}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="text-xs text-slate-600 flex items-center gap-2">
                    Model
                    <select
                      value={selectedModel}
                      onChange={(e) => setSelectedModel(e.target.value)}
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-900"
                    >
                      <option value="sarimax">SARIMAX (Weekly + Calendar Exog)</option>
                      <option value="xgboost">XGBoost (Recursive Lag + Calendar)</option>
                      <option value="historical_average_weekday">Historical Average (Weekday)</option>
                      <option value="moving_average_7d">Moving Average (7-Day)</option>
                    </select>
                  </label>

                  <label className="text-xs text-slate-600 flex items-center gap-2">
                    Horizon
                    <select
                      value={selectedHorizon}
                      onChange={(e) => setSelectedHorizon(Number(e.target.value))}
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-900"
                    >
                      <option value={7}>7 Days</option>
                      <option value={14}>14 Days</option>
                    </select>
                  </label>
                </div>
              </div>

              {forecast && (
                <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">
                        {forecast.department} — Historical Visits &amp; {forecast.horizon}-Day Forecast
                      </h2>
                      <p className="text-xs text-slate-500">{forecast.limitation_notice}</p>
                      {forecast.overall_selected_model && (
                        <p className="mt-1 text-[11px] text-slate-600">
                          Validation-selected overall model: <span className="font-mono font-semibold">{forecast.overall_selected_model}</span>
                          {forecast.model_metadata && typeof forecast.model_metadata.strategy === 'string' && (
                            <> · Active strategy: <span className="font-mono">{forecast.model_metadata.strategy}</span></>
                          )}
                        </p>
                      )}
                    </div>
                    <div className="flex items-center gap-3 text-xs text-slate-600">
                      <span className="flex items-center gap-1"><span className="w-3 h-0.5 bg-teal-700 inline-block" /> Actual</span>
                      <span className="flex items-center gap-1"><span className="w-3 h-0.5 bg-indigo-600 inline-block" /> Forecast</span>
                      <span className="flex items-center gap-1"><span className="w-3 h-0.5 bg-rose-600 inline-block" /> OPD Cap</span>
                    </div>
                  </div>
                  <ForecastChart history={forecast.history} forecast={forecast.forward_forecast} />
                </div>
              )}

              {demand && (
                <BarChartCard
                  title="90-Day Aggregated Ailment Category Volume (Hospital-Wide Simulated)"
                  subtitle="Aggregate planning volumes only — never individual patient diagnoses."
                  items={demand.ailment_breakdown.map((a) => ({
                    label: a.ailment_category,
                    value: a.patient_count,
                    sublabel: 'visits',
                  }))}
                  accentClass="bg-indigo-600"
                />
              )}
            </div>
          )}

          {/* TAB 3: SEASONAL INTELLIGENCE */}
          {activeTab === 'seasonal' && demand && (
            <div className="space-y-4">
              <div className="rounded-xl border border-sky-200 bg-sky-50 p-3.5 text-xs text-sky-900 flex flex-wrap items-center justify-between gap-3">
                <span>{demand.correlation_notice}</span>
                <select
                  value={selectedDept}
                  onChange={(e) => setSelectedDept(e.target.value)}
                  className="rounded-lg border border-sky-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-900"
                >
                  {departments.map((d) => (
                    <option key={d} value={d}>
                      {d}
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <BarChartCard
                  title={`Weekday vs. Weekend Demand Profile (${selectedDept})`}
                  subtitle="Average simulated daily patient arrivals by day of week."
                  items={demand.weekday_profile.map((w) => ({
                    label: w.weekday,
                    value: w.patient_count,
                    sublabel: 'avg/day',
                  }))}
                  accentClass="bg-teal-600"
                />
                <BarChartCard
                  title={`Monthly Seasonal Demand Profile (${selectedDept})`}
                  subtitle="Average simulated daily arrivals across calendar months 1–12."
                  items={demand.monthly_profile.map((m) => ({
                    label: `Month ${m.month}`,
                    value: m.patient_count,
                    sublabel: 'avg/day',
                  }))}
                  accentClass="bg-indigo-600"
                />
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <h3 className="text-sm font-semibold text-slate-900">Recent Environmental Signals vs. Demand (Last 14 Days)</h3>
                <p className="text-xs text-slate-500 mb-3">
                  Simulated temperature and AQI signals aligned with {selectedDept} daily arrivals (correlation only).
                </p>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500">
                        <th className="py-2 pr-3">Date</th>
                        <th className="py-2 px-3 text-right">Visits</th>
                        <th className="py-2 px-3 text-right">Avg Temp (°C)</th>
                        <th className="py-2 px-3 text-right">Simulated AQI</th>
                        <th className="py-2 pl-3 text-right">Day Type</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {demand.daily_series.slice(-14).map((d) => (
                        <tr key={d.date}>
                          <td className="py-1.5 pr-3 font-mono">{d.date}</td>
                          <td className="py-1.5 px-3 text-right font-mono font-medium">{d.patient_count}</td>
                          <td className="py-1.5 px-3 text-right font-mono">{d.avg_temp_c.toFixed(1)}</td>
                          <td className="py-1.5 px-3 text-right font-mono">{d.aqi.toFixed(1)}</td>
                          <td className="py-1.5 pl-3 text-right text-slate-500">{d.is_weekend ? 'Weekend' : 'Weekday'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* TAB 4: CAPACITY & WARNINGS */}
          {activeTab === 'capacity' && (
            <div className="space-y-4">
              <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <h2 className="text-sm font-semibold">Interactive Capacity Stress-Test Simulator</h2>
                    <p className="text-xs text-slate-500">
                      Adjust OPD capacity multiplier and aggregate bed-admission rate to inspect predicted gaps.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-5 text-xs">
                    <label className="flex items-center gap-2">
                      OPD Multiplier: <strong className="font-mono">{(opdMultiplier * 100).toFixed(0)}%</strong>
                      <input
                        type="range"
                        min="0.7"
                        max="1.4"
                        step="0.05"
                        value={opdMultiplier}
                        onChange={(e) => setOpdMultiplier(Number(e.target.value))}
                        className="accent-teal-700"
                      />
                    </label>
                    <label className="flex items-center gap-2">
                      Est. Bed Rate: <strong className="font-mono">{(bedRate * 100).toFixed(0)}%</strong>
                      <input
                        type="range"
                        min="0.15"
                        max="0.50"
                        step="0.02"
                        value={bedRate}
                        onChange={(e) => setBedRate(Number(e.target.value))}
                        className="accent-teal-700"
                      />
                    </label>
                  </div>
                </div>

                {alertsData && (
                  <div className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900 flex flex-wrap items-center justify-between gap-2">
                    <span>{alertsData.heuristic_notice}</span>
                    <span className="font-mono font-semibold">
                      Out-of-sample False Alarm Audit: {alertsData.historical_false_alarm_audit.false_alarm_count} /{' '}
                      {alertsData.historical_false_alarm_audit.triggered_warning_count} ({alertsData.historical_false_alarm_audit.false_alarm_rate_pct}%)
                    </span>
                  </div>
                )}

                <div className="overflow-x-auto max-h-96">
                  <table className="w-full text-left text-xs">
                    <thead className="sticky top-0 bg-white border-b border-slate-200 text-slate-500">
                      <tr>
                        <th className="py-2 pr-3">Date</th>
                        <th className="py-2 px-3">Department</th>
                        <th className="py-2 px-3 text-right">Expected</th>
                        <th className="py-2 px-3 text-right">OPD Cap</th>
                        <th className="py-2 px-3 text-right">OPD Gap</th>
                        <th className="py-2 px-3 text-right">OPD Util %</th>
                        <th className="py-2 px-3 text-right">Bed Gap</th>
                        <th className="py-2 pl-3 text-right">Severity</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {capacityItems.slice(0, 30).map((item) => (
                        <tr key={`${item.department}-${item.date}`}>
                          <td className="py-1.5 pr-3 font-mono">{item.date}</td>
                          <td className="py-1.5 px-3 font-medium">{item.department}</td>
                          <td className="py-1.5 px-3 text-right font-mono">{item.expected_demand.toFixed(1)}</td>
                          <td className="py-1.5 px-3 text-right font-mono">{item.opd_capacity ?? '—'}</td>
                          <td className={`py-1.5 px-3 text-right font-mono ${(item.opd_gap ?? 0) < 0 ? 'text-rose-700 font-semibold' : 'text-emerald-700'}`}>
                            {item.opd_gap !== null ? (item.opd_gap >= 0 ? `+${item.opd_gap.toFixed(1)}` : item.opd_gap.toFixed(1)) : '—'}
                          </td>
                          <td className="py-1.5 px-3 text-right font-mono">
                            {item.opd_utilization_pct !== null ? `${item.opd_utilization_pct.toFixed(1)}%` : '—'}
                          </td>
                          <td className={`py-1.5 px-3 text-right font-mono ${(item.bed_gap ?? 0) < 0 ? 'text-rose-700' : 'text-slate-600'}`}>
                            {item.bed_gap !== null ? (item.bed_gap >= 0 ? `+${item.bed_gap.toFixed(1)}` : item.bed_gap.toFixed(1)) : '—'}
                          </td>
                          <td className="py-1.5 pl-3 text-right">
                            <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${SEVERITY_BADGE[item.severity]}`}>
                              {item.severity}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* TAB 5: RECOMMENDATIONS */}
          {activeTab === 'recommendations' && (
            <div className="space-y-4">
              <div className="rounded-xl border border-slate-200 bg-white p-4 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-sm font-semibold">Operational Recommendation Queue (Admin Approval Required)</h2>
                  <p className="text-xs text-slate-500">
                    Rule-based suggestions with transparent trigger logic. Decisions persist to the CareFlow database.
                  </p>
                </div>
                <div className="flex items-center gap-1.5">
                  {['ALL', 'PENDING', 'APPROVED', 'REJECTED'].map((st) => (
                    <button
                      key={st}
                      onClick={() => setRecFilter(st)}
                      className={`rounded-lg px-2.5 py-1 text-xs font-medium border ${
                        recFilter === st
                          ? 'bg-teal-700 text-white border-teal-700'
                          : 'bg-white text-slate-600 border-slate-200 hover:bg-slate-50'
                      }`}
                    >
                      {st}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-3">
                {recommendations.map((rec) => (
                  <div key={rec.id} className="rounded-xl border border-slate-200 bg-white p-4 space-y-2.5">
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${SEVERITY_BADGE[rec.severity] || 'bg-slate-100'}`}>
                            {rec.severity}
                          </span>
                          <span className="text-xs font-medium text-slate-500">
                            {rec.department} · Target Date: {rec.target_date}
                          </span>
                        </div>
                        <h3 className="mt-1 text-sm font-semibold text-slate-900">{rec.title}</h3>
                      </div>
                      <span className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${STATUS_BADGE[rec.status]}`}>
                        {rec.status}
                      </span>
                    </div>

                    <p className="text-xs text-slate-700 leading-relaxed">{rec.rationale}</p>

                    <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-600">
                      {rec.expected_demand_gap !== undefined && rec.expected_demand_gap !== null && (
                        <span className="rounded bg-slate-100 px-2 py-0.5 font-mono">
                          Expected Gap: {rec.expected_demand_gap >= 0 ? `+${rec.expected_demand_gap.toFixed(1)}` : rec.expected_demand_gap.toFixed(1)}
                        </span>
                      )}
                      {rec.upper_bound_demand_gap !== undefined && rec.upper_bound_demand_gap !== null && (
                        <span className="rounded bg-slate-100 px-2 py-0.5 font-mono">
                          95% Upper Gap: {rec.upper_bound_demand_gap >= 0 ? `+${rec.upper_bound_demand_gap.toFixed(1)}` : rec.upper_bound_demand_gap.toFixed(1)}
                        </span>
                      )}
                      <span className="rounded bg-slate-100 px-2 py-0.5 font-mono">
                        Safety Buffer: {(rec.safety_buffer ?? 0).toFixed(1)}
                      </span>
                      <span className="rounded bg-slate-100 px-2 py-0.5 font-mono">
                        Workforce Cap: {rec.workforce_supported_additional_capacity ?? 0}
                      </span>
                      <span className="rounded bg-teal-50 text-teal-800 border border-teal-200 px-2 py-0.5 font-mono font-semibold">
                        Recommended: +{rec.recommended_additional_capacity ?? 0}
                      </span>
                      {(rec.insufficient_resource_info || rec.requires_admin_review) && (
                        <span className="rounded bg-amber-50 text-amber-800 border border-amber-200 px-2 py-0.5 font-medium">
                          Admin Review Required
                        </span>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-2.5 text-xs">
                      <span className="font-mono text-[11px] text-slate-500">Rule: {rec.trigger_rule}</span>
                      <div className="flex items-center gap-2">
                        <button
                          disabled={busyId === rec.id || rec.status === 'APPROVED'}
                          onClick={() => handleDecision(rec.id, 'APPROVED')}
                          className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-700 disabled:opacity-40"
                        >
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          Approve
                        </button>
                        <button
                          disabled={busyId === rec.id || rec.status === 'REJECTED'}
                          onClick={() => handleDecision(rec.id, 'REJECTED')}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                        >
                          <XCircle className="w-3.5 h-3.5" />
                          Reject
                        </button>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* TAB 6: BENCHMARKS & REPORTS */}
          {activeTab === 'benchmarks' && benchmarks && (
            <div className="space-y-4">
              <div className="rounded-xl border border-slate-200 bg-white p-4 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-sm font-semibold">Chronological Model Evaluation &amp; Exportable Reports</h2>
                  <p className="text-xs text-slate-500">
                    Measured out-of-sample metrics (test split, 5 rolling origins) across all 6 simulated departments.
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <a
                    href="/api/v1/reports/export?format=csv"
                    className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-teal-800"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Export CSV
                  </a>
                  <a
                    href="/api/v1/reports/export?format=json"
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Export JSON
                  </a>
                </div>
              </div>

              {benchmarks.selection?.overall_selected_model && (
                <div className="rounded-xl border border-teal-200 bg-teal-50/50 p-4 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-slate-900">
                        Transparent Validation Model Selection: <span className="font-mono text-teal-800">{benchmarks.selection.overall_selected_model}</span>
                      </h3>
                      <p className="text-xs text-slate-600">
                        {benchmarks.selection.selection_criterion} · Mean Val MAE {benchmarks.selection.overall_mean_val_mae?.toFixed(3)} · Runner-up: <span className="font-mono">{benchmarks.selection.overall_runner_up}</span>
                      </p>
                    </div>
                  </div>
                  {benchmarks.selection.per_department && benchmarks.selection.per_department.length > 0 && (
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                      {benchmarks.selection.per_department.map((item) => (
                        <div key={item.department} className="rounded-lg border border-teal-200/80 bg-white px-3 py-2 text-xs">
                          <div className="font-semibold text-slate-900">{item.department}</div>
                          <div className="font-mono text-[11px] text-teal-800">{item.selected_model}</div>
                          <div className="text-[11px] text-slate-500">
                            Val MAE {item.mean_val_mae.toFixed(2)} (runner-up {item.runner_up_model}: {item.runner_up_mae?.toFixed(2)})
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold">Mean Benchmark Summary Across Departments</h3>
                  <div className="flex gap-1.5">
                    {[1, 7, 14].map((h) => (
                      <button
                        key={h}
                        onClick={() => setBenchHorizon(h)}
                        className={`rounded-lg px-2.5 py-1 text-xs font-medium border ${
                          benchHorizon === h
                            ? 'bg-teal-700 text-white border-teal-700'
                            : 'bg-white text-slate-600 border-slate-200'
                        }`}
                      >
                        {h}d Horizon
                      </button>
                    ))}
                  </div>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500">
                        <th className="py-2 pr-3">Model</th>
                        <th className="py-2 px-3 text-right">Mean MAE</th>
                        <th className="py-2 px-3 text-right">Mean RMSE</th>
                        <th className="py-2 px-3 text-right">Mean MAPE %</th>
                        <th className="py-2 px-3 text-right">80% Coverage</th>
                        <th className="py-2 pl-3 text-right">95% Coverage</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {benchmarks.summary
                        .filter((r) => r.horizon_days === benchHorizon)
                        .map((r, idx) => (
                          <tr key={r.model_name} className={idx === 0 ? 'bg-teal-50/50' : ''}>
                            <td className="py-2 pr-3 font-mono font-medium">
                              {r.model_name}
                              {benchmarks.selection?.overall_selected_model === r.model_name && (
                                <span className="ml-2 rounded bg-teal-100 px-1.5 py-0.5 font-sans text-[10px] font-semibold text-teal-800">
                                  Val Winner
                                </span>
                              )}
                            </td>
                            <td className="py-2 px-3 text-right font-mono">{r.mae.toFixed(3)}</td>
                            <td className="py-2 px-3 text-right font-mono">{r.rmse.toFixed(3)}</td>
                            <td className="py-2 px-3 text-right font-mono">
                              {r.mape_pct !== null ? `${r.mape_pct.toFixed(2)}%` : 'N/A'}
                            </td>
                            <td className="py-2 px-3 text-right font-mono">{(r.coverage_80 * 100).toFixed(1)}%</td>
                            <td className="py-2 pl-3 text-right font-mono">{(r.coverage_95 * 100).toFixed(1)}%</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold">Department-Wise Held-Out Benchmark ({benchHorizon}d Horizon)</h3>
                  <select
                    value={benchDeptFilter}
                    onChange={(e) => setBenchDeptFilter(e.target.value)}
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-900"
                  >
                    <option value="ALL">All Departments</option>
                    {departments.map((d) => (
                      <option key={d} value={d}>
                        {d}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="overflow-x-auto max-h-96">
                  <table className="w-full text-left text-xs">
                    <thead className="sticky top-0 bg-white border-b border-slate-200 text-slate-500">
                      <tr>
                        <th className="py-2 pr-3">Department</th>
                        <th className="py-2 px-3">Model</th>
                        <th className="py-2 px-3 text-right">MAE</th>
                        <th className="py-2 px-3 text-right">RMSE</th>
                        <th className="py-2 px-3 text-right">MAPE %</th>
                        <th className="py-2 px-3 text-right">80% Cov</th>
                        <th className="py-2 pl-3 text-right">95% Cov</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {benchmarks.rows
                        .filter(
                          (r) =>
                            r.horizon_days === benchHorizon &&
                            (benchDeptFilter === 'ALL' || r.department === benchDeptFilter)
                        )
                        .map((r) => (
                          <tr key={`${r.department}-${r.model_name}-${r.horizon_days}`} className={r.selected_on_val ? 'bg-teal-50/40' : ''}>
                            <td className="py-1.5 pr-3 font-medium text-slate-900">{r.department}</td>
                            <td className="py-1.5 px-3 font-mono">
                              {r.model_name}
                              {r.selected_on_val && (
                                <span className="ml-1.5 rounded bg-teal-100 px-1 py-0.5 font-sans text-[10px] font-semibold text-teal-800">
                                  Val Selected
                                </span>
                              )}
                            </td>
                            <td className="py-1.5 px-3 text-right font-mono">{r.mae.toFixed(2)}</td>
                            <td className="py-1.5 px-3 text-right font-mono">{r.rmse.toFixed(2)}</td>
                            <td className="py-1.5 px-3 text-right font-mono">
                              {r.mape_pct !== null ? `${r.mape_pct.toFixed(2)}%` : 'N/A'}
                            </td>
                            <td className="py-1.5 px-3 text-right font-mono">{(r.coverage_80 * 100).toFixed(1)}%</td>
                            <td className="py-1.5 pl-3 text-right font-mono">{(r.coverage_95 * 100).toFixed(1)}%</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
