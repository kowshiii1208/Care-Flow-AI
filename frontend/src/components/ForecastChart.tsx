import React, { useState } from 'react';
import type { ForecastPoint } from '../types/careflow';

interface ForecastChartProps {
  history: { date: string; patient_count: number; opd_capacity: number }[];
  forecast: ForecastPoint[];
}

export const ForecastChart: React.FC<ForecastChartProps> = ({ history, forecast }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const combined = [
    ...history.map((h) => ({
      date: h.date,
      actual: h.patient_count,
      opdCapacity: h.opd_capacity,
      pred: null as number | null,
      l80: null as number | null,
      u80: null as number | null,
      l95: null as number | null,
      u95: null as number | null,
    })),
    ...forecast.map((f) => ({
      date: f.date,
      actual: null as number | null,
      opdCapacity: f.opd_capacity ?? (history.length ? history[history.length - 1].opd_capacity : null),
      pred: f.predicted_demand,
      l80: f.lower_80,
      u80: f.upper_80,
      l95: f.lower_95,
      u95: f.upper_95,
    })),
  ];

  if (!combined.length) return null;

  const width = 820;
  const height = 290;
  const pad = { top: 20, right: 24, bottom: 36, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const vals: number[] = [];
  combined.forEach((pt) => {
    if (pt.actual !== null) vals.push(pt.actual);
    if (pt.opdCapacity !== null) vals.push(pt.opdCapacity);
    if (pt.u95 !== null) vals.push(pt.u95);
    if (pt.pred !== null) vals.push(pt.pred);
  });

  const maxY = Math.ceil((Math.max(...vals, 10) * 1.12) / 10) * 10;
  const xAt = (i: number) => pad.left + (i / Math.max(1, combined.length - 1)) * plotW;
  const yAt = (v: number) => pad.top + plotH - (v / maxY) * plotH;

  const actualPts = combined
    .map((p, i) => (p.actual !== null ? `${xAt(i)},${yAt(p.actual)}` : null))
    .filter(Boolean)
    .join(' ');

  const forecastIndices = combined
    .map((p, i) => (p.pred !== null ? i : -1))
    .filter((i) => i >= 0);

  const predPts = forecastIndices.map((i) => `${xAt(i)},${yAt(combined[i].pred!)}`).join(' ');

  // Connect last historical actual to first forecast point visually
  const bridgePts =
    history.length > 0 && forecastIndices.length > 0
      ? `${xAt(history.length - 1)},${yAt(history[history.length - 1].patient_count)} ${xAt(
          forecastIndices[0]
        )},${yAt(combined[forecastIndices[0]].pred!)}`
      : '';

  const bandPolygon = (lowKey: 'l80' | 'l95', highKey: 'u80' | 'u95') => {
    if (forecastIndices.length < 2) return '';
    const top = forecastIndices.map((i) => `${xAt(i)},${yAt(combined[i][highKey]!)}`);
    const bot = [...forecastIndices].reverse().map((i) => `${xAt(i)},${yAt(combined[i][lowKey]!)}`);
    return [...top, ...bot].join(' ');
  };

  const capPts = combined
    .map((p, i) => (p.opdCapacity !== null ? `${xAt(i)},${yAt(p.opdCapacity)}` : null))
    .filter(Boolean)
    .join(' ');

  const splitX = history.length > 0 ? xAt(history.length - 1) : pad.left;
  const activePoint = hoverIdx !== null ? combined[hoverIdx] : null;

  return (
    <div className="relative w-full">
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto overflow-visible select-none">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const val = Math.round(maxY * t);
          const y = yAt(val);
          return (
            <g key={t}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#e2e8f0" strokeWidth="1" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" className="fill-slate-500 text-[11px]">
                {val}
              </text>
            </g>
          );
        })}

        {/* Forecast Horizon Shade */}
        {forecastIndices.length > 0 && (
          <rect
            x={splitX}
            y={pad.top}
            width={width - pad.right - splitX}
            height={plotH}
            fill="#eef2ff"
            opacity={0.55}
          />
        )}

        {/* Uncertainty Bands */}
        {bandPolygon('l95', 'u95') && (
          <polygon points={bandPolygon('l95', 'u95')} fill="#6366f1" opacity={0.14} />
        )}
        {bandPolygon('l80', 'u80') && (
          <polygon points={bandPolygon('l80', 'u80')} fill="#6366f1" opacity={0.24} />
        )}

        {/* OPD Capacity Threshold */}
        {capPts && (
          <polyline
            fill="none"
            stroke="#e11d48"
            strokeWidth="1.5"
            strokeDasharray="4 4"
            points={capPts}
          />
        )}

        {/* Historical Actuals */}
        {actualPts && (
          <polyline fill="none" stroke="#0f766e" strokeWidth="2.2" points={actualPts} />
        )}

        {/* Forecast Bridge + Curve */}
        {bridgePts && (
          <polyline
            fill="none"
            stroke="#4f46e5"
            strokeWidth="1.8"
            strokeDasharray="3 3"
            opacity={0.6}
            points={bridgePts}
          />
        )}
        {predPts && (
          <polyline
            fill="none"
            stroke="#4f46e5"
            strokeWidth="2.5"
            strokeDasharray="6 3"
            points={predPts}
          />
        )}

        {/* X Axis Labels */}
        {combined.map((p, i) => {
          const step = Math.max(1, Math.floor(combined.length / 7));
          if (i % step !== 0 && i !== combined.length - 1) return null;
          return (
            <text
              key={p.date}
              x={xAt(i)}
              y={height - 10}
              textAnchor="middle"
              className="fill-slate-500 text-[11px]"
            >
              {p.date.slice(5)}
            </text>
          );
        })}

        {/* Hover vertical indicator & invisible hit columns */}
        {hoverIdx !== null && (
          <line
            x1={xAt(hoverIdx)}
            y1={pad.top}
            x2={xAt(hoverIdx)}
            y2={pad.top + plotH}
            stroke="#64748b"
            strokeWidth="1"
            strokeDasharray="2 2"
          />
        )}
        {combined.map((p, i) => {
          const colW = plotW / Math.max(1, combined.length);
          return (
            <rect
              key={p.date}
              x={xAt(i) - colW / 2}
              y={pad.top}
              width={colW}
              height={plotH}
              fill="transparent"
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
            />
          );
        })}
      </svg>

      {activePoint && (
        <div className="mt-2 flex flex-wrap items-center gap-4 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-700">
          <span className="font-semibold text-slate-900">{activePoint.date}</span>
          {activePoint.actual !== null && (
            <span>
              Actual Visits: <strong className="font-mono">{activePoint.actual}</strong>
            </span>
          )}
          {activePoint.pred !== null && (
            <span>
              Forecast: <strong className="font-mono text-indigo-700">{activePoint.pred.toFixed(1)}</strong>{' '}
              <span className="text-slate-500">
                (80%: {activePoint.l80?.toFixed(0)}–{activePoint.u80?.toFixed(0)} · 95%:{' '}
                {activePoint.l95?.toFixed(0)}–{activePoint.u95?.toFixed(0)})
              </span>
            </span>
          )}
          {activePoint.opdCapacity !== null && (
            <span>
              OPD Capacity: <strong className="font-mono text-rose-700">{activePoint.opdCapacity}</strong>
            </span>
          )}
        </div>
      )}
    </div>
  );
};
