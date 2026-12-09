import React from 'react';

interface BarItem {
  label: string;
  value: number;
  sublabel?: string;
}

interface BarChartCardProps {
  title: string;
  subtitle: string;
  items: BarItem[];
  accentClass?: string;
}

export const BarChartCard: React.FC<BarChartCardProps> = ({
  title,
  subtitle,
  items,
  accentClass = 'bg-teal-600',
}) => {
  const maxVal = Math.max(...items.map((i) => i.value), 1);

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
      <div className="mb-3">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <p className="text-xs text-slate-500">{subtitle}</p>
      </div>
      <div className="space-y-2.5">
        {items.map((item) => {
          const pct = Math.min(100, (item.value / maxVal) * 100);
          return (
            <div key={item.label} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-700 capitalize">{item.label.replace(/_/g, ' ')}</span>
                <span className="font-mono text-slate-600">
                  {item.value.toLocaleString(undefined, { maximumFractionDigits: 1 })}
                  {item.sublabel ? ` ${item.sublabel}` : ''}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div className={`h-full rounded-full ${accentClass} transition-all duration-300`} style={{ width: `${pct}%` }} />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
