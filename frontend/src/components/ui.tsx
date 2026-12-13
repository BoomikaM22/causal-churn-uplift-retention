import React from 'react';
import { AlertTriangle, Lightbulb, Link2, Loader2, MoreHorizontal, RefreshCw } from 'lucide-react';

export const SEGMENT_COLORS: Record<string, string> = {
  Persuadables: '#2563eb',
  'Sure Things': '#22c55e',
  'Lost Causes': '#f59e0b',
  'Sleeping Dogs': '#ec4899',
};

export const SEGMENT_BADGE: Record<string, string> = {
  Persuadables: 'bg-blue-50 text-blue-700 border-blue-200',
  'Sure Things': 'bg-emerald-50 text-emerald-700 border-emerald-200',
  'Lost Causes': 'bg-amber-50 text-amber-700 border-amber-200',
  'Sleeping Dogs': 'bg-pink-50 text-pink-700 border-pink-200',
};

export const RISK_BADGE: Record<string, string> = {
  High: 'bg-pink-50 text-pink-700 border-pink-200',
  Medium: 'bg-amber-50 text-amber-700 border-amber-200',
  Low: 'bg-slate-100 text-slate-700 border-slate-200',
};

export const PageHeader: React.FC<{
  title: string;
  subtitle?: string;
  pills?: string[];
  rightSlot?: React.ReactNode;
}> = ({ title, subtitle, pills = [], rightSlot }) => (
  <div className="flex flex-wrap items-center justify-between gap-4 pb-1">
    <div>
      <div className="flex items-center gap-2.5">
        <h1 className="text-2xl font-semibold tracking-tight text-[#111315] sm:text-[28px]">{title}</h1>
        <span className="inline-flex h-7 w-7 items-center justify-center rounded-full border border-[#e5e7eb] bg-white text-[#6b7280] shadow-2xs">
          <Link2 className="h-3.5 w-3.5" />
        </span>
      </div>
      {subtitle && <p className="mt-0.5 text-xs text-[#6b7280]">{subtitle}</p>}
    </div>

    <div className="flex flex-wrap items-center gap-2">
      {pills.map((pill) => (
        <span
          key={pill}
          className="inline-flex items-center rounded-xl border border-[#e5e7eb] bg-white px-3 py-1.5 text-xs font-medium text-[#374151] shadow-2xs"
        >
          {pill}
        </span>
      ))}
      {rightSlot}
    </div>
  </div>
);

interface KpiCardProps {
  title: string;
  value: string;
  subtitle?: string;
  icon?: React.ReactNode;
  accent?: 'slate' | 'emerald' | 'indigo' | 'amber' | 'rose';
  variant?: 'default' | 'featured';
  badge?: string;
}

export const KpiCard: React.FC<KpiCardProps> = ({
  title,
  value,
  subtitle,
  icon,
  accent = 'slate',
  variant = 'default',
  badge,
}) => {
  if (variant === 'featured') {
    return (
      <div className="zentra-insight-card relative flex flex-col justify-between overflow-hidden rounded-[20px] p-5 text-white">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-white/25 bg-white/15 px-2.5 py-1 text-[11px] font-medium text-white backdrop-blur-sm">
            <Lightbulb className="h-3 w-3" /> {title}
          </span>
          {badge && (
            <span className="rounded-full bg-white/20 px-2.5 py-0.5 text-[11px] font-medium text-white">
              {badge}
            </span>
          )}
        </div>
        <div className="mt-4 text-3xl font-medium tracking-tight tabular-nums">{value}</div>
        {subtitle && <p className="mt-1.5 text-xs text-white/90">{subtitle}</p>}
        <div className="mt-4 flex gap-1.5">
          <span className="h-1 flex-1 rounded-full bg-white/90" />
          <span className="h-1 flex-1 rounded-full bg-white/30" />
          <span className="h-1 flex-1 rounded-full bg-white/30" />
        </div>
      </div>
    );
  }

  const badgeTone = {
    slate: 'bg-slate-50 text-slate-700 border-slate-200',
    emerald: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    indigo: 'bg-blue-50 text-blue-700 border-blue-200',
    amber: 'bg-amber-50 text-amber-700 border-amber-200',
    rose: 'bg-pink-50 text-pink-700 border-pink-200',
  }[accent];

  return (
    <div className="zentra-card rounded-[20px] p-5 transition-shadow hover:shadow-md">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-[#6b7280]">{title}</span>
        {badge ? (
          <span className={`rounded-lg border px-2 py-0.5 text-[11px] font-semibold ${badgeTone}`}>{badge}</span>
        ) : (
          <span className="flex h-7 w-7 items-center justify-center rounded-full border border-[#eceef1] bg-[#fafafa] text-[#6b7280]">
            {icon || <MoreHorizontal className="h-3.5 w-3.5" />}
          </span>
        )}
      </div>
      <div className="mt-2.5 text-2xl font-semibold tracking-tight text-[#111315] tabular-nums">{value}</div>
      {subtitle && <p className="mt-1 text-xs text-[#6b7280]">{subtitle}</p>}
    </div>
  );
};

export const StripedBarRow: React.FC<{
  label: string;
  valueText: string;
  percent: number;
  stripeClass?: 'stripe-green' | 'stripe-blue' | 'stripe-pink' | 'stripe-amber';
}> = ({ label, valueText, percent, stripeClass = 'stripe-blue' }) => (
  <div>
    <div className="mb-1.5 flex items-center justify-between text-xs">
      <span className="font-medium text-[#374151]">{label}</span>
      <span className="font-semibold text-[#111315] tabular-nums">{valueText}</span>
    </div>
    <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#f1f2f4]">
      <div
        className={`h-full rounded-full ${stripeClass}`}
        style={{ width: `${Math.max(4, Math.min(100, percent))}%` }}
      />
    </div>
  </div>
);

export const LoadingState: React.FC<{ label?: string }> = ({ label = 'Loading analytics...' }) => (
  <div className="zentra-card flex min-h-[280px] flex-col items-center justify-center gap-3 rounded-[20px] p-8">
    <Loader2 className="h-7 w-7 animate-spin text-[#2563eb]" />
    <p className="text-sm font-medium text-[#4b5563]">{label}</p>
  </div>
);

export const ErrorState: React.FC<{ message: string; onRetry?: () => void }> = ({ message, onRetry }) => (
  <div className="flex flex-col items-start justify-between gap-4 rounded-[20px] border border-pink-200 bg-pink-50/70 p-5 sm:flex-row sm:items-center">
    <div className="flex items-start gap-3">
      <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-pink-600" />
      <div>
        <h3 className="text-sm font-semibold text-pink-950">Unable to load data</h3>
        <p className="mt-0.5 text-sm text-pink-800">{message}</p>
      </div>
    </div>
    {onRetry && (
      <button
        onClick={onRetry}
        className="inline-flex items-center gap-1.5 rounded-xl border border-pink-300 bg-white px-4 py-1.5 text-xs font-medium text-pink-800 hover:bg-pink-100"
      >
        <RefreshCw className="h-3.5 w-3.5" /> Retry
      </button>
    )}
  </div>
);

export const SectionCard: React.FC<{
  title: string;
  subtitle?: string;
  rightSlot?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}> = ({ title, subtitle, rightSlot, children, className = '' }) => (
  <section className={`zentra-card rounded-[20px] p-5 sm:p-6 ${className}`}>
    <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
      <div>
        <h2 className="text-base font-semibold tracking-tight text-[#111315]">{title}</h2>
        {subtitle && <p className="mt-0.5 text-xs text-[#6b7280]">{subtitle}</p>}
      </div>
      {rightSlot || (
        <span className="flex h-8 w-8 items-center justify-center rounded-full border border-[#eceef1] bg-[#fafafa] text-[#9ca3af]">
          <MoreHorizontal className="h-4 w-4" />
        </span>
      )}
    </div>
    {children}
  </section>
);
