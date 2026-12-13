import React from 'react';
import { AlertTriangle, Loader2, RefreshCw } from 'lucide-react';

export const SEGMENT_COLORS: Record<string, string> = {
  Persuadables: '#2563eb',
  'Sure Things': '#60a5fa',
  'Lost Causes': '#eab308',
  'Sleeping Dogs': '#e85d68',
};

export const SEGMENT_BADGE: Record<string, string> = {
  Persuadables: 'bg-[#e8f0fe] text-[#1d4ed8] border-[#bfdbfe]',
  'Sure Things': 'bg-[#eaf4fb] text-[#1e6091] border-[#c4e0f5]',
  'Lost Causes': 'bg-[#fef6dc] text-[#9a6700] border-[#f8e19c]',
  'Sleeping Dogs': 'bg-[#fdebec] text-[#be3440] border-[#f8c4c9]',
};

export const RISK_BADGE: Record<string, string> = {
  High: 'bg-[#fdebec] text-[#be3440] border-[#f8c4c9]',
  Medium: 'bg-[#fef6dc] text-[#9a6700] border-[#f8e19c]',
  Low: 'bg-[#eef4f3] text-[#45615c] border-[#cbd5e1]',
};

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
      <div className="teal-hero-card relative overflow-hidden rounded-[24px] p-5 text-white">
        <div className="pointer-events-none absolute -right-8 -top-8 h-32 w-32 rounded-full bg-white/10 blur-xl" />
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2.5">
            {icon && (
              <span className="flex h-9 w-9 items-center justify-center rounded-full bg-white/15 text-white backdrop-blur-sm">
                {icon}
              </span>
            )}
            <span className="text-xs font-medium text-white/85">{title}</span>
          </div>
          {badge && (
            <span className="rounded-full bg-white/20 px-2.5 py-0.5 text-[11px] font-medium text-white backdrop-blur-sm">
              {badge}
            </span>
          )}
        </div>
        <div className="mt-4 text-3xl font-semibold tracking-tight tabular-nums">{value}</div>
        {subtitle && <p className="mt-1.5 text-xs text-white/80">{subtitle}</p>}
      </div>
    );
  }

  const iconTone = {
    slate: 'bg-[#eff6ff] text-[#2563eb]',
    emerald: 'bg-[#e8f0fe] text-[#2563eb]',
    indigo: 'bg-[#e8f0fe] text-[#1d4ed8]',
    amber: 'bg-[#fef6dc] text-[#b47400]',
    rose: 'bg-[#fdebec] text-[#c93b47]',
  }[accent];

  const badgeTone = {
    slate: 'bg-[#eff6ff] text-[#1e40af]',
    emerald: 'bg-[#e8f0fe] text-[#1d4ed8]',
    indigo: 'bg-[#e8f0fe] text-[#1d4ed8]',
    amber: 'bg-[#fef6dc] text-[#9a6700]',
    rose: 'bg-[#fdebec] text-[#be3440]',
  }[accent];

  return (
    <div className="glass-card rounded-[24px] p-5 transition-shadow hover:shadow-md">
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2.5">
          {icon && (
            <span className={`flex h-9 w-9 items-center justify-center rounded-full ${iconTone}`}>
              {icon}
            </span>
          )}
          <span className="text-xs font-medium text-[#475569]">{title}</span>
        </div>
        {badge && (
          <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${badgeTone}`}>
            {badge}
          </span>
        )}
      </div>
      <div className="mt-3 text-2xl font-semibold tracking-tight text-[#0f172a] tabular-nums">{value}</div>
      {subtitle && <p className="mt-1 text-xs text-[#64748b]">{subtitle}</p>}
    </div>
  );
};

export const LoadingState: React.FC<{ label?: string }> = ({ label = 'Loading analytics...' }) => (
  <div className="glass-card flex min-h-[280px] flex-col items-center justify-center gap-3 rounded-[24px] p-8">
    <Loader2 className="h-7 w-7 animate-spin text-[#2563eb]" />
    <p className="text-sm font-medium text-[#4a6561]">{label}</p>
  </div>
);

export const ErrorState: React.FC<{ message: string; onRetry?: () => void }> = ({ message, onRetry }) => (
  <div className="flex flex-col items-start justify-between gap-4 rounded-[24px] border border-[#f8c4c9] bg-[#fff5f6] p-5 shadow-sm sm:flex-row sm:items-center">
    <div className="flex items-start gap-3">
      <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#c93b47]" />
      <div>
        <h3 className="text-sm font-semibold text-[#6e1c24]">Unable to load data</h3>
        <p className="mt-0.5 text-sm text-[#992a34]">{message}</p>
      </div>
    </div>
    {onRetry && (
      <button
        onClick={onRetry}
        className="inline-flex items-center gap-1.5 rounded-full border border-[#f2b3b9] bg-white px-4 py-1.5 text-xs font-medium text-[#992a34] hover:bg-[#fdebec]"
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
  <section className={`glass-card rounded-[24px] p-5 sm:p-6 ${className}`}>
    <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
      <div>
        <h2 className="text-base font-semibold tracking-tight text-[#0f172a]">{title}</h2>
        {subtitle && <p className="mt-0.5 text-xs text-[#64748b]">{subtitle}</p>}
      </div>
      {rightSlot}
    </div>
    {children}
  </section>
);
