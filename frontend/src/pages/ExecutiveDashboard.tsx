import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  ArrowRight,
  ArrowUpRight,
  DollarSign,
  GitBranch,
  ShieldAlert,
  Sparkles,
  Target,
  TrendingUp,
  Users,
} from 'lucide-react';
import { api } from '../api/client';
import { ErrorState, LoadingState, SEGMENT_COLORS, SectionCard } from '../components/ui';

const PASTEL_COLS = ['#bfdbfe', '#f9edc5', '#f9cfd4', '#cbe3f8'];

const SPARK_UP = [{ v: 18 }, { v: 26 }, { v: 22 }, { v: 34 }, { v: 29 }, { v: 42 }];
const SPARK_STEADY = [{ v: 24 }, { v: 27 }, { v: 25 }, { v: 30 }, { v: 34 }, { v: 39 }];
const SPARK_DOWN = [{ v: 38 }, { v: 44 }, { v: 32 }, { v: 39 }, { v: 28 }, { v: 31 }];

export const ExecutiveDashboard: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setError(null);
    try {
      const [ds, seg, mod, causal, ret] = await Promise.all([
        api.getDatasetSummary(),
        api.getSegmentsSummary(),
        api.getModels(),
        api.getCausalOverview(),
        api.optimizeRetention({ budget: 15000, intervention_cost: 15, customer_ltv: 350, split_filter: 'test' }),
      ]);
      setData({ ds, seg, mod, causal, ret });
    } catch (e: any) {
      setError(e.message || 'Failed to load dashboard data.');
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return <LoadingState label="Loading Executive Causal & Retention Intelligence..." />;

  const vr = data.ds.validation_report;
  const persuadables = data.seg.segments.find((s: any) => s.segment === 'Persuadables');
  const lostCauses = data.seg.segments.find((s: any) => s.segment === 'Lost Causes');
  const causalPolicy = data.ret.policy_comparison.policies.causal_uplift;
  const churnPolicy = data.ret.policy_comparison.policies.churn_risk;
  const ateUplift = data.causal.causal_forest_details.ate_uplift;

  const churnModelChart = data.mod.churn_models.map((m: any) => ({
    name: m.display_name.replace(' Classifier', ''),
    roc_auc: Number(m.test.roc_auc.toFixed(4)),
    pr_auc: Number(m.test.pr_auc.toFixed(4)),
  }));

  const upliftModelChart = data.mod.uplift_models.map((m: any) => ({
    name: m.display_name.split(' (')[0],
    qini: Number((m.test.qini_coefficient * 1000).toFixed(3)),
    uplift20: Number((m.test.uplift_at_20 * 100).toFixed(2)),
  }));

  const outcomeDist = [
    { name: 'Retained (Control)', value: vr.contingency.t0_y0, fill: '#60a5fa' },
    { name: 'Churned (Control)', value: vr.contingency.t0_y1, fill: '#eab308' },
    { name: 'Retained (Treated)', value: vr.contingency.t1_y0, fill: '#2563eb' },
    { name: 'Churned (Treated)', value: vr.contingency.t1_y1, fill: '#e85d68' },
  ];

  const insightRows = [
    {
      title: 'Causal Uplift Outperforms Churn-Risk',
      desc: `Net $${causalPolicy.simulated_net_business_value.toLocaleString(undefined, { maximumFractionDigits: 0 })} vs $${churnPolicy.simulated_net_business_value.toLocaleString(undefined, { maximumFractionDigits: 0 })} on test cohort`,
      to: '/retention',
      icon: Target,
    },
    {
      title: `Persuadables Cohort (${(persuadables?.count || 0).toLocaleString()})`,
      desc: `${((persuadables?.share || 0) * 100).toFixed(1)}% of customers show positive retention uplift`,
      to: '/customers',
      icon: TrendingUp,
    },
    {
      title: `High-Risk / Lost Causes (${(lostCauses?.count || 0).toLocaleString()})`,
      desc: 'High baseline churn probability with minimal call sensitivity',
      to: '/causal',
      icon: ShieldAlert,
    },
    {
      title: `Test Campaign Budget ($${data.ret.policy_comparison.budget.toLocaleString()})`,
      desc: `+${causalPolicy.simulated_incremental_retained.toFixed(1)} est. retained vs +${churnPolicy.simulated_incremental_retained.toFixed(1)} churn-only`,
      to: '/simulator',
      icon: DollarSign,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Editorial Brief Hero Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 pt-1">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium text-[#4a6b65]">
            <GitBranch className="h-3.5 w-3.5 text-[#2563eb]" />
            <span>— Causal Retention Brief</span>
          </div>
          <h1 className="mt-1 text-3xl font-semibold tracking-tight text-[#0f172a] sm:text-4xl">
            Retention Outlook Looks Actionable!
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <Link
            to="/explainability"
            className="inline-flex items-center gap-2 rounded-full border border-white/90 bg-white/85 px-4 py-2 text-xs font-medium text-[#1e293b] shadow-sm backdrop-blur-md transition hover:bg-white"
          >
            <Sparkles className="h-3.5 w-3.5 text-[#2563eb]" />
            Review Insights
          </Link>
          <Link
            to="/simulator"
            className="inline-flex items-center gap-2 rounded-full bg-[#2563eb] px-4 py-2 text-xs font-medium text-white shadow-sm transition hover:bg-[#1d4ed8]"
          >
            <TrendingUp className="h-3.5 w-3.5" />
            Run Simulator
          </Link>
        </div>
      </div>

      {/* Top Bento Row: Left Large Chart + Right 2x2 KPI Cards */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <SectionCard
          className="lg:col-span-6"
          title="Four-Quadrant Causal Segmentation"
          subtitle="Segmented jointly by CausalForestDML uplift u(x), uncertainty, and baseline risk"
          rightSlot={
            <Link
              to="/customers"
              className="flex h-8 w-8 items-center justify-center rounded-full border border-[#dbeafe] bg-[#f0f6ff] text-[#2563eb] transition hover:bg-[#e8f0fe]"
              title="Inspect Customers"
            >
              <ArrowUpRight className="h-4 w-4" />
            </Link>
          }
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.seg.segments} margin={{ top: 10, right: 12, left: -8, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="segment" tick={{ fontSize: 11, fill: '#475569' }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: any) => Number(v).toLocaleString()} />
                <Bar dataKey="count" radius={[14, 14, 14, 14]} barSize={44}>
                  {data.seg.segments.map((entry: any) => (
                    <Cell key={entry.segment} fill={SEGMENT_COLORS[entry.segment] || '#64748b'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-3 grid grid-cols-4 gap-2 border-t border-[#e2e8f0] pt-3 text-center">
            {data.seg.segments.map((s: any) => (
              <div key={s.segment}>
                <div className="text-[10px] font-medium uppercase tracking-wider text-[#64748b] truncate">
                  {s.segment}
                </div>
                <div className="mt-0.5 text-sm font-semibold text-[#0f172a] tabular-nums">
                  {s.count.toLocaleString()}
                </div>
              </div>
            ))}
          </div>
        </SectionCard>

        {/* Right 2x2 Bento KPI Grid */}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:col-span-6">
          {/* Featured Dark Emerald Gradient Card */}
          <div className="teal-hero-card relative flex flex-col justify-between overflow-hidden rounded-[24px] p-5 text-white">
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-2.5">
                <span className="flex h-9 w-9 items-center justify-center rounded-full bg-white/15">
                  <GitBranch className="h-4 w-4 text-white" />
                </span>
                <div>
                  <div className="text-xs font-medium text-white/80">Causal Forest ATE</div>
                  <div className="text-2xl font-semibold tracking-tight tabular-nums">
                    {(ateUplift * 100 >= 0 ? '+' : '')}{(ateUplift * 100).toFixed(3)} pp
                  </div>
                </div>
              </div>
              <span className="rounded-full bg-white/20 px-2.5 py-0.5 text-[11px] font-medium">
                DR {(causalPolicy.dr_gain_over_treat_none * 100 >= 0 ? '+' : '')}{(causalPolicy.dr_gain_over_treat_none * 100).toFixed(3)} pp
              </span>
            </div>
            <div className="mt-2 h-16">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={SPARK_UP}>
                  <Area type="monotone" dataKey="v" stroke="#ffffff" strokeWidth={2} fill="#ffffff" fillOpacity={0.14} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <p className="text-[11px] text-white/80">Test-set retention gain · Untouched 20% cohort</p>
          </div>

          {/* Total Customers */}
          <div className="glass-card flex flex-col justify-between rounded-[24px] p-5">
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-2.5">
                <span className="flex h-9 w-9 items-center justify-center rounded-full bg-[#eff6ff] text-[#2563eb]">
                  <Users className="h-4 w-4" />
                </span>
                <div>
                  <div className="text-xs font-medium text-[#475569]">Total Customers</div>
                  <div className="text-2xl font-semibold tracking-tight text-[#0f172a] tabular-nums">
                    {vr.row_count.toLocaleString()}
                  </div>
                </div>
              </div>
              <span className="rounded-full bg-[#e8f0fe] px-2 py-0.5 text-[11px] font-semibold text-[#1d4ed8]">
                {vr.active_feature_count} active
              </span>
            </div>
            <div className="mt-2 h-14">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={SPARK_STEADY}>
                  <Area type="monotone" dataKey="v" stroke="#d99b26" strokeWidth={2} fill="#f8d88e" fillOpacity={0.28} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <p className="text-[11px] text-[#64748b]">178 raw features · 0 nulls · 0 duplicates</p>
          </div>

          {/* Persuadables */}
          <div className="glass-card flex flex-col justify-between rounded-[24px] p-5">
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-2.5">
                <span className="flex h-9 w-9 items-center justify-center rounded-full bg-[#e8f0fe] text-[#2563eb]">
                  <TrendingUp className="h-4 w-4" />
                </span>
                <div>
                  <div className="text-xs font-medium text-[#475569]">Persuadables</div>
                  <div className="text-2xl font-semibold tracking-tight text-[#0f172a] tabular-nums">
                    {(persuadables?.count || 0).toLocaleString()}
                  </div>
                </div>
              </div>
              <span className="rounded-full bg-[#e8f0fe] px-2 py-0.5 text-[11px] font-semibold text-[#1d4ed8]">
                {((persuadables?.share || 0) * 100).toFixed(1)}%
              </span>
            </div>
            <div className="mt-2 h-14">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={SPARK_UP}>
                  <Area type="monotone" dataKey="v" stroke="#2563eb" strokeWidth={2} fill="#93c5fd" fillOpacity={0.25} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <p className="text-[11px] text-[#64748b]">Customers with positive uplift u(x) &gt; 0</p>
          </div>

          {/* Observed Churn Rate */}
          <div className="glass-card flex flex-col justify-between rounded-[24px] p-5">
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-2.5">
                <span className="flex h-9 w-9 items-center justify-center rounded-full bg-[#fdebec] text-[#c93b47]">
                  <ShieldAlert className="h-4 w-4" />
                </span>
                <div>
                  <div className="text-xs font-medium text-[#475569]">Observed Churn</div>
                  <div className="text-2xl font-semibold tracking-tight text-[#0f172a] tabular-nums">
                    {(vr.churn_rate * 100).toFixed(2)}%
                  </div>
                </div>
              </div>
              <span className="rounded-full bg-[#fdebec] px-2 py-0.5 text-[11px] font-semibold text-[#be3440]">
                {vr.outcome_counts['1'] || 0} churned
              </span>
            </div>
            <div className="mt-2 h-14">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={SPARK_DOWN}>
                  <Area type="monotone" dataKey="v" stroke="#e14d57" strokeWidth={2} fill="#f8a5ac" fillOpacity={0.28} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <p className="text-[11px] text-[#64748b]">2-month post-campaign churn outcome</p>
          </div>
        </div>
      </div>

      {/* Bottom 3-Column Bento Row matching Finora reference */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: Causal Insights List */}
        <SectionCard
          className="lg:col-span-4 relative overflow-hidden"
          title="Causal Insights"
          subtitle={`Core research findings (n = ${data.ret.total_evaluated.toLocaleString()} test)`}
          rightSlot={
            <Link
              to="/causal"
              className="flex h-8 w-8 items-center justify-center rounded-full border border-[#dbeafe] bg-[#f0f6ff] text-[#2563eb] hover:bg-[#e8f0fe]"
            >
              <ArrowUpRight className="h-4 w-4" />
            </Link>
          }
        >
          <div className="space-y-2.5">
            {insightRows.map(({ title, desc, to, icon: Icon }) => (
              <Link
                key={title}
                to={to}
                className="flex items-center justify-between gap-3 rounded-2xl border border-[#e2e8f0] bg-[#f8faff] p-3 transition hover:border-[#bfdbfe] hover:bg-white"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-white text-[#2563eb] shadow-sm">
                    <Icon className="h-4 w-4" />
                  </span>
                  <div className="min-w-0">
                    <div className="truncate text-xs font-semibold text-[#0f172a]">{title}</div>
                    <div className="truncate text-[11px] text-[#64748b]">{desc}</div>
                  </div>
                </div>
                <ArrowRight className="h-4 w-4 shrink-0 text-[#64748b]" />
              </Link>
            ))}
          </div>
        </SectionCard>

        {/* Middle: Conventional Churn Models Pastel Health Chart */}
        <SectionCard
          className="lg:col-span-4"
          title="Conventional Churn Models"
          subtitle="Test ROC-AUC vs PR-AUC (does not imply causal uplift)"
          rightSlot={
            <Link
              to="/models"
              className="flex h-8 w-8 items-center justify-center rounded-full border border-[#dbeafe] bg-[#f0f6ff] text-[#2563eb] hover:bg-[#e8f0fe]"
            >
              <ArrowUpRight className="h-4 w-4" />
            </Link>
          }
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={churnModelChart} margin={{ top: 10, right: 8, left: -16, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#475569' }} axisLine={false} tickLine={false} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#64748b' }} axisLine={false} tickLine={false} />
                <Tooltip />
                <Bar dataKey="roc_auc" name="ROC-AUC" radius={[12, 12, 12, 12]} barSize={36}>
                  {churnModelChart.map((_: any, idx: number) => (
                    <Cell key={idx} fill={PASTEL_COLS[idx % PASTEL_COLS.length]} />
                  ))}
                </Bar>
                <Bar dataKey="pr_auc" name="PR-AUC" fill="#2563eb" radius={[8, 8, 8, 8]} barSize={14} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        {/* Right: Treatment & Outcome Breakdown List + Donut */}
        <SectionCard
          className="lg:col-span-4"
          title="Treatment & Churn Split"
          subtitle="Orange Belgium call assignment (t=1: 75.7%, t=0: 24.3%)"
          rightSlot={
            <Link to="/uplift" className="text-xs font-semibold text-[#2563eb] hover:underline">
              View All
            </Link>
          }
        >
          <div className="h-36">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={outcomeDist} dataKey="value" nameKey="name" cx="50%" cy="50%" innerRadius={36} outerRadius={60} paddingAngle={3}>
                  {outcomeDist.map((entry) => (
                    <Cell key={entry.name} fill={entry.fill} />
                  ))}
                </Pie>
                <Tooltip formatter={(v: any) => Number(v).toLocaleString()} />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-2 space-y-2">
            {outcomeDist.map((item) => (
              <div key={item.name} className="flex items-center justify-between text-xs">
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: item.fill }} />
                  <span className="text-[#45615c]">{item.name}</span>
                </div>
                <span className="font-semibold text-[#0f172a] tabular-nums">{item.value.toLocaleString()}</span>
              </div>
            ))}
          </div>
        </SectionCard>
      </div>

      {/* Uplift & Causal Model Performance Row */}
      <SectionCard
        title="Uplift & Causal Model Performance (Test Uplift@20%)"
        subtitle="Observed incremental retention rate in top 20% targeted cohort (pp)"
        rightSlot={
          <Link to="/uplift" className="text-xs font-semibold text-[#2563eb] hover:underline">
            Explore Qini Curves →
          </Link>
        }
      >
        <div className="h-60">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={upliftModelChart} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
              <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475569' }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit="%" axisLine={false} tickLine={false} />
              <Tooltip formatter={(v: any) => `${v}%`} />
              <Bar dataKey="uplift20" name="Uplift@20% (pp)" fill="#2563eb" radius={[12, 12, 12, 12]} barSize={44} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </SectionCard>
    </div>
  );
};
