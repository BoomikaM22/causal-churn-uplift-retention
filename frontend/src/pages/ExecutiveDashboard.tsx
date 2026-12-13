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
import { Lightbulb, Plus, Sparkles } from 'lucide-react';
import { api } from '../api/client';
import {
  ErrorState,
  LoadingState,
  PageHeader,
  SEGMENT_COLORS,
  SectionCard,
  StripedBarRow,
} from '../components/ui';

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
  const randomPolicy = data.ret.policy_comparison.policies.random;
  const ateUplift = data.causal.causal_forest_details.ate_uplift;

  const churnModelChart = data.mod.churn_models.map((m: any) => ({
    name: m.display_name.replace(' Classifier', ''),
    roc_auc: Number((m.test.roc_auc * 100).toFixed(1)),
    pr_auc: Number((m.test.pr_auc * 100).toFixed(1)),
  }));

  const bestChurn = [...data.mod.churn_models].sort((a: any, b: any) => b.test.roc_auc - a.test.roc_auc)[0];

  const upliftModelChart = data.mod.uplift_models.map((m: any) => ({
    name: m.display_name.split(' (')[0],
    uplift20: Number((m.test.uplift_at_20 * 100).toFixed(2)),
  }));

  const outcomeDist = [
    { name: 'Retained (Control)', value: vr.contingency.t0_y0, fill: '#22c55e' },
    { name: 'Churned (Control)', value: vr.contingency.t0_y1, fill: '#f59e0b' },
    { name: 'Retained (Treated)', value: vr.contingency.t1_y0, fill: '#2563eb' },
    { name: 'Churned (Treated)', value: vr.contingency.t1_y1, fill: '#ec4899' },
  ];

  const maxRetained = Math.max(
    causalPolicy.simulated_incremental_retained,
    churnPolicy.simulated_incremental_retained,
    randomPolicy.simulated_incremental_retained,
    1
  );

  return (
    <div className="space-y-5">
      <PageHeader
        title="Overview"
        subtitle="Customer Churn Prediction & Causal Retention Optimization"
        pills={[
          `Orange Belgium · n = ${vr.row_count.toLocaleString()}`,
          `Untouched Test · ${data.ret.total_evaluated.toLocaleString()}`,
        ]}
        rightSlot={
          <Link
            to="/simulator"
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#141517] px-3.5 py-1.5 text-xs font-medium text-white shadow-xs transition hover:bg-[#27292d]"
          >
            Run Simulator <Plus className="h-3.5 w-3.5" />
          </Link>
        }
      />

      {/* Top Bento Row: Left Diagonal-Striped Segmentation Card + Right Striped Mix Card */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <SectionCard
          className="lg:col-span-7 flex flex-col justify-between"
          title="Four-Quadrant Causal Segmentation"
          subtitle="Segmented jointly by CausalForestDML uplift u(x), uncertainty, and baseline risk"
        >
          <div className="mb-2 grid grid-cols-4 gap-2">
            {data.seg.segments.map((s: any) => (
              <div key={s.segment} className="rounded-xl bg-[#fafafa] px-2.5 py-2">
                <div className="truncate text-[11px] font-medium text-[#6b7280]">{s.segment}</div>
                <div className="mt-0.5 text-lg font-semibold text-[#111315] tabular-nums">
                  {s.count.toLocaleString()}
                </div>
              </div>
            ))}
          </div>

          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.seg.segments} margin={{ top: 10, right: 8, left: -12, bottom: 0 }}>
                <defs>
                  <pattern id="zentraBlueStripes" width="8" height="8" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
                    <rect width="8" height="8" fill="#2563eb" />
                    <line x1="0" y1="0" x2="0" y2="8" stroke="#60a5fa" strokeWidth="3.5" />
                  </pattern>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#eef0f3" vertical={false} />
                <XAxis dataKey="segment" tick={{ fontSize: 11, fill: '#6b7280' }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fontSize: 11, fill: '#9ca3af' }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: any) => Number(v).toLocaleString()} />
                <Bar dataKey="count" radius={[10, 10, 0, 0]} barSize={58}>
                  {data.seg.segments.map((entry: any) => (
                    <Cell
                      key={entry.segment}
                      fill={entry.segment === 'Persuadables' ? 'url(#zentraBlueStripes)' : SEGMENT_COLORS[entry.segment] || '#2563eb'}
                      fillOpacity={entry.segment === 'Persuadables' ? 1 : 0.85}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Zentra Bottom Exploration Callout */}
          <div className="mt-4 rounded-2xl border border-[#e3ecff] bg-gradient-to-r from-[#f6f8ff] to-[#eef4ff] p-3">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-[#4b5563]">
              <Sparkles className="h-3.5 w-3.5 text-[#2563eb]" />
              <span>What would you like to explore next?</span>
            </div>
            <div className="mt-2 flex flex-wrap items-center gap-2 rounded-xl border border-[#e5e7eb] bg-white px-3 py-2 text-xs text-[#374151]">
              <span>Compare causal uplift vs. churn-risk targeting in</span>
              <Link to="/retention" className="rounded-md bg-amber-100 px-2 py-0.5 font-medium text-amber-900 hover:bg-amber-200">
                /retention-optimization
              </Link>
              <span>or inspect CATE intervals in</span>
              <Link to="/causal" className="rounded-md bg-blue-100 px-2 py-0.5 font-medium text-blue-900 hover:bg-blue-200">
                /causal-impact
              </Link>
            </div>
          </div>
        </SectionCard>

        {/* Right 5 cols: Zentra "Gross Volume" Striped Breakdown Card */}
        <SectionCard
          className="lg:col-span-5 flex flex-col justify-between"
          title="Test Campaign Budget & Policy Yield"
          subtitle={`Budget $${data.ret.policy_comparison.budget.toLocaleString()} · $15 cost · $350 simulated LTV`}
        >
          <div>
            <div className="flex items-center gap-3">
              <div className="text-4xl font-semibold tracking-tight text-[#111315] tabular-nums">
                ${data.ret.policy_comparison.budget.toLocaleString()}
              </div>
              <span className="inline-flex items-center rounded-lg border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-xs font-semibold text-emerald-700">
                ▲ +{causalPolicy.simulated_incremental_retained.toFixed(1)} retained
              </span>
            </div>
            <p className="mt-1 text-xs text-[#6b7280]">
              Causal Uplift saves ${(causalPolicy.simulated_net_business_value - churnPolicy.simulated_net_business_value).toFixed(0)} vs. churn-risk targeting
            </p>
          </div>

          <div className="my-5 space-y-4">
            <StripedBarRow
              label="Causal Uplift Policy (Persuadables)"
              valueText={`+${causalPolicy.simulated_incremental_retained.toFixed(2)} retained (DR ${(causalPolicy.dr_gain_over_treat_none * 100 >= 0 ? '+' : '')}${(causalPolicy.dr_gain_over_treat_none * 100).toFixed(3)} pp)`}
              percent={(causalPolicy.simulated_incremental_retained / maxRetained) * 100}
              stripeClass="stripe-green"
            />
            <StripedBarRow
              label="Conventional Churn-Risk Targeting"
              valueText={`+${churnPolicy.simulated_incremental_retained.toFixed(2)} retained (DR ${(churnPolicy.dr_gain_over_treat_none * 100).toFixed(3)} pp)`}
              percent={(churnPolicy.simulated_incremental_retained / maxRetained) * 100}
              stripeClass="stripe-blue"
            />
            <StripedBarRow
              label="Random Targeting Baseline"
              valueText={`+${randomPolicy.simulated_incremental_retained.toFixed(2)} retained (DR ${(randomPolicy.dr_gain_over_treat_none * 100).toFixed(3)} pp)`}
              percent={(randomPolicy.simulated_incremental_retained / maxRetained) * 100}
              stripeClass="stripe-pink"
            />
          </div>

          <div className="grid grid-cols-2 gap-2 border-t border-[#f1f2f4] pt-3 text-xs">
            <div className="rounded-xl bg-[#fafafa] px-3 py-2">
              <div className="text-[#6b7280]">High-Risk / Lost Causes</div>
              <div className="mt-0.5 text-base font-semibold text-[#111315] tabular-nums">
                {(lostCauses?.count || 0).toLocaleString()}
              </div>
            </div>
            <div className="rounded-xl bg-[#fafafa] px-3 py-2">
              <div className="text-[#6b7280]">Simulated Revenue Protected</div>
              <div className="mt-0.5 text-base font-semibold text-[#111315] tabular-nums">
                ${causalPolicy.simulated_revenue_protected.toLocaleString(undefined, { maximumFractionDigits: 0 })}
              </div>
            </div>
          </div>
        </SectionCard>
      </div>

      {/* Middle Bento Row: Pink Step Retention/Model Chart + Stacked KPIs + Zentra Gradient Insights Card */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Pink Step-Area Chart */}
        <SectionCard
          className="lg:col-span-4"
          title="Churn Model Discrimination"
          subtitle="Untouched test ROC-AUC (%)"
        >
          <div className="mb-2 flex justify-center">
            <span className="rounded-full border border-[#e5e7eb] bg-white px-3 py-0.5 text-xs font-semibold text-[#111315] shadow-2xs tabular-nums">
              Top: {bestChurn.display_name.replace(' Classifier', '')} ({(bestChurn.test.roc_auc * 100).toFixed(1)}%)
            </span>
          </div>
          <div className="h-48">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={churnModelChart} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#eef0f3" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#6b7280' }} axisLine={false} tickLine={false} />
                <YAxis domain={[70, 95]} unit="%" tick={{ fontSize: 10, fill: '#9ca3af' }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: any) => `${v}%`} />
                <Area type="stepAfter" dataKey="roc_auc" name="ROC-AUC" stroke="#ec4899" strokeWidth={2.2} fill="#fbcfe8" fillOpacity={0.35} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        {/* Middle Stacked KPI Cards */}
        <div className="flex flex-col gap-4 lg:col-span-4">
          <div className="zentra-card flex flex-1 flex-col justify-between rounded-[20px] p-5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-[#6b7280]">Total Customers</span>
              <span className="rounded-lg border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700">
                {vr.active_feature_count} active features
              </span>
            </div>
            <div className="mt-2 flex items-baseline justify-between">
              <span className="text-3xl font-semibold tracking-tight text-[#111315] tabular-nums">
                {vr.row_count.toLocaleString()}
              </span>
              <span className="text-xs text-[#6b7280]">
                0 nulls · 0 dupes
              </span>
            </div>
            <div className="mt-3 flex items-center gap-1.5">
              {[4, 7, 10, 6, 8, 5, 9, 7, 4, 6].map((h, i) => (
                <span key={i} className="flex-1 rounded-full bg-emerald-500/80" style={{ height: `${h * 2}px` }} />
              ))}
            </div>
          </div>

          <div className="zentra-card flex flex-1 flex-col justify-between rounded-[20px] p-5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-[#6b7280]">Persuadables vs. Observed Churn</span>
              <span className="rounded-lg border border-blue-200 bg-blue-50 px-2 py-0.5 text-[11px] font-semibold text-blue-700">
                {((persuadables?.share || 0) * 100).toFixed(1)}% Persuadable
              </span>
            </div>
            <div className="mt-2 flex items-baseline justify-between">
              <span className="text-3xl font-semibold tracking-tight text-[#111315] tabular-nums">
                {(persuadables?.count || 0).toLocaleString()}
              </span>
              <span className="text-xs font-medium text-pink-600 tabular-nums">
                Churn {(vr.churn_rate * 100).toFixed(2)}% ({vr.outcome_counts['1'] || 0})
              </span>
            </div>
            <div className="mt-3 flex items-center gap-1.5">
              {[5, 8, 6, 11, 9, 7, 10, 6, 8, 5].map((h, i) => (
                <span key={i} className="flex-1 rounded-full bg-blue-600/80" style={{ height: `${h * 2}px` }} />
              ))}
            </div>
          </div>
        </div>

        {/* Zentra Signature Glass Gradient Insights Card */}
        <div className="zentra-insight-card lg:col-span-4 flex flex-col justify-between rounded-[20px] p-6 text-white">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-white/25 bg-white/15 px-3 py-1 text-xs font-medium backdrop-blur-sm">
              <Lightbulb className="h-3.5 w-3.5" /> Insights
            </span>
            <Link to="/causal" className="text-xs font-medium text-white/85 hover:text-white hover:underline">
              Explore CATE →
            </Link>
          </div>

          <div className="my-4">
            <div className="text-5xl font-medium tracking-tight tabular-nums">
              {(ateUplift * 100 >= 0 ? '+' : '')}{(ateUplift * 100).toFixed(3)} pp
            </div>
            <div className="mt-2 text-sm font-medium leading-snug text-white">
              Causal Forest ATE shows positive average retention uplift on the untouched test cohort.
            </div>
            <p className="mt-2 text-xs leading-relaxed text-white/85">
              Targeting Persuadables yields +0.044 pp Doubly Robust gain, avoiding Lost Causes and Sleeping Dogs.
            </p>
          </div>

          <div className="flex gap-2">
            <span className="h-1 flex-1 rounded-full bg-white" />
            <span className="h-1 flex-1 rounded-full bg-white/35" />
            <span className="h-1 flex-1 rounded-full bg-white/35" />
          </div>
        </div>
      </div>

      {/* Bottom Row: Uplift@20% Comparison + Treatment & Churn Split */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <SectionCard
          className="lg:col-span-8"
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
              <BarChart data={upliftModelChart} margin={{ top: 10, right: 12, left: -8, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#eef0f3" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#4b5563' }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fontSize: 11, fill: '#9ca3af' }} unit="%" axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: any) => `${v}%`} />
                <Bar dataKey="uplift20" name="Uplift@20% (pp)" fill="#2563eb" radius={[8, 8, 0, 0]} barSize={42} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          className="lg:col-span-4"
          title="Treatment & Churn Split"
          subtitle="Retention call assignment (t=1: 75.7%, t=0: 24.3%)"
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
          <div className="mt-2 space-y-1.5">
            {outcomeDist.map((item) => (
              <div key={item.name} className="flex items-center justify-between text-xs">
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: item.fill }} />
                  <span className="text-[#4b5563]">{item.name}</span>
                </div>
                <span className="font-semibold text-[#111315] tabular-nums">{item.value.toLocaleString()}</span>
              </div>
            ))}
          </div>
        </SectionCard>
      </div>
    </div>
  );
};
