import React, { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../api/client';
import { ErrorState, KpiCard, LoadingState, PageHeader, SEGMENT_BADGE, SectionCard } from '../components/ui';

export const RetentionOptimization: React.FC = () => {
  const [budget, setBudget] = useState(5000);
  const [cost, setCost] = useState(15);
  const [ltv, setLtv] = useState(350);
  const [splitFilter, setSplitFilter] = useState('test');
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runOptimize = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.optimizeRetention({
        budget,
        intervention_cost: cost,
        customer_ltv: ltv,
        split_filter: splitFilter,
      });
      setData(res);
    } catch (e: any) {
      setError(e.message || 'Optimization failed.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runOptimize();
  }, []);

  if (error && !data) return <ErrorState message={error} onRetry={runOptimize} />;
  if (!data) return <LoadingState label="Optimizing budget-constrained retention policy..." />;

  const policies = data.policy_comparison.policies;
  const chartData = ['causal_uplift', 'churn_risk', 'random'].map((k) => ({
    strategy: k === 'causal_uplift' ? 'Causal Uplift' : k === 'churn_risk' ? 'Churn-Risk Only' : 'Random',
    net_value: Number(policies[k].simulated_net_business_value.toFixed(0)),
    inc_retained: Number(policies[k].simulated_incremental_retained.toFixed(2)),
    roi: Number(policies[k].simulated_roi_percent.toFixed(1)),
  }));

  return (
    <div className="space-y-5">
      <PageHeader
        title="Retention Optimization"
        subtitle="Budget-constrained prioritization by net expected value u(x)*LTV - cost"
        pills={[`Budget $${budget.toLocaleString()}`, `Unit Cost $${cost}`]}
      />
      <SectionCard title="Campaign Budget & Cost Policy Controls" subtitle="Prioritizes Persuadables by net expected value u(x)*LTV - cost; suppresses Sleeping Dogs">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <div>
            <label className="block text-xs font-medium text-slate-600">Campaign Budget ($)</label>
            <input type="number" value={budget} onChange={(e) => setBudget(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm" />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600">Intervention Cost ($)</label>
            <input type="number" value={cost} onChange={(e) => setCost(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm" />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600">Customer LTV ($)</label>
            <input type="number" value={ltv} onChange={(e) => setLtv(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm" />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600">Evaluation Cohort</label>
            <select value={splitFilter} onChange={(e) => setSplitFilter(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm">
              <option value="test">Untouched Test (n=2,380)</option>
              <option value="all">Full Population (n=11,896)</option>
            </select>
          </div>
          <div className="flex items-end">
            <button onClick={runOptimize} disabled={loading} className="w-full rounded-xl bg-[#141517] px-4 py-2 text-sm font-medium text-white shadow-xs hover:bg-[#27292d] disabled:opacity-50">
              {loading ? 'Optimizing...' : 'Optimize Policy'}
            </button>
          </div>
        </div>
        <p className="mt-3 text-xs text-slate-500">{data.policy_comparison.simulation_disclaimer}</p>
      </SectionCard>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard title="Targeted Customers" value={`${policies.causal_uplift.targeted_customers.toLocaleString()}`} subtitle={`${(policies.causal_uplift.target_fraction * 100).toFixed(1)}% of evaluated cohort`} accent="indigo" />
        <KpiCard variant="featured" title="Est. Incremental Retained" value={`+${policies.causal_uplift.simulated_incremental_retained.toFixed(1)}`} subtitle={`vs +${policies.churn_risk.simulated_incremental_retained.toFixed(1)} churn-only`} />
        <KpiCard title="Simulated Revenue Protected" value={`$${policies.causal_uplift.simulated_revenue_protected.toLocaleString(undefined, { maximumFractionDigits: 0 })}`} subtitle={`Spend: $${policies.causal_uplift.campaign_cost.toLocaleString()}`} />
        <KpiCard title="Simulated Campaign ROI" value={`${policies.causal_uplift.simulated_roi_percent.toFixed(1)}%`} subtitle={`Net Value: $${policies.causal_uplift.simulated_net_business_value.toLocaleString(undefined, { maximumFractionDigits: 0 })}`} accent="emerald" />
      </div>

      <SectionCard title="Strategy Comparison (Causal Uplift vs. Churn-Risk vs. Random)" subtitle="Evaluated under identical budget and cost parameters">
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="strategy" tick={{ fontSize: 12 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend />
              <Bar dataKey="net_value" name="Simulated Net Value ($)" fill="#2563eb" radius={[10, 10, 10, 10]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </SectionCard>

      <SectionCard title="Prioritized Retention Target Queue" subtitle="Top ranked customers by Net Expected Value">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-medium uppercase tracking-wider text-slate-500">
                <th className="py-2.5 pr-4">Rank</th>
                <th className="py-2.5 pr-4">Customer</th>
                <th className="py-2.5 pr-4">Segment</th>
                <th className="py-2.5 pr-4 text-right">Churn Risk</th>
                <th className="py-2.5 pr-4 text-right">Uplift (CATE)</th>
                <th className="py-2.5 pr-4 text-right">Est. Benefit</th>
                <th className="py-2.5 pr-4 text-right">Net Value</th>
                <th className="py-2.5">Recommended Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {data.top_recommendations.slice(0, 25).map((r: any) => (
                <tr key={r.customer_index} className="hover:bg-slate-50">
                  <td className="py-2 pr-4 font-mono text-xs">#{r.priority_rank}</td>
                  <td className="py-2 pr-4 font-mono text-xs font-semibold">#{r.customer_index}</td>
                  <td className="py-2 pr-4">
                    <span className={`rounded-full border px-2 py-0.5 text-xs font-medium ${SEGMENT_BADGE[r.segment] || ''}`}>{r.segment}</span>
                  </td>
                  <td className="py-2 pr-4 text-right">{(r.churn_probability * 100).toFixed(2)}%</td>
                  <td className="py-2 pr-4 text-right font-semibold text-emerald-700">+{(r.retention_uplift * 100).toFixed(2)} pp</td>
                  <td className="py-2 pr-4 text-right">${r.expected_retention_benefit.toFixed(2)}</td>
                  <td className="py-2 pr-4 text-right font-semibold">${r.net_expected_value.toFixed(2)}</td>
                  <td className="py-2 text-xs font-medium text-slate-700">{r.recommended_action}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
};
