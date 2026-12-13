import React, { useEffect, useState } from 'react';
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../api/client';
import { ErrorState, KpiCard, LoadingState, PageHeader, SectionCard } from '../components/ui';

export const BusinessSimulator: React.FC = () => {
  const [budget, setBudget] = useState(5000);
  const [cost, setCost] = useState(15);
  const [ltv, setLtv] = useState(350);
  const [maxCustomers, setMaxCustomers] = useState(500);
  const [offerName, setOfferName] = useState('Simulated Retention Call + Loyalty Credit');
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const simulate = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.runSimulator({
        budget,
        intervention_cost: cost,
        customer_ltv: ltv,
        max_customers: maxCustomers,
        offer_name: offerName,
        split_filter: 'test',
      });
      setData(res);
    } catch (e: any) {
      setError(e.message || 'Simulation failed.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    simulate();
  }, []);

  if (error && !data) return <ErrorState message={error} onRetry={simulate} />;
  if (!data) return <LoadingState label="Running counterfactual budget & ROI simulation..." />;

  const p = data.scenario.policies;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Business Simulator"
        subtitle="Counterfactual retention budget, unit cost, LTV, and targeting strategy sweep"
        pills={[`Budget $${budget.toLocaleString()}`, `LTV $${ltv}`]}
      />
      <div className="rounded-[20px] border border-amber-200 bg-amber-50/80 p-4 text-xs text-amber-900">
        <span className="font-semibold">Configurable Business Simulation Notice:</span> {data.simulation_disclaimer}
      </div>

      <SectionCard title="Scenario Parameters" subtitle="Adjust campaign budget, unit intervention cost, LTV, and target cap">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <div>
            <label className="block text-xs font-medium text-slate-600">Offer Scenario Label</label>
            <input type="text" value={offerName} onChange={(e) => setOfferName(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm" />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600">Budget ($): {budget.toLocaleString()}</label>
            <input type="range" min={500} max={35000} step={500} value={budget} onChange={(e) => setBudget(Number(e.target.value))} className="mt-2 w-full" />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600">Unit Cost ($): {cost}</label>
            <input type="range" min={5} max={75} step={1} value={cost} onChange={(e) => setCost(Number(e.target.value))} className="mt-2 w-full" />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600">Customer LTV ($): {ltv}</label>
            <input type="range" min={100} max={1000} step={25} value={ltv} onChange={(e) => setLtv(Number(e.target.value))} className="mt-2 w-full" />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600">Max Customers: {maxCustomers}</label>
            <input type="range" min={50} max={2380} step={50} value={maxCustomers} onChange={(e) => setMaxCustomers(Number(e.target.value))} className="mt-2 w-full" />
          </div>
        </div>
        <div className="mt-4 flex justify-end">
          <button onClick={simulate} disabled={loading} className="rounded-xl bg-[#141517] px-5 py-2 text-sm font-medium text-white shadow-xs hover:bg-[#27292d] disabled:opacity-50">
            {loading ? 'Simulating...' : 'Run Business Simulation'}
          </button>
        </div>
      </SectionCard>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <KpiCard
          variant="featured"
          title="Causal Uplift Net Value"
          value={`$${p.causal_uplift.simulated_net_business_value.toLocaleString(undefined, { maximumFractionDigits: 0 })}`}
          subtitle={`ROI: ${p.causal_uplift.simulated_roi_percent.toFixed(1)}% · Targeted: ${p.causal_uplift.targeted_customers}`}
        />
        <KpiCard
          title="Churn-Risk Net Value"
          value={`$${p.churn_risk.simulated_net_business_value.toLocaleString(undefined, { maximumFractionDigits: 0 })}`}
          subtitle={`ROI: ${p.churn_risk.simulated_roi_percent.toFixed(1)}% · Targeted: ${p.churn_risk.targeted_customers}`}
          accent="amber"
        />
        <KpiCard
          title="Random Targeting Net Value"
          value={`$${p.random.simulated_net_business_value.toLocaleString(undefined, { maximumFractionDigits: 0 })}`}
          subtitle={`ROI: ${p.random.simulated_roi_percent.toFixed(1)}% · Targeted: ${p.random.targeted_customers}`}
          accent="rose"
        />
      </div>

      <SectionCard title="Simulated Net Business Value Across Budget Coverage (5% → 100%)" subtitle="Compares Causal Uplift vs. Churn-Risk vs. Random allocation on untouched test cohort">
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.budget_sweep_curve}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="target_pct" unit="%" tick={{ fontSize: 11 }} />
              <YAxis tickFormatter={(v) => `$${v}`} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v: any) => `$${Number(v).toLocaleString()}`} />
              <Legend />
              <Line type="monotone" dataKey="causal_net_value" name="Causal Uplift Policy" stroke="#10b981" strokeWidth={2.5} />
              <Line type="monotone" dataKey="churn_net_value" name="Churn-Risk Policy" stroke="#f59e0b" strokeWidth={2} />
              <Line type="monotone" dataKey="random_net_value" name="Random Policy" stroke="#94a3b8" strokeDasharray="4 4" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </SectionCard>
    </div>
  );
};
