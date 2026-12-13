import React, { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ArrowLeft } from 'lucide-react';
import { api } from '../api/client';
import { ErrorState, KpiCard, LoadingState, SEGMENT_BADGE, SectionCard } from '../components/ui';

export const CustomerProfile: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const customerIndex = Number(id || 1);
  const [profile, setProfile] = useState<any>(null);
  const [xai, setXai] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setError(null);
    try {
      const [p, x] = await Promise.all([
        api.getCustomerProfile(customerIndex),
        api.getCustomerExplainability(customerIndex),
      ]);
      setProfile(p);
      setXai(x);
    } catch (e: any) {
      setError(e.message || 'Failed to load customer profile.');
    }
  };

  useEffect(() => {
    load();
  }, [customerIndex]);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!profile || !xai) return <LoadingState label={`Loading Customer #${customerIndex} Causal Profile...`} />;

  const churnModelBars = Object.entries(profile.model_probabilities).map(([k, v]: [string, any]) => ({
    model: k.replace('_', ' '),
    probability: Number((v * 100).toFixed(2)),
  }));

  const upliftModelBars = Object.entries(profile.uplift_model_comparison).map(([k, v]: [string, any]) => ({
    model: k.replace(/_/g, ' '),
    uplift: Number((v * 100).toFixed(3)),
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Link
            to="/customers"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <ArrowLeft className="h-3.5 w-3.5" /> Back to Customers
          </Link>
          <h2 className="text-xl font-semibold text-slate-900">Customer #{profile.customer_index}</h2>
          <span className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${SEGMENT_BADGE[profile.segment] || ''}`}>
            {profile.segment}
          </span>
        </div>
        <div className="text-xs text-slate-500">
          Split: <span className="font-semibold uppercase">{profile.split}</span> · Observed t={profile.observed_treatment} · y={profile.observed_churn}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard title="Churn Probability" value={`${(profile.churn_probability * 100).toFixed(2)}%`} subtitle={`Risk Tier: ${profile.risk_tier}`} accent="amber" />
        <KpiCard
          title="Causal Retention Uplift"
          value={`${profile.causal_estimates.retention_uplift >= 0 ? '+' : ''}${(profile.causal_estimates.retention_uplift * 100).toFixed(2)} pp`}
          subtitle={`95% CI: [${(profile.causal_estimates.ci_lower * 100).toFixed(2)}, ${(profile.causal_estimates.ci_upper * 100).toFixed(2)}] pp`}
          accent="emerald"
        />
        <KpiCard
          title="Control vs. Treated Risk"
          value={`${(profile.causal_estimates.p_churn_control * 100).toFixed(2)}% → ${(profile.causal_estimates.p_churn_treatment * 100).toFixed(2)}%`}
          subtitle={`Propensity e(x): ${(profile.causal_estimates.propensity_score * 100).toFixed(1)}%`}
          accent="indigo"
        />
        <KpiCard
          title="Treatment Responsiveness"
          value={`${profile.causal_estimates.responsiveness_score.toFixed(1)}%`}
          subtitle={`P(Uplift > 0) = ${(profile.causal_estimates.prob_positive_uplift * 100).toFixed(1)}%`}
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Churn Risk Across 4 Models" subtitle="Predicted churn probability (%)">
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={churnModelBars}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 11 }} />
                <YAxis unit="%" tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v: any) => `${v}%`} />
                <Bar dataKey="probability" fill="#2563eb" radius={[8, 8, 8, 8]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard title="Estimated Uplift Across 5 Causal/Uplift Models" subtitle="Expected retention gain (pp)">
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={upliftModelBars}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 10 }} />
                <YAxis unit=" pp" tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v: any) => `${v} pp`} />
                <Bar dataKey="uplift" radius={[4, 4, 0, 0]}>
                  {upliftModelBars.map((entry) => (
                    <Cell key={entry.model} fill={entry.uplift >= 0 ? '#10b981' : '#ef4444'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="Why This Churn Risk? (Predictive SHAP)"
          subtitle="Feature contributions to baseline churn probability P(Y=1|X)"
        >
          <div className="space-y-2">
            {xai.why_churn_risk.contributions.slice(0, 8).map((c: any) => (
              <div key={c.feature} className="flex items-center justify-between text-xs">
                <span className="font-mono text-slate-700">{c.feature}</span>
                <span className={`font-mono font-semibold ${c.shap_value >= 0 ? 'text-rose-600' : 'text-emerald-600'}`}>
                  {c.shap_value >= 0 ? '+' : ''}{c.shap_value.toFixed(4)}
                </span>
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard
          title="Why This Intervention Effect? (Causal CATE Surrogate)"
          subtitle="Feature drivers of CausalForestDML treatment-effect heterogeneity"
        >
          <div className="space-y-2">
            {xai.why_intervention_effect.drivers.slice(0, 8).map((d: any) => (
              <div key={d.feature} className="flex items-center justify-between text-xs">
                <span className="font-mono text-slate-700">{d.feature}</span>
                <span className={`font-mono font-semibold ${d.cate_shap_value >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>
                  {d.cate_shap_value >= 0 ? '+' : ''}{d.cate_shap_value.toFixed(5)}
                </span>
              </div>
            ))}
          </div>
        </SectionCard>
      </div>
    </div>
  );
};
