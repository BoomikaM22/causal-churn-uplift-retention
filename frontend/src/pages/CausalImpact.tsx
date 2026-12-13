import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api/client';
import { ErrorState, KpiCard, LoadingState, PageHeader, SectionCard } from '../components/ui';

export const CausalImpact: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setError(null);
    try {
      const res = await api.getCausalOverview();
      setData(res);
    } catch (e: any) {
      setError(e.message || 'Failed to load causal impact analysis.');
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return <LoadingState label="Computing CausalForestDML ATE, CATE & Positivity Diagnostics..." />;

  const cf = data.causal_forest_details;
  const prop = data.propensity_diagnostics;
  const stats = data.cate_summary_stats;
  const research = data.research_experiments;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Causal Impact Analysis"
        subtitle="Cross-fitted CausalForestDML ATE/CATE, positivity balance, ablation, sensitivity & multi-seed stability"
        pills={['cv = 5 Cross-Fitting', 'Doubly Robust DML']}
      />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          variant="featured"
          title="Causal Forest ATE"
          value={`${cf.ate_uplift >= 0 ? '+' : ''}${(cf.ate_uplift * 100).toFixed(3)} pp`}
          subtitle={`95% CI: [${(cf.ate_uplift_ci_lower * 100).toFixed(3)}, ${(cf.ate_uplift_ci_upper * 100).toFixed(3)}] pp`}
        />
        <KpiCard
          title="CATE Heterogeneity (Std)"
          value={`${(stats.std * 100).toFixed(3)} pp`}
          subtitle={`Range: ${(stats.p10 * 100).toFixed(2)}% to ${(stats.p90 * 100).toFixed(2)}% (p10–p90)`}
          accent="emerald"
        />
        <KpiCard
          title="Positive Uplift Share"
          value={`${(stats.positive_fraction * 100).toFixed(1)}%`}
          subtitle="Customers with u(x) > 0"
        />
        <KpiCard
          title="Propensity OOF AUC / IPW SMD"
          value={`${prop.oof_roc_auc.toFixed(3)} / ${prop.covariate_balance.mean_abs_smd_ipw.toFixed(3)}`}
          subtitle={`Raw SMD ${prop.covariate_balance.mean_abs_smd_unweighted.toFixed(3)} → IPW ${prop.covariate_balance.mean_abs_smd_ipw.toFixed(3)}`}
          accent="amber"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="Individual Treatment Effect (CATE) Distribution"
          subtitle="Estimated retention uplift u(x) = -tau_churn(x) across 11,896 customers"
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.cate_histogram}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 10 }} interval={2} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" name="Customers" radius={[3, 3, 0, 0]}>
                  {data.cate_histogram.map((b: any) => (
                    <Cell key={b.label} fill={b.bin_start >= 0 ? '#10b981' : '#ef4444'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="Observed Treatment vs. Control Churn by Uplift Decile"
          subtitle="Validates whether higher CausalForestDML deciles show greater observed churn reduction"
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.decile_outcomes}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="decile" tick={{ fontSize: 11 }} />
                <YAxis tickFormatter={(v) => `${(v * 100).toFixed(1)}%`} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v: any) => `${(Number(v) * 100).toFixed(2)}%`} />
                <Legend />
                <Line type="monotone" dataKey="control_churn_rate" name="Control Churn (t=0)" stroke="#f59e0b" strokeWidth={2} />
                <Line type="monotone" dataKey="treated_churn_rate" name="Treated Churn (t=1)" stroke="#10b981" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="CATE Estimates with 95% Confidence Intervals"
          subtitle="Stratified sample of 60 customers ordered from highest to lowest uplift"
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.confidence_interval_sample}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="customer_index" tick={{ fontSize: 10 }} />
                <YAxis tickFormatter={(v) => `${(v * 100).toFixed(1)}%`} tick={{ fontSize: 11 }} />
                <ReferenceLine y={0} stroke="#64748b" strokeDasharray="4 4" />
                <Tooltip formatter={(v: any) => `${(Number(v) * 100).toFixed(2)} pp`} />
                <Legend />
                <Line type="monotone" dataKey="ci_upper" name="95% CI Upper" stroke="#94a3b8" dot={false} strokeDasharray="3 3" />
                <Line type="monotone" dataKey="retention_uplift" name="CATE u(x)" stroke="#2563eb" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="ci_lower" name="95% CI Lower" stroke="#94a3b8" dot={false} strokeDasharray="3 3" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="Causal Forest Heterogeneity Feature Importance"
          subtitle="Covariates driving treatment effect variation (not churn risk)"
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={cf.causal_feature_importance.slice(0, 12)} layout="vertical" margin={{ left: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={76} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="importance" fill="#3b82f6" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      </div>

      {/* Research Experiments: Ablation, Sensitivity, Stability */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <SectionCard title="Feature Ablation (Test Set)" subtitle="CausalForestDML across feature subsets">
          <div className="space-y-3 text-xs">
            {research.ablation.map((row: any) => (
              <div key={row.variant} className="rounded-lg border border-slate-100 bg-slate-50 p-3">
                <div className="font-semibold text-slate-800">{row.variant}</div>
                <div className="mt-1 flex justify-between text-slate-600 tabular-nums">
                  <span>Qini: {row.test_qini_coefficient.toFixed(5)}</span>
                  <span>Uplift@20%: {(row.test_uplift_at_20 * 100).toFixed(2)}%</span>
                </div>
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard title="Propensity Trimming Sensitivity" subtitle="Doubly Robust policy gain stability">
          <div className="space-y-2 text-xs">
            {research.sensitivity.propensity_clip_sensitivity.map((r: any) => (
              <div key={r.clip_threshold} className="flex items-center justify-between rounded-lg border border-slate-100 px-3 py-2 tabular-nums">
                <span className="font-mono text-slate-700">clip [{r.clip_threshold}, {(1 - r.clip_threshold).toFixed(2)}]</span>
                <span className="font-semibold text-emerald-700">DR Gain {(r.dr_gain_over_none * 100 >= 0 ? '+' : '')}{(r.dr_gain_over_none * 100).toFixed(3)} pp</span>
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard title="Multi-Seed Stability Analysis" subtitle="CausalForestDML across random seeds">
          <div className="mb-3 rounded-lg bg-slate-50 p-3 text-xs text-slate-700 tabular-nums">
            <div>ATE Mean ± Std: {(research.stability.ate_mean * 100).toFixed(3)} ± {(research.stability.ate_std * 100).toFixed(3)} pp</div>
            <div className="mt-1">Top-20% Jaccard Overlap: {(research.stability.top20_jaccard_overlap_mean * 100).toFixed(1)}%</div>
          </div>
          <div className="space-y-1.5 text-xs">
            {research.stability.seed_runs.map((s: any) => (
              <div key={s.seed} className="flex justify-between border-b border-slate-100 py-1 tabular-nums">
                <span className="font-mono">Seed {s.seed}</span>
                <span>Qini {s.qini_coefficient.toFixed(5)} · U@20 {(s.uplift_at_20 * 100).toFixed(2)}%</span>
              </div>
            ))}
          </div>
        </SectionCard>
      </div>
    </div>
  );
};
