import React, { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Sparkles } from 'lucide-react';
import { api } from '../api/client';
import { ErrorState, KpiCard, LoadingState, PageHeader, RISK_BADGE, SEGMENT_BADGE, SectionCard } from '../components/ui';

export const ChurnPrediction: React.FC = () => {
  const [customerId, setCustomerId] = useState<string>('1');
  const [pc1, setPc1] = useState<string>('0.0');
  const [pc2, setPc2] = useState<string>('0.0');
  const [pc3, setPc3] = useState<string>('0.0');
  const [factor1, setFactor1] = useState<string>('V1');
  const [result, setResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runPrediction = async (useOverrides = false) => {
    setLoading(true);
    setError(null);
    try {
      const idx = customerId.trim() ? Number(customerId) : null;
      const features = useOverrides
        ? { PC1: Number(pc1), PC2: Number(pc2), PC3: Number(pc3), FACTOR1: factor1 }
        : {};
      const res = await api.predictCustomer({ customer_index: idx, features });
      setResult(res);
    } catch (e: any) {
      setError(e.message || 'Prediction failed.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runPrediction(false);
  }, []);

  if (error && !result) return <ErrorState message={error} onRetry={() => runPrediction(false)} />;
  if (!result && loading) return <LoadingState label="Scoring customer across churn & causal models..." />;

  const modelComp = result
    ? Object.entries(result.model_probabilities).map(([k, v]: [string, any]) => ({
        model: k.replace('_', ' '),
        prob: Number((v * 100).toFixed(2)),
      }))
    : [];

  return (
    <div className="space-y-5">
      <PageHeader
        title="Churn Prediction"
        subtitle="Individual churn scoring, multi-model comparison, and causal treatment-effect estimation"
        pills={['4 Churn Classifiers', 'CausalForestDML + SHAP']}
      />
      <SectionCard
        title="Individual Churn & Treatment-Effect Predictor"
        subtitle="Score an existing customer or simulate modified PCA/Factor covariates in real time"
      >
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-6">
          <div>
            <label className="block text-xs font-medium text-slate-600">Customer ID (1–11896)</label>
            <input
              type="number"
              min={1}
              max={11896}
              value={customerId}
              onChange={(e) => setCustomerId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600">Override PC1</label>
            <input
              type="number"
              step="0.2"
              value={pc1}
              onChange={(e) => setPc1(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600">Override PC2</label>
            <input
              type="number"
              step="0.2"
              value={pc2}
              onChange={(e) => setPc2(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600">Override PC3</label>
            <input
              type="number"
              step="0.2"
              value={pc3}
              onChange={(e) => setPc3(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600">FACTOR1 Level</label>
            <select
              value={factor1}
              onChange={(e) => setFactor1(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm"
            >
              {['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10'].map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </div>
          <div className="flex items-end gap-2">
            <button
              onClick={() => runPrediction(false)}
              disabled={loading}
              className="flex-1 rounded-xl bg-[#141517] px-3 py-2 text-sm font-medium text-white shadow-xs hover:bg-[#27292d] disabled:opacity-50"
            >
              Score ID
            </button>
            <button
              onClick={() => runPrediction(true)}
              disabled={loading}
              className="inline-flex items-center gap-1 rounded-xl border border-[#e5e7eb] bg-white px-3 py-2 text-sm font-medium text-[#111315] hover:bg-[#fafafa] disabled:opacity-50"
              title="Run with overrides"
            >
              <Sparkles className="h-4 w-4 text-[#2563eb]" /> Test
            </button>
          </div>
        </div>
        {error && <p className="mt-3 text-xs text-rose-600">{error}</p>}
      </SectionCard>

      {result && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              title="Churn Probability"
              value={`${(result.churn_probability * 100).toFixed(2)}%`}
              subtitle={`Best Model: ${result.best_churn_model}`}
              accent="amber"
            />
            <div className="zentra-card rounded-[20px] p-5">
              <div className="text-xs font-medium uppercase tracking-wider text-slate-500">Risk &amp; Segment</div>
              <div className="mt-2 flex flex-wrap gap-2">
                <span className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${RISK_BADGE[result.risk_tier] || ''}`}>
                  {result.risk_tier} Risk
                </span>
                <span className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${SEGMENT_BADGE[result.segmentation.segment] || ''}`}>
                  {result.segmentation.segment}
                </span>
              </div>
              <p className="mt-2 text-xs text-slate-500">
                Action: <span className="font-semibold text-slate-700">{result.retention_decision.recommended_action}</span>
              </p>
            </div>
            <KpiCard
              variant="featured"
              title="Retention Uplift (CATE)"
              value={`${result.causal_estimates.retention_uplift >= 0 ? '+' : ''}${(result.causal_estimates.retention_uplift * 100).toFixed(2)} pp`}
              subtitle={`95% CI: [${(result.causal_estimates.ci_lower * 100).toFixed(2)}, ${(result.causal_estimates.ci_upper * 100).toFixed(2)}] pp`}
            />
            <KpiCard
              title="Net Retention Value"
              value={`$${result.retention_decision.net_expected_value.toFixed(2)}`}
              subtitle={`Benefit $${result.retention_decision.expected_retention_benefit.toFixed(2)} − Cost $${result.retention_decision.intervention_cost}`}
              accent="indigo"
            />
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <SectionCard title="Churn Probability Comparison Across 4 Models" subtitle="Logistic Regression, Random Forest, XGBoost, LightGBM">
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={modelComp}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="model" tick={{ fontSize: 11 }} />
                    <YAxis unit="%" tick={{ fontSize: 11 }} />
                    <Tooltip formatter={(v: any) => `${v}%`} />
                    <Bar dataKey="prob" fill="#2563eb" radius={[8, 8, 8, 8]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </SectionCard>

            <SectionCard
              title="Local SHAP Churn Risk Drivers"
              subtitle="Explains baseline churn prediction (distinct from causal uplift recommendation)"
            >
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={result.churn_shap.contributions.slice(0, 8)} layout="vertical" margin={{ left: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="feature" width={72} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="shap_value" radius={[0, 4, 4, 0]}>
                      {result.churn_shap.contributions.slice(0, 8).map((c: any) => (
                        <Cell key={c.feature} fill={c.shap_value >= 0 ? '#ef4444' : '#10b981'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </SectionCard>
          </div>
        </>
      )}
    </div>
  );
};
