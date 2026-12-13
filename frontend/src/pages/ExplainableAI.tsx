import React, { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../api/client';
import { ErrorState, LoadingState, PageHeader, SectionCard } from '../components/ui';

export const ExplainableAI: React.FC = () => {
  const [globalXai, setGlobalXai] = useState<any>(null);
  const [custId, setCustId] = useState<number>(1);
  const [custXai, setCustXai] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const loadGlobal = async () => {
    setError(null);
    try {
      const [g, c] = await Promise.all([
        api.getGlobalExplainability(),
        api.getCustomerExplainability(custId),
      ]);
      setGlobalXai(g);
      setCustXai(c);
    } catch (e: any) {
      setError(e.message || 'Failed to load explainability data.');
    }
  };

  const inspectCustomer = async (id: number) => {
    try {
      const c = await api.getCustomerExplainability(id);
      setCustXai(c);
    } catch (e: any) {
      setError(e.message);
    }
  };

  useEffect(() => {
    loadGlobal();
  }, []);

  if (error) return <ErrorState message={error} onRetry={loadGlobal} />;
  if (!globalXai || !custXai) return <LoadingState label="Computing SHAP & Causal Treatment-Effect Explanations..." />;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Explainable AI"
        subtitle="Global & customer-level SHAP for churn risk separated from CausalForestDML CATE explanations"
        pills={[`Customer #${custXai.customer_index}`, custXai.segment]}
      />
      <div className="rounded-[20px] border border-[#bfdbfe] bg-[#eef4ff] p-4 text-xs text-[#1e3a8a] space-y-1">
        <div className="font-semibold">Scientific Interpretability Guardrails:</div>
        {globalXai.methodological_guardrails.map((g: string) => (
          <div key={g}>• {g}</div>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="Global Churn Prediction SHAP Summary"
          subtitle={globalXai.churn_shap.disclaimer}
        >
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={globalXai.churn_shap.top_features.slice(0, 12)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={85} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#f59e0b" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="Causal Treatment-Effect Drivers (CATE Surrogate SHAP)"
          subtitle={`Surrogate TreeSHAP R² = ${globalXai.cate_surrogate.surrogate_r2.toFixed(3)} explaining CausalForestDML heterogeneity`}
        >
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={globalXai.cate_surrogate.top_cate_drivers.slice(0, 12)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={85} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="mean_abs_cate_shap" name="Mean |CATE SHAP|" fill="#2563eb" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      </div>

      <SectionCard
        title="Customer-Level Dual Explanation (Churn Risk vs. Treatment Uplift)"
        subtitle={`Customer #${custXai.customer_index} · Segment: ${custXai.segment} · Churn Prob: ${(custXai.churn_probability * 100).toFixed(2)}% · Uplift: ${(custXai.retention_uplift * 100).toFixed(2)} pp`}
        rightSlot={
          <div className="flex items-center gap-2">
            <input
              type="number"
              min={1}
              max={11896}
              value={custId}
              onChange={(e) => setCustId(Number(e.target.value))}
              className="w-28 rounded-lg border border-slate-200 px-2.5 py-1 text-xs"
            />
            <button
              onClick={() => inspectCustomer(custId)}
              className="rounded-xl bg-[#141517] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#27292d]"
            >
              Explain Customer
            </button>
          </div>
        }
      >
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-600">
              Why Churn Risk? (Predictive SHAP)
            </h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={custXai.why_churn_risk.contributions.slice(0, 8)} layout="vertical" margin={{ left: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fontSize: 10 }} />
                  <YAxis type="category" dataKey="feature" width={80} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="shap_value" radius={[0, 4, 4, 0]}>
                    {custXai.why_churn_risk.contributions.slice(0, 8).map((c: any) => (
                      <Cell key={c.feature} fill={c.shap_value >= 0 ? '#ef4444' : '#10b981'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-600">
              Why Recommend / Suppress Intervention? (Causal CATE Drivers)
            </h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={custXai.why_intervention_effect.drivers.slice(0, 8)} layout="vertical" margin={{ left: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fontSize: 10 }} />
                  <YAxis type="category" dataKey="feature" width={80} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="cate_shap_value" radius={[0, 4, 4, 0]}>
                    {custXai.why_intervention_effect.drivers.slice(0, 8).map((d: any) => (
                      <Cell key={d.feature} fill={d.cate_shap_value >= 0 ? '#10b981' : '#ef4444'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </SectionCard>
    </div>
  );
};
