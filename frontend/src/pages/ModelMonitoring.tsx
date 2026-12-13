import React, { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../api/client';
import { ErrorState, KpiCard, LoadingState, PageHeader, SectionCard } from '../components/ui';

export const ModelMonitoring: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setError(null);
    try {
      const res = await api.getMonitoringStatus();
      setData(res);
    } catch (e: any) {
      setError(e.message || 'Failed to load monitoring status.');
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return <LoadingState label="Checking covariate PSI/KS drift and prediction stability..." />;

  const mon = data.monitoring;
  const sum = mon.summary;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Model Monitoring"
        subtitle="Covariate PSI/KS drift, score distribution stability, and retraining diagnostics"
        pills={[`Status: ${mon.retrain_status}`, `${data.live_inference_count} live inferences`]}
      />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard variant="featured" title="Monitoring Health" value={mon.retrain_status} subtitle={mon.recommendations[0]} />
        <KpiCard title="Prediction PSI (Dev vs Test)" value={sum.prediction_psi.toFixed(4)} subtitle="Threshold: < 0.10 stable" />
        <KpiCard title="CATE Uplift PSI" value={sum.uplift_psi.toFixed(4)} subtitle={`Treatment Rate: ${(sum.ref_treatment_rate * 100).toFixed(1)}% vs ${(sum.cur_treatment_rate * 100).toFixed(1)}%`} />
        <KpiCard title="Logged Live Predictions" value={String(data.live_inference_count)} subtitle={`Critical drift features: ${sum.critical_drift_features}`} />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Churn Probability Distribution (Dev Pool vs. Test Set)" subtitle="Checks score stability across stratified cohorts">
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.prediction_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="bucket" tick={{ fontSize: 10 }} />
                <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v: any) => `${(Number(v) * 100).toFixed(2)}%`} />
                <Legend />
                <Bar dataKey="dev_share" name="Dev Pool (80%)" fill="#64748b" radius={[3, 3, 0, 0]} />
                <Bar dataKey="test_share" name="Holdout Test (20%)" fill="#2563eb" radius={[6, 6, 6, 6]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard title="Top Feature Drift Diagnostics (PSI & KS Test)" subtitle="Top 20 continuous PCA components monitored">
          <div className="max-h-72 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 uppercase text-slate-500">
                  <th className="py-2 pr-3">Feature</th>
                  <th className="py-2 pr-3 text-right">PSI</th>
                  <th className="py-2 pr-3 text-right">KS Stat</th>
                  <th className="py-2 pr-3 text-right">KS p-val</th>
                  <th className="py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {mon.feature_drift.slice(0, 12).map((f: any) => (
                  <tr key={f.feature}>
                    <td className="py-1.5 pr-3 font-mono font-semibold">{f.feature}</td>
                    <td className="py-1.5 pr-3 text-right">{f.psi.toFixed(4)}</td>
                    <td className="py-1.5 pr-3 text-right">{f.ks_statistic.toFixed(4)}</td>
                    <td className="py-1.5 pr-3 text-right">{f.ks_p_value.toFixed(3)}</td>
                    <td className="py-1.5 text-emerald-700 font-medium">{f.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>
    </div>
  );
};
