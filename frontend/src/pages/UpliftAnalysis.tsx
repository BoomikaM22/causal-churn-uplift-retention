import React, { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../api/client';
import { ErrorState, LoadingState, SectionCard } from '../components/ui';

const LINE_COLORS: Record<string, string> = {
  causal_forest_dml: '#2563eb',
  uplift_random_forest: '#10b981',
  x_learner: '#0ea5e9',
  t_learner: '#f59e0b',
  s_learner: '#8b5cf6',
  random_baseline: '#94a3b8',
};

export const UpliftAnalysis: React.FC = () => {
  const [split, setSplit] = useState<'test' | 'cv_oof'>('test');
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async (sp = split) => {
    setError(null);
    try {
      const res = await api.getUpliftComparison(sp);
      setData(res);
    } catch (e: any) {
      setError(e.message || 'Failed to load uplift analysis.');
    }
  };

  useEffect(() => {
    load(split);
  }, [split]);

  if (error) return <ErrorState message={error} onRetry={() => load(split)} />;
  if (!data) return <LoadingState label="Computing Qini curves, AUUC & Uplift@K..." />;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Uplift Model Benchmarking</h2>
          <p className="text-xs text-slate-500">
            S-Learner, T-Learner, X-Learner, Uplift Random Forest &amp; CausalForestDML compared on Qini, AUUC &amp; DR Policy Value
          </p>
        </div>
        <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 text-xs">
          <button
            onClick={() => setSplit('test')}
            className={`rounded-full px-3.5 py-1.5 font-medium ${split === 'test' ? 'bg-[#2563eb] text-white' : 'text-[#475569]'}`}
          >
            Untouched Test Set (20%)
          </button>
          <button
            onClick={() => setSplit('cv_oof')}
            className={`rounded-full px-3.5 py-1.5 font-medium ${split === 'cv_oof' ? 'bg-[#2563eb] text-white' : 'text-[#475569]'}`}
          >
            5-Fold CV OOF (80%)
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Qini Curves (Incremental Retained Customers)" subtitle="Model ranking vs. random targeting baseline">
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.qini_chart_data}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="fraction_pct" unit="%" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="causal_forest_dml" name="Causal Forest DML" stroke={LINE_COLORS.causal_forest_dml} strokeWidth={2.5} dot={false} />
                <Line type="monotone" dataKey="uplift_random_forest" name="Uplift RF" stroke={LINE_COLORS.uplift_random_forest} strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="x_learner" name="X-Learner" stroke={LINE_COLORS.x_learner} strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="t_learner" name="T-Learner" stroke={LINE_COLORS.t_learner} strokeWidth={1.8} dot={false} />
                <Line type="monotone" dataKey="s_learner" name="S-Learner" stroke={LINE_COLORS.s_learner} strokeWidth={1.8} dot={false} />
                <Line type="monotone" dataKey="random_baseline" name="Random" stroke={LINE_COLORS.random_baseline} strokeDasharray="4 4" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard title="Uplift by Customer Segment" subtitle="Estimated CausalForestDML uplift vs. observed retention gain">
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.segment_uplift}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="segment" tick={{ fontSize: 11 }} />
                <YAxis tickFormatter={(v) => `${(v * 100).toFixed(1)}%`} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v: any) => `${(Number(v) * 100).toFixed(2)} pp`} />
                <Legend />
                <Bar dataKey="estimated_uplift" name="Estimated Uplift (CATE)" fill="#2563eb" radius={[8, 8, 8, 8]} />
                <Bar dataKey="observed_retention_gain" name="Observed Gain (t=1 vs t=0)" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      </div>

      <SectionCard title="Uplift Model Evaluation Matrix" subtitle={`Split: ${data.split.toUpperCase()} · Best OOF Qini: ${data.best_uplift_model}`}>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-medium uppercase tracking-wider text-slate-500">
                <th className="py-2.5 pr-4">Model</th>
                <th className="py-2.5 pr-4 text-right">Qini Coeff</th>
                <th className="py-2.5 pr-4 text-right">AUUC</th>
                <th className="py-2.5 pr-4 text-right">Uplift@10%</th>
                <th className="py-2.5 pr-4 text-right">Uplift@20%</th>
                <th className="py-2.5 pr-4 text-right">Uplift@30%</th>
                <th className="py-2.5 pr-4 text-right">ATE Est.</th>
                <th className="py-2.5 text-right">DR Policy Gain</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {data.models.map((m: any) => (
                <tr key={m.model_name} className="hover:bg-slate-50">
                  <td className="py-2.5 pr-4 font-medium text-slate-900">{m.display_name}</td>
                  <td className="py-2.5 pr-4 text-right font-mono text-xs">{m.qini_coefficient.toFixed(6)}</td>
                  <td className="py-2.5 pr-4 text-right">{m.auuc.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right">{(m.uplift_at_10 * 100).toFixed(2)}%</td>
                  <td className="py-2.5 pr-4 text-right">{(m.uplift_at_20 * 100).toFixed(2)}%</td>
                  <td className="py-2.5 pr-4 text-right">{(m.uplift_at_30 * 100).toFixed(2)}%</td>
                  <td className="py-2.5 pr-4 text-right">{(m.ate_estimate * 100).toFixed(3)} pp</td>
                  <td className="py-2.5 text-right font-semibold text-emerald-700">
                    {m.dr_gain_over_none >= 0 ? '+' : ''}{(m.dr_gain_over_none * 100).toFixed(3)} pp
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
};
