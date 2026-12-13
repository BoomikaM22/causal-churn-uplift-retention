import React, { useEffect, useState } from 'react';
import { Line, LineChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { CheckCircle2, Play } from 'lucide-react';
import { api } from '../api/client';
import { ErrorState, LoadingState, SectionCard } from '../components/ui';

export const ModelLaboratory: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const [selectedModel, setSelectedModel] = useState<any>(null);
  const [trainMsg, setTrainMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setError(null);
    try {
      const res = await api.getModels();
      setData(res);
      if (!selectedModel && res.churn_models.length > 0) {
        setSelectedModel(res.churn_models[0]);
      }
    } catch (e: any) {
      setError(e.message || 'Failed to load model registry.');
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleTrain = async () => {
    try {
      const res = await api.triggerTrain({ cv_folds: 5, random_state: 42 });
      setTrainMsg(res.message);
    } catch (e: any) {
      setTrainMsg(e.message);
    }
  };

  const handleActivate = async (name: string) => {
    await api.activateModel(name);
    await load();
  };

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return <LoadingState label="Loading Model Laboratory..." />;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Model Laboratory &amp; Version Registry</h2>
          <p className="text-xs text-slate-500">{data.evaluation_note}</p>
        </div>
        <button
          onClick={handleTrain}
          className="inline-flex items-center gap-2 rounded-full bg-[#2563eb] px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-[#1d4ed8]"
        >
          <Play className="h-4 w-4" /> Trigger Retraining Pipeline
        </button>
      </div>

      {trainMsg && (
        <div className="rounded-2xl border border-[#bfdbfe] bg-[#eef4ff] px-4 py-2.5 text-xs font-medium text-[#1d4ed8]">
          {trainMsg}
        </div>
      )}

      <SectionCard title="Conventional Churn Prediction Models (Untouched Test Set)" subtitle={`Active Best OOF Model: ${data.best_churn_model}`}>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-medium uppercase tracking-wider text-slate-500">
                <th className="py-2 pr-4">Model</th>
                <th className="py-2 pr-4 text-right">ROC-AUC</th>
                <th className="py-2 pr-4 text-right">PR-AUC</th>
                <th className="py-2 pr-4 text-right">F1</th>
                <th className="py-2 pr-4 text-right">Precision</th>
                <th className="py-2 pr-4 text-right">Recall</th>
                <th className="py-2 pr-4 text-right">Brier</th>
                <th className="py-2 pr-4 text-right">ECE</th>
                <th className="py-2 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {data.churn_models.map((m: any) => (
                <tr key={m.model_name} className="cursor-pointer hover:bg-slate-50" onClick={() => setSelectedModel(m)}>
                  <td className="py-2.5 pr-4 font-medium text-slate-900">
                    {m.display_name}
                    {m.is_active && <CheckCircle2 className="ml-1.5 inline h-3.5 w-3.5 text-emerald-600" />}
                  </td>
                  <td className="py-2.5 pr-4 text-right font-semibold">{m.test.roc_auc.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right">{m.test.pr_auc.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right">{m.test.f1_score.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right">{m.test.precision.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right">{m.test.recall.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right">{m.test.brier_score.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right">{m.test.ece.toFixed(4)}</td>
                  <td className="py-2.5 text-right">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        handleActivate(m.model_name);
                      }}
                      className="rounded border border-slate-200 px-2 py-1 text-xs font-medium hover:bg-slate-100"
                    >
                      {m.is_active ? 'Active' : 'Set Active'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      {selectedModel && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <SectionCard title={`Hyperparameters & Confusion Matrix — ${selectedModel.display_name}`} subtitle={`Version ${selectedModel.version} · Train time ${selectedModel.training_time_sec}s`}>
            <pre className="rounded-lg bg-slate-900 p-3 text-xs text-slate-100 overflow-x-auto">
              {JSON.stringify(selectedModel.hyperparameters, null, 2)}
            </pre>
            {selectedModel.test.confusion_matrix && (
              <div className="mt-4 grid grid-cols-2 gap-3 text-center text-xs">
                <div className="rounded-lg bg-emerald-50 p-3">TN: <span className="font-semibold">{selectedModel.test.confusion_matrix.tn}</span></div>
                <div className="rounded-lg bg-amber-50 p-3">FP: <span className="font-semibold">{selectedModel.test.confusion_matrix.fp}</span></div>
                <div className="rounded-lg bg-rose-50 p-3">FN: <span className="font-semibold">{selectedModel.test.confusion_matrix.fn}</span></div>
                <div className="rounded-xl bg-[#e8f0fe] p-3 text-[#1d4ed8]">TP: <span className="font-semibold">{selectedModel.test.confusion_matrix.tp}</span></div>
              </div>
            )}
          </SectionCard>

          {selectedModel.test.calibration_curve && (
            <SectionCard title="Probability Calibration Reliability Curve" subtitle="Mean predicted probability vs. empirical churn fraction">
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={selectedModel.test.calibration_curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="mean_predicted" tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 11 }} />
                    <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 11 }} />
                    <Tooltip formatter={(v: any) => `${(Number(v) * 100).toFixed(2)}%`} />
                    <Legend />
                    <Line type="monotone" dataKey="fraction_positive" name="Empirical Positive Rate" stroke="#2563eb" strokeWidth={2} />
                    <Line type="monotone" dataKey="mean_predicted" name="Perfect Calibration" stroke="#94a3b8" strokeDasharray="4 4" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </SectionCard>
          )}
        </div>
      )}
    </div>
  );
};
