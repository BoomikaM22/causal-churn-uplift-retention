import React, { useEffect, useState } from 'react';
import { Download, FileJson, FileSpreadsheet, FileText } from 'lucide-react';
import { api } from '../api/client';
import { SectionCard } from '../components/ui';

export const Reports: React.FC = () => {
  const [summary, setSummary] = useState<any>(null);

  useEffect(() => {
    api.getDatasetSummary().then(setSummary).catch(() => {});
  }, []);

  const downloads = [
    {
      title: 'Executive & Research PDF Report',
      description: 'Comprehensive ReportLab PDF summarizing dataset validation, 4 churn models, 5 uplift/causal models, segmentation, and policy ROI.',
      href: api.reportDownloadUrl('executive.pdf'),
      icon: FileText,
      label: 'Download PDF Report',
    },
    {
      title: 'Customer Predictions & CATE Export (CSV)',
      description: 'All 11,896 customer records with churn probabilities, propensity scores, CausalForestDML uplift, 95% CIs, and segments.',
      href: api.reportDownloadUrl('predictions.csv'),
      icon: FileSpreadsheet,
      label: 'Download Predictions CSV',
    },
    {
      title: 'Retention Campaign Recommendations (CSV)',
      description: 'Prioritized target list ranked by net expected incremental value under $15,000 budget and $15 unit cost.',
      href: api.reportDownloadUrl('recommendations.csv'),
      icon: FileSpreadsheet,
      label: 'Download Campaign CSV',
    },
    {
      title: 'Full Experiment Evaluation Metrics (JSON)',
      description: 'Complete machine-readable benchmark outputs, calibration curves, Qini arrays, ablation, sensitivity, and stability results.',
      href: api.reportDownloadUrl('evaluation.json'),
      icon: FileJson,
      label: 'Download Evaluation JSON',
    },
  ];

  return (
    <div className="space-y-6">
      <SectionCard
        title="Research & Business Deliverables Export Center"
        subtitle="Generate real-time exports directly from PostgreSQL & persisted ML evaluation artifacts"
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {downloads.map(({ title, description, href, icon: Icon, label }) => (
            <div key={title} className="flex flex-col justify-between rounded-xl border border-slate-200 bg-slate-50/70 p-5">
              <div>
                <div className="flex items-center gap-2.5 text-slate-900">
                  <Icon className="h-5 w-5 text-[#2563eb]" />
                  <h3 className="text-sm font-semibold">{title}</h3>
                </div>
                <p className="mt-2 text-xs leading-relaxed text-slate-600">{description}</p>
              </div>
              <a
                href={href}
                target="_blank"
                rel="noreferrer"
                className="mt-4 inline-flex w-fit items-center gap-2 rounded-full bg-[#2563eb] px-4 py-2 text-xs font-medium text-white shadow-sm hover:bg-[#1d4ed8]"
              >
                <Download className="h-3.5 w-3.5" /> {label}
              </a>
            </div>
          ))}
        </div>
      </SectionCard>

      {summary?.validation_report && (
        <SectionCard title="Dataset Provenance & Licensing Compliance" subtitle="Orange Belgium Customer Churn Uplift Benchmark">
          <div className="space-y-2 text-xs text-slate-600">
            <div><span className="font-semibold text-slate-800">Citation:</span> Verhelst, T., Mercier, D., Shrestha, J., &amp; Bontempi, G. (arXiv:2312.07206)</div>
            <div><span className="font-semibold text-slate-800">License:</span> CC BY-NC-ND 4.0 (Non-Commercial, No-Derivatives academic benchmark)</div>
            <div><span className="font-semibold text-slate-800">Verified Integrity:</span> {summary.validation_report.row_count.toLocaleString()} records, {summary.validation_report.missing_total} nulls, {summary.validation_report.duplicate_rows} duplicates</div>
            <div><span className="font-semibold text-slate-800">Excluded Constant Features:</span> {summary.validation_report.constant_columns.join(', ')}</div>
          </div>
        </SectionCard>
      )}
    </div>
  );
};
