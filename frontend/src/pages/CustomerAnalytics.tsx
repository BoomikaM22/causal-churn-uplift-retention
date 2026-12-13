import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Search } from 'lucide-react';
import { api } from '../api/client';
import { ErrorState, LoadingState, PageHeader, RISK_BADGE, SEGMENT_BADGE, SectionCard } from '../components/ui';

export const CustomerAnalytics: React.FC = () => {
  const [customers, setCustomers] = useState<any>(null);
  const [segments, setSegments] = useState<any[]>([]);
  const [page, setPage] = useState(1);
  const [segment, setSegment] = useState('All');
  const [riskTier, setRiskTier] = useState('All');
  const [split, setSplit] = useState('all');
  const [search, setSearch] = useState('');
  const [sortBy, setSortBy] = useState('retention_uplift');
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setError(null);
    try {
      const [res, segRes] = await Promise.all([
        api.getCustomers({ page, page_size: 20, segment, risk_tier: riskTier, split, search, sort_by: sortBy, sort_dir: 'desc' }),
        api.getSegmentsSummary(),
      ]);
      setCustomers(res);
      setSegments(segRes.segments);
    } catch (e: any) {
      setError(e.message || 'Failed to load customer analytics.');
    }
  };

  useEffect(() => {
    load();
  }, [page, segment, riskTier, split, sortBy]);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!customers) return <LoadingState label="Loading customer-level causal analytics..." />;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Customer Analytics"
        subtitle="Customer-level churn risk, CausalForestDML treatment effects, and four-quadrant segmentation"
        pills={[`${customers.total.toLocaleString()} matching records`, `Filter: ${segment}`]}
      />
      {/* Segment Summary Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {segments.map((s) => (
          <button
            key={s.segment}
            onClick={() => {
              setSegment(segment === s.segment ? 'All' : s.segment);
              setPage(1);
            }}
            className={`zentra-card rounded-[20px] p-4 text-left transition hover:border-[#cbd5e1] ${
              segment === s.segment ? 'ring-2 ring-[#141517]' : ''
            }`}
          >
            <div className="flex items-center justify-between">
              <span className={`rounded-full border px-2 py-0.5 text-xs font-medium ${SEGMENT_BADGE[s.segment] || ''}`}>
                {s.segment}
              </span>
              <span className="text-xs text-slate-500 tabular-nums">{(s.share * 100).toFixed(1)}%</span>
            </div>
            <div className="mt-2 text-2xl font-semibold text-slate-900 tabular-nums">{s.count.toLocaleString()}</div>
            <div className="mt-1 flex justify-between text-xs text-slate-500 tabular-nums">
              <span>Risk: {(s.avg_churn_prob * 100).toFixed(2)}%</span>
              <span>Uplift: {(s.avg_retention_uplift * 100 >= 0 ? '+' : '')}{(s.avg_retention_uplift * 100).toFixed(2)} pp</span>
            </div>
          </button>
        ))}
      </div>

      {/* Filters + Data Table */}
      <SectionCard
        title="Customer-Level Predictions & CATE Estimates"
        subtitle={`Showing ${customers.items.length} of ${customers.total.toLocaleString()} matching records`}
      >
        <div className="mb-4 flex flex-wrap items-center gap-3">
          <div className="relative flex-1 min-w-[200px]">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && (setPage(1), load())}
              placeholder="Search customer ID (e.g. 1042) and press Enter..."
              className="w-full rounded-xl border border-[#e5e7eb] bg-white py-2 pl-9 pr-3 text-sm focus:border-[#141517] focus:outline-none"
            />
          </div>
          <select
            value={segment}
            onChange={(e) => { setSegment(e.target.value); setPage(1); }}
            className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm"
          >
            <option value="All">All Segments</option>
            <option value="Persuadables">Persuadables</option>
            <option value="Sure Things">Sure Things</option>
            <option value="Lost Causes">Lost Causes</option>
            <option value="Sleeping Dogs">Sleeping Dogs</option>
          </select>
          <select
            value={riskTier}
            onChange={(e) => { setRiskTier(e.target.value); setPage(1); }}
            className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm"
          >
            <option value="All">All Risk Tiers</option>
            <option value="High">High Risk</option>
            <option value="Medium">Medium Risk</option>
            <option value="Low">Low Risk</option>
          </select>
          <select
            value={split}
            onChange={(e) => { setSplit(e.target.value); setPage(1); }}
            className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm"
          >
            <option value="all">All Splits</option>
            <option value="test">Untouched Test (20%)</option>
            <option value="val">Validation (20%)</option>
            <option value="train">Train (60%)</option>
          </select>
          <select
            value={sortBy}
            onChange={(e) => { setSortBy(e.target.value); setPage(1); }}
            className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm"
          >
            <option value="retention_uplift">Sort: Retention Uplift</option>
            <option value="churn_probability">Sort: Churn Risk</option>
            <option value="responsiveness_score">Sort: Responsiveness</option>
            <option value="customer_index">Sort: Customer ID</option>
          </select>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-medium uppercase tracking-wider text-slate-500">
                <th className="py-2.5 pr-4">Customer</th>
                <th className="py-2.5 pr-4">Split</th>
                <th className="py-2.5 pr-4">Segment</th>
                <th className="py-2.5 pr-4">Risk Tier</th>
                <th className="py-2.5 pr-4 text-right">Churn Prob</th>
                <th className="py-2.5 pr-4 text-right">Retention Uplift (CATE)</th>
                <th className="py-2.5 pr-4 text-right">95% CI</th>
                <th className="py-2.5 pr-4 text-right">Resp. Score</th>
                <th className="py-2.5 text-right">Profile</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {customers.items.map((c: any) => (
                <tr key={c.customer_index} className="hover:bg-slate-50">
                  <td className="py-2.5 pr-4 font-mono text-xs font-semibold text-slate-800">#{c.customer_index}</td>
                  <td className="py-2.5 pr-4 text-xs uppercase text-slate-500">{c.split}</td>
                  <td className="py-2.5 pr-4">
                    <span className={`rounded-full border px-2 py-0.5 text-xs font-medium ${SEGMENT_BADGE[c.segment] || ''}`}>
                      {c.segment}
                    </span>
                  </td>
                  <td className="py-2.5 pr-4">
                    <span className={`rounded-full border px-2 py-0.5 text-xs font-medium ${RISK_BADGE[c.risk_tier] || ''}`}>
                      {c.risk_tier}
                    </span>
                  </td>
                  <td className="py-2.5 pr-4 text-right tabular-nums">{(c.churn_probability * 100).toFixed(2)}%</td>
                  <td className={`py-2.5 pr-4 text-right font-semibold tabular-nums ${c.retention_uplift >= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
                    {c.retention_uplift >= 0 ? '+' : ''}{(c.retention_uplift * 100).toFixed(2)} pp
                  </td>
                  <td className="py-2.5 pr-4 text-right font-mono text-xs text-slate-500 tabular-nums">
                    [{(c.ci_lower * 100).toFixed(2)}, {(c.ci_upper * 100).toFixed(2)}]
                  </td>
                  <td className="py-2.5 pr-4 text-right tabular-nums">{c.responsiveness_score.toFixed(1)}%</td>
                  <td className="py-2.5 text-right">
                    <Link
                      to={`/customers/${c.customer_index}`}
                      className="text-xs font-semibold text-[#2563eb] hover:text-[#1d4ed8]"
                    >
                      Inspect →
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="mt-4 flex items-center justify-between text-xs text-slate-600">
          <span>
            Page {customers.page} of {customers.total_pages}
          </span>
          <div className="flex gap-2">
            <button
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="rounded-lg border border-slate-200 px-3 py-1.5 font-medium disabled:opacity-40"
            >
              Previous
            </button>
            <button
              disabled={page >= customers.total_pages}
              onClick={() => setPage((p) => p + 1)}
              className="rounded-lg border border-slate-200 px-3 py-1.5 font-medium disabled:opacity-40"
            >
              Next
            </button>
          </div>
        </div>
      </SectionCard>
    </div>
  );
};
