import { render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import { KpiCard, ErrorState } from '../components/ui';
import { Layout } from '../components/Layout';
import { Reports } from '../pages/Reports';
import { api } from '../api/client';

describe('UI Components & Navigation', () => {
  it('renders KPI card with formatted metric', () => {
    render(<KpiCard title="Causal Forest ATE" value="+0.280 pp" subtitle="Test cohort" accent="indigo" />);
    expect(screen.getByText('Causal Forest ATE')).toBeInTheDocument();
    expect(screen.getByText('+0.280 pp')).toBeInTheDocument();
  });

  it('renders error state with retry callback', () => {
    const onRetry = vi.fn();
    render(<ErrorState message="Backend offline" onRetry={onRetry} />);
    expect(screen.getByText('Backend offline')).toBeInTheDocument();
    screen.getByText('Retry').click();
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it('renders all 11 enterprise sidebar navigation items', () => {
    render(
      <MemoryRouter>
        <Layout>
          <div>Content</div>
        </Layout>
      </MemoryRouter>
    );
    [
      'Executive Dashboard',
      'Customer Analytics',
      'Churn Prediction',
      'Causal Impact Analysis',
      'Uplift Analysis',
      'Retention Optimization',
      'Business Simulator',
      'Model Laboratory',
      'Explainable AI',
      'Model Monitoring',
      'Reports & Exports',
    ].forEach((label) => {
      expect(screen.getAllByText(label).length).toBeGreaterThan(0);
    });
    expect(screen.getByText(/Orange Belgium Uplift Benchmark/i)).toBeInTheDocument();
  });

  it('renders Reports export links and dataset provenance', async () => {
    vi.spyOn(api, 'getDatasetSummary').mockResolvedValueOnce({
      validation_report: {
        row_count: 11896,
        missing_total: 0,
        duplicate_rows: 0,
        constant_columns: ['PC160', 'FACTOR3'],
      },
    });
    render(
      <MemoryRouter>
        <Reports />
      </MemoryRouter>
    );
    expect(screen.getByText('Executive & Research PDF Report')).toBeInTheDocument();
    expect(screen.getByText('Customer Predictions & CATE Export (CSV)')).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText(/11,896 records/)).toBeInTheDocument();
    });
  });
});
