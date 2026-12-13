/** Typed REST client for FastAPI backend (/api/v1). */

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api/v1';

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options?.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const errBody = await res.json();
      msg = errBody.detail || errBody.error || msg;
    } catch {
      // ignore json parse failure
    }
    throw new ApiError(res.status, msg);
  }
  const contentType = res.headers.get('content-type') || '';
  if (!contentType.includes('application/json')) {
    throw new ApiError(res.status, 'Backend API returned non-JSON response. Verify VITE_API_BASE_URL and backend status.');
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => request<any>('/health'),
  getDatasetSummary: () => request<any>('/dataset/summary'),
  getDatasetEda: () => request<any>('/dataset/eda'),
  getCustomers: (params: Record<string, string | number | undefined>) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '' && v !== 'All') qs.set(k, String(v));
    });
    return request<any>(`/customers?${qs.toString()}`);
  },
  getSegmentsSummary: () => request<any>('/customers/segments/summary'),
  getCustomerProfile: (customerIndex: number) => request<any>(`/customers/${customerIndex}`),
  getModels: () => request<any>('/models'),
  triggerTrain: (payload: { cv_folds?: number; random_state?: number }) =>
    request<any>('/models/train', { method: 'POST', body: JSON.stringify(payload) }),
  activateModel: (modelName: string) => request<any>(`/models/${modelName}/activate`, { method: 'POST' }),
  predictCustomer: (payload: {
    customer_index?: number | null;
    features?: Record<string, unknown>;
    budget?: number;
    intervention_cost?: number;
    customer_ltv?: number;
  }) => request<any>('/predictions/churn', { method: 'POST', body: JSON.stringify(payload) }),
  getPredictionHistory: (limit = 25) => request<any>(`/predictions/history?limit=${limit}`),
  getCausalOverview: () => request<any>('/causal/overview'),
  getUpliftComparison: (split: 'test' | 'cv_oof' = 'test') => request<any>(`/uplift/comparison?split=${split}`),
  optimizeRetention: (payload: {
    budget: number;
    intervention_cost: number;
    customer_ltv: number;
    min_net_value?: number;
    max_customers?: number | null;
    split_filter?: string;
  }) => request<any>('/retention/optimize', { method: 'POST', body: JSON.stringify(payload) }),
  runSimulator: (payload: {
    budget: number;
    intervention_cost: number;
    customer_ltv: number;
    max_customers?: number | null;
    offer_name?: string;
    split_filter?: string;
  }) => request<any>('/simulator/run', { method: 'POST', body: JSON.stringify(payload) }),
  getGlobalExplainability: () => request<any>('/explainability/global'),
  getCustomerExplainability: (customerIndex: number) => request<any>(`/explainability/customer/${customerIndex}`),
  getMonitoringStatus: () => request<any>('/monitoring/status'),
  reportDownloadUrl: (type: 'predictions.csv' | 'recommendations.csv' | 'evaluation.json' | 'executive.pdf', query = '') =>
    `${API_BASE}/reports/${type}${query ? `?${query}` : ''}`,
};
