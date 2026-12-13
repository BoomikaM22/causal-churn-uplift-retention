import React from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { BusinessSimulator } from './pages/BusinessSimulator';
import { CausalImpact } from './pages/CausalImpact';
import { ChurnPrediction } from './pages/ChurnPrediction';
import { CustomerAnalytics } from './pages/CustomerAnalytics';
import { CustomerProfile } from './pages/CustomerProfile';
import { ExecutiveDashboard } from './pages/ExecutiveDashboard';
import { ExplainableAI } from './pages/ExplainableAI';
import { ModelLaboratory } from './pages/ModelLaboratory';
import { ModelMonitoring } from './pages/ModelMonitoring';
import { Reports } from './pages/Reports';
import { RetentionOptimization } from './pages/RetentionOptimization';
import { UpliftAnalysis } from './pages/UpliftAnalysis';

export const App: React.FC = () => (
  <BrowserRouter>
    <Layout>
      <Routes>
        <Route path="/" element={<ExecutiveDashboard />} />
        <Route path="/customers" element={<CustomerAnalytics />} />
        <Route path="/customers/:id" element={<CustomerProfile />} />
        <Route path="/churn" element={<ChurnPrediction />} />
        <Route path="/causal" element={<CausalImpact />} />
        <Route path="/uplift" element={<UpliftAnalysis />} />
        <Route path="/retention" element={<RetentionOptimization />} />
        <Route path="/simulator" element={<BusinessSimulator />} />
        <Route path="/models" element={<ModelLaboratory />} />
        <Route path="/explainability" element={<ExplainableAI />} />
        <Route path="/monitoring" element={<ModelMonitoring />} />
        <Route path="/reports" element={<Reports />} />
      </Routes>
    </Layout>
  </BrowserRouter>
);

export default App;
