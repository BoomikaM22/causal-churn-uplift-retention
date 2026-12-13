import React, { useState } from 'react';
import { NavLink } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Calculator,
  FileDown,
  FlaskConical,
  GitBranch,
  LayoutDashboard,
  Menu,
  ShieldAlert,
  Target,
  TrendingUp,
  Users,
  X,
} from 'lucide-react';

const NAV_ITEMS = [
  { to: '/', label: 'Executive Dashboard', icon: LayoutDashboard },
  { to: '/customers', label: 'Customer Analytics', icon: Users },
  { to: '/churn', label: 'Churn Prediction', icon: ShieldAlert },
  { to: '/causal', label: 'Causal Impact Analysis', icon: GitBranch },
  { to: '/uplift', label: 'Uplift Analysis', icon: TrendingUp },
  { to: '/retention', label: 'Retention Optimization', icon: Target },
  { to: '/simulator', label: 'Business Simulator', icon: Calculator },
  { to: '/models', label: 'Model Laboratory', icon: FlaskConical },
  { to: '/explainability', label: 'Explainable AI', icon: BrainCircuit },
  { to: '/monitoring', label: 'Model Monitoring', icon: Activity },
  { to: '/reports', label: 'Reports & Exports', icon: FileDown },
];

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [open, setOpen] = useState(false);

  const sidebarContent = (
    <div className="glass-card flex h-full flex-col rounded-[24px] p-3.5">
      <div className="flex items-center justify-between border-b border-[#e2e8f0] px-2 pb-3.5">
        <NavLink to="/" className="flex items-center gap-2.5" onClick={() => setOpen(false)}>
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#2563eb] text-white shadow-sm">
            <BarChart3 className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-[#0f172a]">CausalRetain</div>
            <div className="text-[11px] text-[#64748b]">Orange Belgium Uplift Lab</div>
          </div>
        </NavLink>
        <button
          onClick={() => setOpen(false)}
          className="rounded-full p-1 text-[#475569] hover:bg-white lg:hidden"
          aria-label="Close navigation"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="mt-3 flex-1 space-y-1 overflow-y-auto pr-0.5">
        {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            onClick={() => setOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded-full px-3.5 py-2.5 text-[13px] font-medium transition-all ${
                isActive
                  ? 'bg-[#2563eb] text-white shadow-sm shadow-[#2563eb]/25'
                  : 'text-[#334155] hover:bg-white/90 hover:text-[#2563eb]'
              }`
            }
          >
            <Icon className="h-4 w-4 shrink-0" />
            <span className="truncate">{label}</span>
          </NavLink>
        ))}
      </nav>

      <div className="mt-3 rounded-2xl border border-[#e2e8f0] bg-[#f4f7ff] px-3.5 py-2.5 text-[11px] text-[#475569]">
        <div className="font-semibold text-[#0f172a]">CausalForestDML + Uplift</div>
        <div className="mt-0.5">n = 11,896 · 178 Features · CC BY-NC-ND</div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen gap-4 p-3 text-[#0f172a] sm:p-5">
      {/* Desktop Clear Labeled Glass Sidebar */}
      <aside className="hidden w-64 shrink-0 lg:block">
        <div className="sticky top-5 h-[calc(100vh-2.5rem)]">{sidebarContent}</div>
      </aside>

      {/* Mobile Drawer */}
      {open && (
        <div className="fixed inset-0 z-50 flex p-3 lg:hidden">
          <div className="w-72 shrink-0">{sidebarContent}</div>
          <div className="flex-1 bg-slate-950/30 backdrop-blur-xs" onClick={() => setOpen(false)} />
        </div>
      )}

      {/* Main Column */}
      <div className="flex min-w-0 flex-1 flex-col gap-5">
        {/* Top Floating Glass Header */}
        <header className="sticky top-3 z-30 flex items-center justify-between gap-3 rounded-full border border-white/90 bg-white/80 px-4 py-2.5 shadow-sm backdrop-blur-md">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setOpen(true)}
              className="flex h-9 w-9 items-center justify-center rounded-full bg-[#eff6ff] text-[#2563eb] lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <div className="text-sm font-semibold text-[#0f172a]">
                Customer Churn Prediction &amp; Causal Retention Optimization
              </div>
              <div className="hidden text-[11px] text-[#64748b] sm:block">
                Heterogeneous Treatment Effect Estimation (CausalForestDML) vs. Conventional Churn Risk
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <div className="hidden items-center gap-2 rounded-full bg-[#eff6ff] py-1 pl-1.5 pr-3 sm:flex">
              <div className="flex h-6 w-6 items-center justify-center rounded-full bg-[#2563eb] text-[10px] font-bold text-white">
                OB
              </div>
              <span className="text-xs font-medium text-[#1e293b]">Orange Belgium</span>
            </div>
            <span className="rounded-full border border-[#bfdbfe] bg-[#e8f0fe] px-2.5 py-1 text-xs font-medium text-[#1d4ed8]">
              Causal Engine Active
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 pb-2">{children}</main>

        {/* Glassmorphism Footer */}
        <footer className="glass-card mx-auto flex w-full max-w-7xl flex-col justify-between gap-3 rounded-[24px] px-5 py-4 text-xs text-[#64748b] sm:flex-row sm:items-center">
          <div>
            <div className="font-semibold text-[#0f172a]">
              CausalRetain AI · Customer Churn Prediction &amp; Causal Retention Optimization
            </div>
            <div className="mt-0.5 text-[11px]">
              Orange Belgium Uplift Benchmark (n = 11,896 · CC BY-NC-ND 4.0) · Business ROI figures are configurable simulations.
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs font-medium text-[#334155]">
            <NavLink to="/causal" className="hover:text-[#2563eb]">
              Causal Impact
            </NavLink>
            <NavLink to="/uplift" className="hover:text-[#2563eb]">
              Uplift Analysis
            </NavLink>
            <NavLink to="/models" className="hover:text-[#2563eb]">
              Model Lab
            </NavLink>
            <NavLink to="/reports" className="hover:text-[#2563eb]">
              Reports
            </NavLink>
          </div>
        </footer>
      </div>
    </div>
  );
};
