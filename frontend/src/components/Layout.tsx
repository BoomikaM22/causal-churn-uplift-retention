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
  Search,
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

const TOP_NAV = [
  { to: '/', label: 'Home' },
  { to: '/customers', label: 'Customers' },
  { to: '/causal', label: 'Causal' },
  { to: '/uplift', label: 'Uplift' },
  { to: '/retention', label: 'Retention' },
  { to: '/models', label: 'Models' },
  { to: '/reports', label: 'Reports' },
];

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [open, setOpen] = useState(false);

  const sidebarContent = (
    <div className="zentra-card flex h-full flex-col rounded-[20px] p-3.5">
      <div className="flex items-center justify-between border-b border-[#eceef1] px-2 pb-3.5">
        <NavLink to="/" className="flex items-center gap-2.5" onClick={() => setOpen(false)}>
          <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-gradient-to-br from-[#f59e0b] to-[#ea580c] text-white shadow-xs">
            <BarChart3 className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-[#111315]">causalretain</div>
            <div className="text-[11px] text-[#6b7280]">Orange Belgium Uplift</div>
          </div>
        </NavLink>
        <button
          onClick={() => setOpen(false)}
          className="rounded-lg p-1 text-[#6b7280] hover:bg-slate-100 lg:hidden"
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
              `flex items-center gap-3 rounded-xl px-3 py-2.5 text-[13px] font-medium transition-all ${
                isActive
                  ? 'bg-[#141517] text-white shadow-xs'
                  : 'text-[#4b5563] hover:bg-[#f3f4f6] hover:text-[#111315]'
              }`
            }
          >
            <Icon className="h-4 w-4 shrink-0" />
            <span className="truncate">{label}</span>
          </NavLink>
        ))}
      </nav>

      <div className="mt-3 rounded-2xl border border-[#eceef1] bg-[#fafafa] px-3.5 py-2.5 text-[11px] text-[#6b7280]">
        <div className="font-semibold text-[#111315]">CausalForestDML + Uplift</div>
        <div className="mt-0.5">n = 11,896 · 178 Features</div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen gap-4 bg-[#f3f4f6] p-3 text-[#111315] sm:p-5">
      {/* Desktop Clear Labeled Zentra Sidebar */}
      <aside className="hidden w-60 shrink-0 lg:block">
        <div className="sticky top-5 h-[calc(100vh-2.5rem)]">{sidebarContent}</div>
      </aside>

      {/* Mobile Drawer */}
      {open && (
        <div className="fixed inset-0 z-50 flex p-3 lg:hidden">
          <div className="w-72 shrink-0">{sidebarContent}</div>
          <div className="flex-1 bg-black/30 backdrop-blur-xs" onClick={() => setOpen(false)} />
        </div>
      )}

      {/* Main Workspace */}
      <div className="flex min-w-0 flex-1 flex-col gap-5">
        {/* Zentra Top Bar */}
        <header className="zentra-card sticky top-3 z-30 flex items-center justify-between gap-3 rounded-[18px] px-4 py-2.5">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setOpen(true)}
              className="flex h-9 w-9 items-center justify-center rounded-xl border border-[#e5e7eb] bg-white text-[#111315] lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>

            <nav className="hidden items-center gap-1 md:flex">
              {TOP_NAV.map(({ to, label }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={to === '/'}
                  className={({ isActive }) =>
                    `rounded-xl px-3 py-1.5 text-xs font-medium transition-all ${
                      isActive
                        ? 'bg-[#141517] text-white'
                        : 'text-[#6b7280] hover:bg-[#f3f4f6] hover:text-[#111315]'
                    }`
                  }
                >
                  {label}
                </NavLink>
              ))}
            </nav>
          </div>

          <div className="flex items-center gap-2">
            <NavLink
              to="/customers"
              title="Search Customers"
              className="flex h-8 w-8 items-center justify-center rounded-full border border-[#e5e7eb] bg-[#fafafa] text-[#4b5563] hover:bg-white hover:text-[#111315]"
            >
              <Search className="h-3.5 w-3.5" />
            </NavLink>
            <NavLink
              to="/monitoring"
              title="Model Monitoring"
              className="flex h-8 w-8 items-center justify-center rounded-full border border-[#e5e7eb] bg-[#fafafa] text-[#4b5563] hover:bg-white hover:text-[#111315]"
            >
              <Activity className="h-3.5 w-3.5" />
            </NavLink>
            <div className="flex items-center gap-2 rounded-full border border-[#e5e7eb] bg-[#fafafa] py-1 pl-1 pr-2.5">
              <div className="flex h-6 w-6 items-center justify-center rounded-full bg-[#141517] text-[10px] font-bold text-white">
                OB
              </div>
              <span className="hidden text-xs font-medium text-[#111315] sm:inline">Orange Belgium</span>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 pb-2">{children}</main>

        {/* Zentra Footer */}
        <footer className="zentra-card mx-auto flex w-full max-w-7xl flex-col justify-between gap-3 rounded-[20px] px-5 py-4 text-xs text-[#6b7280] sm:flex-row sm:items-center">
          <div>
            <div className="font-semibold text-[#111315]">
              CausalRetain AI · Customer Churn Prediction &amp; Causal Retention Optimization
            </div>
            <div className="mt-0.5 text-[11px]">
              Orange Belgium Uplift Benchmark (n = 11,896 · CC BY-NC-ND 4.0) · Business ROI figures are configurable simulations.
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs font-medium text-[#374151]">
            <NavLink to="/causal" className="hover:text-[#111315]">
              Causal Impact
            </NavLink>
            <NavLink to="/uplift" className="hover:text-[#111315]">
              Uplift Analysis
            </NavLink>
            <NavLink to="/models" className="hover:text-[#111315]">
              Model Lab
            </NavLink>
            <NavLink to="/reports" className="hover:text-[#111315]">
              Reports
            </NavLink>
          </div>
        </footer>
      </div>
    </div>
  );
};
