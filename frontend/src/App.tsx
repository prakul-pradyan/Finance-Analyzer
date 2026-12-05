import { lazy, Suspense, type ReactNode } from "react";
import { BrowserRouter, Link, NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { AuthProvider, useAuth } from "./auth";
import { LoginPage } from "./pages/LoginPage";
import { DashboardPage } from "./pages/DashboardPage";
import { SecurityPage } from "./pages/SecurityPage";
import { Button } from "./components/Button";

// The analysis page pulls in the charting library, so it is loaded on demand.
const UploadPage = lazy(() => import("./pages/UploadPage").then((m) => ({ default: m.UploadPage })));

function Icon({ d }: { d: string }) {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d={d} />
    </svg>
  );
}

const ICONS = {
  uploads: "M4 4h16v4H4zM4 12h16v8H4zM9 16h6",
  logout: "M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9",
  security: "M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z",
};

function Sidebar() {
  const { user, logout } = useAuth();
  const { pathname } = useLocation();
  if (!user) return null;
  // Analyses covers the home page and every analysis page.
  const onAnalyses = pathname === "/" || pathname.startsWith("/uploads");
  const initial = user.email.charAt(0).toUpperCase();
  return (
    <aside className="sidebar">
      <div className="brand">
        <span className="brand-mark" aria-hidden>F</span>
        <div>
          <div className="brand-name">Finance Analyzer</div>
          <div className="brand-sub">Spending analysis</div>
        </div>
      </div>

      <nav className="nav" aria-label="Main">
        <Link to="/" className={`nav-link${onAnalyses ? " active" : ""}`} aria-current={onAnalyses ? "page" : undefined}>
          <Icon d={ICONS.uploads} /> Analyses
        </Link>
        <NavLink to="/security" className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}>
          <Icon d={ICONS.security} /> Security
        </NavLink>
      </nav>

      <div className="sidebar-foot">
        <div className="user-chip">
          <span className="avatar">{initial}</span>
          <div className="user-meta">
            <div className="user-email" title={user.email}>{user.email}</div>
            <div className="hint">{user.role === "admin" ? "Administrator" : "Member"}</div>
          </div>
        </div>
        <Button variant="secondary" className="btn-block" onClick={() => logout()}>
          <Icon d={ICONS.logout} /> Sign out
        </Button>
      </div>
    </aside>
  );
}

function Shell({ children }: { children: ReactNode }) {
  return (
    <div className="app-shell">
      <Sidebar />
      <main className="content">
        <div className="content-inner">{children}</div>
      </main>
    </div>
  );
}

function AppRoutes() {
  const { user, loading } = useAuth();
  if (loading) {
    return (
      <div className="boot">
        <div className="spinner" aria-hidden />
      </div>
    );
  }
  if (!user) {
    return (
      <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route path="*" element={<Navigate to="/login" replace />} />
      </Routes>
    );
  }
  return (
    <Shell>
      <Suspense fallback={<div className="boot"><div className="spinner" aria-hidden /></div>}>
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/uploads/:id" element={<UploadPage />} />
          <Route path="/security" element={<SecurityPage />} />
          <Route path="/login" element={<Navigate to="/" replace />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </Shell>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </AuthProvider>
  );
}
