import { BrowserRouter, Route, Routes } from "react-router-dom";
import { AgentDashboard } from "./pages/AgentDashboard";
import { Demo } from "./pages/Demo";
import { Home } from "./pages/Home";
import { NotFound } from "./pages/NotFound";
import { Phase2 } from "./pages/Phase2";

// No login. Locally the whole app runs; the website build (VITE_SITE, served at /propensity/) is only the Payment
// Propensity page, next to the agent dashboard at the site root (see app/README.md).
export const SITE = import.meta.env.VITE_SITE === "1";

export function App() {
  if (SITE) {
    return (
      <BrowserRouter basename={import.meta.env.BASE_URL}>
        <Routes><Route path="demo" element={<Demo />} /><Route path="*" element={<Phase2 />} /></Routes>
      </BrowserRouter>
    );
  }
  return (
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <Routes>
        <Route index element={<Home />} />
        <Route path="calls" element={<AgentDashboard />} />
        <Route path="phase2" element={<Phase2 />} />
        <Route path="phase2/demo" element={<Demo />} />
        <Route path="*" element={<NotFound />} />
      </Routes>
    </BrowserRouter>
  );
}
