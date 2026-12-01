import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { LOGO } from "../api/client";
import { SITE } from "../App";

/** The team dashboard's header (logo, title, subtitle, chips on the right); the logo leads home. */
export function AppHeader({ title, sub, children }: { title: string; sub: string; children?: ReactNode }) {
  const brand = (<><img src={LOGO} alt="Salud Revenue Partners" onError={(e) => e.currentTarget.remove()} />
    <div><h1>{title}</h1><div className="sub">{sub}</div></div></>);
  return (
    <header>
      <div className="brand">
        {SITE ? <a href="/" title="Agent Dashboard">{brand}</a> : <Link to="/" title="Home">{brand}</Link>}
      </div>
      <span className="spacer" />
      {SITE ? <a className="navlink" href="/">Agent Dashboard</a> : <Link className="navlink" to="/">Home</Link>}
      {children}
    </header>
  );
}
