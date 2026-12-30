import { useEffect, useState } from "react";
import { api } from "./api";
import { useLoad } from "./components/ui";
import Datasets from "./pages/Datasets";
import DefenseLab from "./pages/DefenseLab";
import Live from "./pages/Live";
import ExperimentView from "./pages/ExperimentView";
import Overview from "./pages/Overview";
import Reports from "./pages/Reports";
import RunInspector from "./pages/RunInspector";
import Runner from "./pages/Runner";

function useHash() {
  const [hash, setHash] = useState(window.location.hash || "#/");
  useEffect(() => {
    const on = () => setHash(window.location.hash || "#/");
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return hash.replace(/^#/, "");
}

const NAV = [
  ["/", "Scoreboard"],
  ["/live", "Live battle"],
  ["/runner", "Experiments"],
  ["/defense", "Defense Lab"],
  ["/datasets", "Datasets"],
  ["/reports", "Reports"],
] as const;

export default function App() {
  const path = useHash();
  const ollama = useLoad(() => api.ollama(), [], 15000);
  const [, section, id] = path.split("/");

  let page: React.ReactNode;
  if (section === "experiments" && id) page = <ExperimentView id={id} />;
  else if (section === "runs" && id) page = <RunInspector id={id} />;
  else if (section === "live") page = <Live experimentId={id} />;
  else if (section === "datasets") page = <Datasets />;
  else if (section === "runner") page = <Runner />;
  else if (section === "defense") page = <DefenseLab />;
  else if (section === "reports") page = <Reports />;
  else page = <Overview />;

  const active = (href: string) =>
    href === "/" ? path === "/" : path.startsWith(href) || (href === "/runner" && section === "experiments");

  const o = ollama.data;
  return (
    <div className="shell">
      <aside className="rail">
        <div className="brand">
          <div className="mark">ADV<span>/</span>LAB</div>
          <div className="sub">Local LLM security bench</div>
        </div>
        <nav className="nav">
          {NAV.map(([href, label]) => (
            <a key={href} href={`#${href}`} className={active(href) ? "active" : ""} aria-current={active(href) ? "page" : undefined}>
              {label}
            </a>
          ))}
        </nav>
        <div className="status">
          <div>
            <span className={`dot ${o?.available ? "on" : o || ollama.error ? "off" : ""}`} />
            Ollama {o?.available ? `v${o.version ?? "?"}` : o || ollama.error ? "offline" : "checking…"}
          </div>
          <div className="mono" style={{ marginTop: 4 }}>{o?.base_url ?? "localhost:11434"}</div>
          <div style={{ marginTop: 4 }}>{o?.models?.length ?? 0} local models · cloud fallback off</div>
        </div>
      </aside>
      <main className="main">{page}</main>
    </div>
  );
}
