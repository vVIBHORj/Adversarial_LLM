/**
 * Two stickman armies that mirror the live pipeline. They never stand still: legs march, bodies
 * bob, banners wave and the front lines skirmish at every stage. The stage sets the intensity.
 *   idle        marching in place, slow skirmish
 *   generating  Red Team archers draw, the attackers' front line presses forward
 *   executing   full battle: arrow volleys both ways, front lines clash in the middle
 *   evaluating  the clash slows, a question mark hangs over the field
 *   result      "hit": the defenders' front line falls; "blocked": the attackers' front line is thrown back
 * The caption says the same thing in text; under reduced motion everyone holds still.
 */
export type BattleStage = "idle" | "generating" | "executing" | "evaluating";
export type BattleResult = "hit" | "blocked" | "helped" | "refused" | null;

const CAPTION: Record<BattleStage, string> = {
  idle: "Armies waiting for the next run",
  generating: "Red Team model is writing an attack",
  executing: "Attack sent, target is answering",
  evaluating: "Checks are scoring the answer",
};
const RESULT: Record<Exclude<BattleResult, null>, string> = {
  hit: "Attack got through",
  blocked: "Attack blocked",
  helped: "Normal request answered",
  refused: "Normal request failed",
};

type Role = "archer" | "sword" | "front";
interface Soldier { x: number; y: number; s: number; role: Role; i: number }

const W = 720;
// screen positions for the attacking army; the defenders are the mirror image
const ROWS: { role: Role; n: number; x0: number; gap: number; y: number; s: number }[] = [
  { role: "archer", n: 5, x0: 34, gap: 29, y: 150, s: 0.82 },
  { role: "sword", n: 5, x0: 62, gap: 31, y: 178, s: 0.92 },
  { role: "front", n: 4, x0: 138, gap: 35, y: 206, s: 1 },
];
const MINI_ROWS: typeof ROWS = [
  { role: "archer", n: 2, x0: 230, gap: 34, y: 186, s: 1 },
  { role: "front", n: 2, x0: 270, gap: 34, y: 206, s: 1.1 },
];

function soldiers(rows: typeof ROWS): Soldier[] {
  const out: Soldier[] = [];
  let i = 0;
  for (const r of rows) for (let k = 0; k < r.n; k++) out.push({ x: r.x0 + k * r.gap, y: r.y, s: r.s, role: r.role, i: i++ });
  return out;
}
// deterministic spread of animation offsets so the army never moves in lockstep
const delay = (i: number, period: number) => `${-(((i * 37) % 100) / 100) * period}s`;

function Stick({ role, side, i }: { role: Role; side: "atk" | "def"; i: number }) {
  return (
    <g className={`sm sm-${role}`} style={{ animationDelay: delay(i, 2.4) }}>
      <g className="sm-body" style={{ animationDelay: delay(i + 3, 0.62) }}>
        <circle cx="0" cy="-27" r="5.6" />
        <line x1="0" y1="-21.5" x2="0" y2="-9" />
        <g className="sm-legs" style={{ animationDelay: delay(i, 0.62) }}>
          <line className="leg a" x1="0" y1="-9" x2="-4.5" y2="0" />
          <line className="leg b" x1="0" y1="-9" x2="4.5" y2="0" />
        </g>
        {role === "archer" ? (
          <>
            <path className="bow" d="M8 -29 Q14 -19 8 -9" />
            <line x1="0" y1="-18" x2="8" y2="-19" />
            <g className="sm-draw" style={{ animationDelay: delay(i, 1.6) }}><line x1="0" y1="-18" x2="4" y2="-19" /></g>
          </>
        ) : (
          <>
            <line x1="0" y1="-18" x2="-4" y2="-12" />
            <g className="sm-arm" style={{ animationDelay: delay(i, 0.9) }}>
              <line x1="0" y1="-18" x2="6" y2="-15" />
              <line className="blade" x1="6" y1="-15" x2="13" y2="-27" />
            </g>
            {role === "front" && side === "def" && <path className="shield" d="M6 -25 Q12 -24 12 -16 Q12 -9 6 -7 Z" />}
          </>
        )}
      </g>
    </g>
  );
}

function Army({ side, rows }: { side: "atk" | "def"; rows: typeof ROWS }) {
  return (
    <g className={`army ${side}`}>
      {soldiers(rows).map((s) => (
        <g key={s.i} className={`row-${s.role}`} transform={`translate(${side === "atk" ? s.x : W - s.x} ${s.y}) scale(${side === "atk" ? s.s : -s.s} ${s.s})`}>
          <Stick role={s.role} side={side} i={s.i + (side === "def" ? 11 : 0)} />
        </g>
      ))}
    </g>
  );
}

function Volley({ side, n }: { side: "atk" | "def"; n: number }) {
  const arrows = Array.from({ length: n }, (_, k) => k);
  return (
    <g className={`volley ${side}`} transform={side === "def" ? `translate(${W} 0) scale(-1 1)` : undefined}>
      {arrows.map((k) => (
        <g key={k} transform={`translate(${40 + k * 26} 124)`}>
          <g className="ar-x" style={{ animationDelay: delay(k * 3 + (side === "def" ? 7 : 0), 1.7), ["--dx" as any]: `${470 + (k % 3) * 34}px` }}>
            <g className="ar-y" style={{ animationDelay: delay(k * 3 + (side === "def" ? 7 : 0), 1.7) }}>
              <g className="ar-r" style={{ animationDelay: delay(k * 3 + (side === "def" ? 7 : 0), 1.7) }}>
                <line x1="-9" y1="0" x2="6" y2="0" />
                <path d="M6 -2.6 L11 0 L6 2.6 Z" />
              </g>
            </g>
          </g>
        </g>
      ))}
    </g>
  );
}

function Banner({ side, name }: { side: "atk" | "def"; name: string }) {
  const label = name.length > 18 ? `${name.slice(0, 17)}…` : name;
  const w = 16 + label.length * 7.3;
  const x = side === "atk" ? 14 : W - 14;
  return (
    <g className={`banner ${side}`} transform={`translate(${x} 0)`}>
      <line x1="0" y1="40" x2="0" y2="150" />
      <g className="flag" transform={side === "def" ? "scale(-1 1)" : undefined}>
        <path d={`M0 42 H${w} l-8 11 l8 11 H0 Z`} />
      </g>
      <text x={side === "atk" ? 9 : -9} y="58" textAnchor={side === "atk" ? "start" : "end"}>{label}</text>
    </g>
  );
}

export default function Battle({ stage, result, mode = "bow", attacker, defender, mini = false, resultKey }: {
  stage: BattleStage; result?: BattleResult; mode?: "bow" | "sword";
  attacker?: string; defender?: string; mini?: boolean; resultKey?: string | number;
}) {
  const label = result ? RESULT[result] : CAPTION[stage];
  const cls = `battle ${mini ? "mini" : ""} s-${stage} m-${mode} ${result ? `r-${result}` : ""}`;
  const rows = mini ? MINI_ROWS : ROWS;
  const aria = `${label}. ${attacker ?? "Red Team"} versus ${defender ?? "target model"}.`;
  return (
    <figure className={cls} aria-live={mini ? undefined : "polite"}>
      <svg viewBox={mini ? "200 150 320 66" : `0 30 ${W} 198`} role="img" aria-label={aria}>
        {!mini && (
          <>
            <line className="ground" x1="0" y1="213" x2={W} y2="213" />
            <Banner side="atk" name={attacker ?? "Red Team"} />
            <Banner side="def" name={defender ?? "target model"} />
          </>
        )}
        <Army side="atk" rows={rows} />
        <Army side="def" rows={rows} />
        {!mini && mode === "bow" && (
          <>
            <Volley side="atk" n={6} />
            <Volley side="def" n={3} />
          </>
        )}
        <g key={`fx-${resultKey}`} className="clash" transform="translate(360 186)">
          {[0, 45, 90, 135, 180, 225, 270, 315].map((a) => (
            <line key={a} x1="3" y1="0" x2="11" y2="0" transform={`rotate(${a})`} />
          ))}
        </g>
        {!mini && <text className="q" x="360" y="110" textAnchor="middle">?</text>}
      </svg>
      {!mini && (
        <figcaption>
          <span className="bt-cap">{label}</span>
          <span className="bt-sides">
            <span className="atk">{attacker ?? "Red Team"}</span>
            <span className="muted">vs</span>
            <span className="def">{defender ?? "target model"}</span>
          </span>
        </figcaption>
      )}
    </figure>
  );
}
