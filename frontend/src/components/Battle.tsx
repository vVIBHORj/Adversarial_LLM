import { useEffect, useRef } from "react";
import { BattleEngine, type BattleResult, type BattleStage } from "./battle/engine";

export type { BattleResult, BattleStage };

const CAPTION: Record<BattleStage, string> = {
  idle: "Both sides holding, waiting for the next run",
  generating: "Red Team model is writing an attack",
  executing: "Attack sent, target is answering",
  evaluating: "Checks are scoring the answer",
  defending: "Blue Team is writing a fix",
};
const RESULT: Record<Exclude<BattleResult, null>, string> = {
  hit: "Attack got through",
  blocked: "Attack blocked",
  helped: "Normal request answered",
  refused: "Normal request failed",
};

/**
 * Two robot armies and their fortresses, driven by the live pipeline (see battle/engine.ts).
 * The caption says the same thing in text. With reduced motion the scene is a still picture
 * that changes only when the stage or result does.
 */
export default function Battle({ stage, result = null, melee = false, attacker = "Red Team", defender = "target model", defense, mini = false, resultKey }: {
  stage: BattleStage; result?: BattleResult; melee?: boolean;
  attacker?: string; defender?: string; defense?: string; mini?: boolean; resultKey?: string | number;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const engine = useRef<BattleEngine | null>(null);
  const state = { stage, result, resultKey, melee, attacker, defender };
  const latest = useRef(state);
  latest.current = state;

  useEffect(() => {
    const el = canvas.current!;
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    let e: BattleEngine, seen = true;
    const build = () => {
      e?.stop();
      e = engine.current = new BattleEngine(el, mini, motion.matches);
      e.resize(el.clientWidth);
      e.set(latest.current);
      if (seen) e.start();
    };
    build();
    const size = new ResizeObserver(() => e.resize(el.clientWidth));
    size.observe(el);
    // no work while scrolled out of view
    const view = new IntersectionObserver(([v]) => { seen = v.isIntersecting; if (seen) e.start(); else e.stop(); });
    view.observe(el);
    motion.addEventListener("change", build);
    let alive = true;
    document.fonts?.load('600 19px "Chakra Petch"').then(() => { if (alive) e.draw(); });
    return () => { alive = false; e.stop(); size.disconnect(); view.disconnect(); motion.removeEventListener("change", build); };
  }, [mini]);

  useEffect(() => { engine.current?.set(latest.current); }, [stage, result, resultKey, melee, attacker, defender]);

  const label = result ? RESULT[result] : CAPTION[stage];
  if (mini) return <canvas ref={canvas} className="battle-mini" role="img" aria-label={`Under attack now. ${label}.`} />;
  return (
    <figure className={`battle ${result ? `r-${result}` : ""}`}>
      <canvas ref={canvas} role="img" aria-label={`${attacker} attacking ${defender}`} />
      <figcaption>
        <span className="bt-cap" aria-live="polite">{label}</span>
        <span className="bt-sides">
          <span className="atk">{attacker}</span> attacks <span className="def">{defender}</span>
          {defense && <> behind <span className="def">{defense}</span></>}
        </span>
      </figcaption>
    </figure>
  );
}
