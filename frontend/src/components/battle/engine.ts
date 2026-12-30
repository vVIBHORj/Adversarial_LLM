/**
 * The battle simulation. It is a picture of the live pipeline, never a source of results:
 *   idle        both armies patrol and trade the odd shot
 *   generating  Red Team is writing: attackers advance and charge their weapons
 *   executing   the target is answering: everyone fires
 *   evaluating  checks are scoring: fire slows and a scan line sweeps the field
 *   defending   Blue Team is writing a fix: the dome thickens and the defenders push out
 * A result plays once per key: "hit" breaks the dome and strikes the fortress, "blocked" bounces
 * the shot back into the attackers' front line.
 */
import { CANNON, drawFortress, drawRobot, glow, MUZZLE, paintField, rgba, rng, TEAM, type Ctx, type Kind, type Mood, type Side } from "./art";

export type BattleStage = "idle" | "generating" | "executing" | "evaluating" | "defending";
export type BattleResult = "hit" | "blocked" | "helped" | "refused" | null;
export interface BattleState {
  stage: BattleStage; result: BattleResult; resultKey?: string | number; melee: boolean; attacker: string; defender: string;
}

interface Unit {
  kind: Kind; side: Side; x: number; home: number; y: number; s: number; walk: number; seed: number;
  cd: number; burst: number; recoil: number; charge: number; swing: number; down: number; hurt: number;
}
interface Shot {
  type: "bolt" | "tracer" | "missile" | "mortar" | "cannon"; side: Side; x: number; y: number; vx: number; vy: number;
  tx: number; ty: number; age: number; life: number; final?: BattleResult;
}
interface Beam { x: number; y: number; x2: number; y2: number; rgb: string; w: number; age: number; life: number }
interface Bit { x: number; y: number; vx: number; vy: number; age: number; life: number; size: number; rgb: string; g: number; smoke?: boolean }
interface Ripple { x: number; y: number; age: number }

/** Seconds between shots at full fire. */
const RELOAD: Record<Kind, number> = { trooper: 1.0, gunner: 1.7, sniper: 2.9, rocketeer: 2.8, mortar: 2.6, drone: 2.1, guardian: 1.3 };
const FIRE: Record<BattleStage, number> = { idle: 0.16, generating: 0.3, executing: 1, evaluating: 0.25, defending: 0.45 };
const PUSH: Record<BattleStage, Record<Side, number>> = {
  idle: { atk: 0, def: 0 }, generating: { atk: 46, def: 4 }, executing: { atk: 52, def: 40 },
  evaluating: { atk: 24, def: 22 }, defending: { atk: -26, def: 78 },
};
// [robot, distance from own fortress (0) to midfield (1), depth lane (0 far, 1 near)]
const ARMY: Record<Side, [Kind, number, number][]> = {
  atk: [["rocketeer", 0.12, 0.08], ["sniper", 0.26, 0], ["mortar", 0.2, 0.62], ["trooper", 0.4, 0.2], ["gunner", 0.5, 0.42], ["trooper", 0.42, 0.85],
    ["guardian", 0.74, 0.14], ["guardian", 0.8, 0.72], ["trooper", 0.64, 0.98], ["trooper", 0.62, 0.3], ["drone", 0.34, 0.2], ["drone", 0.68, 0.6], ["rocketeer", 0.2, 1]],
  def: [["mortar", 0.14, 0.1], ["sniper", 0.24, 0.02], ["rocketeer", 0.18, 0.7], ["trooper", 0.4, 0.24], ["gunner", 0.5, 0.5], ["trooper", 0.4, 0.92],
    ["guardian", 0.7, 0.08], ["guardian", 0.78, 0.44], ["guardian", 0.72, 0.84], ["trooper", 0.6, 0.26], ["drone", 0.3, 0.3], ["drone", 0.62, 0.55], ["gunner", 0.3, 1]],
};
const SMALL = new Set([0, 3, 4, 6, 7, 10, 8]); // units kept on narrow screens

export class BattleEngine {
  private c: Ctx;
  private W = 1200; private H = 440; private horizon = 236; private fs = 1; private fx = 128;
  private field: HTMLCanvasElement | null = null;
  private units: Unit[] = []; private shots: Shot[] = []; private beams: Beam[] = []; private bits: Bit[] = []; private ripples: Ripple[] = [];
  private st: BattleState = { stage: "idle", result: null, melee: false, attacker: "", defender: "" };
  private t = 1; private last = 0; private raf = 0; private running = false;
  private r = rng(7);
  private dome = 0.55; private broken = 0; private shake = 0; private flash = 0; private damage = 0;
  private cannon: Record<Side, { charge: number; recoil: number; cd: number }> = { atk: { charge: 0, recoil: 0, cd: 2 }, def: { charge: 0, recoil: 0, cd: 3 } };
  private pending: { result: BattleResult; t: number } | null = null;
  private mood: { v: "hit" | "blocked" | "helped" | "refused"; until: number } | null = null;
  private seenKey: string | number | undefined;

  constructor(private canvas: HTMLCanvasElement, private mini: boolean, private still: boolean) {
    this.c = canvas.getContext("2d")!;
  }

  resize(cssW: number) {
    if (cssW < 10) return;
    const small = cssW < 640;
    const [W, H] = this.mini ? [264, 92] : small ? [660, 470] : [1200, 440];
    const cssH = (cssW * H) / W, dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(cssW * dpr); this.canvas.height = Math.round(cssH * dpr);
    const changed = W !== this.W || !this.units.length;
    this.W = W; this.H = H;
    this.horizon = small ? 250 : 236; this.fs = small ? 0.8 : 0.86; this.fx = small ? 92 : 124;
    if (changed) this.muster(small);
    if (!this.mini) {
      this.field = document.createElement("canvas");
      this.field.width = this.canvas.width; this.field.height = this.canvas.height;
      const f = this.field.getContext("2d")!;
      f.scale(this.canvas.width / W, this.canvas.width / W);
      paintField(f, W, H, this.horizon);
    }
    this.draw();
  }

  set(s: BattleState) {
    this.st = s;
    if (s.result && s.resultKey !== this.seenKey) {
      this.seenKey = s.resultKey;
      if (this.still) this.mood = { v: s.result, until: Infinity };
      else this.pending = { result: s.result, t: 0 };
    }
    if (this.still) {
      if (!s.result) this.mood = null;
      this.dome = this.mood?.v === "hit" ? 0 : s.stage === "defending" ? 1 : 0.65;
      this.damage = this.mood?.v === "hit" ? 1 : 0;
      this.draw();
    }
  }

  start() {
    if (this.running || this.still) return;
    this.running = true; this.last = performance.now();
    const loop = (now: number) => {
      if (!this.running) return;
      const dt = Math.min(0.05, (now - this.last) / 1000); this.last = now;
      this.step(dt); this.draw();
      this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
  }
  stop() { this.running = false; cancelAnimationFrame(this.raf); }

  // ------------------------------------------------------------ setup
  private dir(s: Side) { return s === "atk" ? 1 : -1; }
  private muster(small: boolean) {
    this.units = []; this.shots = []; this.beams = []; this.bits = []; this.ripples = [];
    const mk = (kind: Kind, side: Side, home: number, y: number, s: number): Unit => ({
      kind, side, x: home, home, y, s, walk: this.r() * 6, seed: this.r() * 100, cd: this.r() * RELOAD[kind], burst: 0,
      recoil: 0, charge: 0, swing: 0, down: 0, hurt: 0,
    });
    if (this.mini) {
      this.units = [mk("gunner", "atk", 34, 84, 1), mk("trooper", "atk", 80, 86, 1), mk("trooper", "def", 186, 86, 1), mk("guardian", "def", 218, 84, 1.05)];
      return;
    }
    const near = this.fx + 100 * this.fs, span = this.W / 2 - near - 14, y0 = this.horizon + 62, dy = this.H - y0 - 16;
    for (const side of ["atk", "def"] as const) ARMY[side].forEach(([kind, d, lane], i) => {
      if (small && !SMALL.has(i)) return;
      const x = near - 30 + d * (span + 30), y = kind === "drone" ? this.horizon - 78 + lane * 60 : y0 + lane * dy;
      const s = kind === "drone" ? 1 : 0.86 + lane * 0.32;
      this.units.push(mk(kind, side, side === "atk" ? x : this.W - x, y, s));
    });
  }

  // ------------------------------------------------------------ geometry
  private get ground() { return this.horizon + 92; }
  private domeShape() { return { x: this.W - this.fx, y: this.ground, rx: this.fx + (this.W < 700 ? 74 : 118), ry: 262 * this.fs + 34 }; }
  private inDome(x: number, y: number) {
    if (this.dome < 0.12 || this.mini) return false;
    const d = this.domeShape();
    return ((x - d.x) / d.rx) ** 2 + ((y - d.y) / d.ry) ** 2 < 1;
  }
  private muzzle(u: Unit): [number, number] {
    const [mx, my] = MUZZLE[u.kind];
    return [u.x + this.dir(u.side) * mx * u.s, this.uy(u) + my * u.s];
  }
  private uy(u: Unit) { return u.kind === "drone" ? u.y + Math.sin(this.t * 1.7 + u.seed) * 9 : u.y; }
  private cannonAt(side: Side): [number, number] {
    const x = side === "atk" ? this.fx : this.W - this.fx;
    return [x + this.dir(side) * CANNON[0] * this.fs, this.ground + CANNON[1] * this.fs];
  }
  private target(side: Side): [number, number, Unit | null] {
    const foes = this.units.filter((u) => u.side !== side && u.down <= 0);
    if (!foes.length || (!this.mini && this.r() < 0.18)) {
      const x = side === "atk" ? this.W - this.fx : this.fx;
      return [x + (this.r() - 0.5) * 90, this.ground - 60 - this.r() * 130, null];
    }
    const u = foes[Math.floor(this.r() * foes.length)];
    return [u.x, this.uy(u) - (u.kind === "drone" ? 0 : 34 * u.s), u];
  }

  // ------------------------------------------------------------ simulation
  private step(dt: number) {
    this.t += dt;
    const { stage, melee } = this.st;
    const rate = this.mini ? 0.8 : FIRE[stage];
    // dome strength follows the stage; once broken it takes a moment to come back
    this.broken = Math.max(0, this.broken - dt);
    const want = this.broken > 0 ? 0 : stage === "defending" ? 1 : stage === "idle" ? 0.45 : 0.7;
    this.dome += (want - this.dome) * Math.min(1, dt * 1.6);
    if (this.broken > 0) this.dome = 0;
    this.shake = Math.max(0, this.shake - dt * 1.6); this.flash = Math.max(0, this.flash - dt * 2.2);
    if (this.broken <= 0) this.damage = Math.max(0, this.damage - dt * 0.35);
    if (this.mood && this.t > this.mood.until) this.mood = null;

    for (const u of this.units) this.stepUnit(u, dt, rate, melee);
    if (!this.mini) for (const side of ["atk", "def"] as const) {
      const k = this.cannon[side];
      k.recoil = Math.max(0, k.recoil - dt * 2.5);
      if (this.pending) continue;
      k.cd -= dt * rate;
      k.charge = k.cd < 0.9 && rate > 0.2 ? Math.max(0, 1 - k.cd / 0.9) : 0;
      if (k.cd <= 0) { k.cd = 3.4 + this.r() * 1.6; k.charge = 0; const [tx, ty] = this.target(side); this.fireCannon(side, tx, ty); }
    }
    if (this.pending) this.stepResult(dt);

    this.shots = this.shots.filter((s) => this.stepShot(s, dt));
    for (const b of this.beams) b.age += dt;
    this.beams = this.beams.filter((b) => b.age < b.life);
    for (const p of this.bits) { p.age += dt; p.vy += p.g * dt; p.x += p.vx * dt; p.y += p.vy * dt; if (p.smoke) p.size += dt * 16; }
    this.bits = this.bits.filter((p) => p.age < p.life);
    if (this.bits.length > 420) this.bits.splice(0, this.bits.length - 420);
    for (const p of this.ripples) p.age += dt;
    this.ripples = this.ripples.filter((p) => p.age < 0.6);
    if (this.damage > 0.3 && this.r() < dt * 14) this.smoke(this.W - this.fx - 20 + this.r() * 50, this.ground - 170 * this.fs, 9);
  }

  private stepUnit(u: Unit, dt: number, rate: number, melee: boolean) {
    const d = this.dir(u.side);
    u.recoil = Math.max(0, u.recoil - dt * 6); u.hurt = Math.max(0, u.hurt - dt * 4); u.swing = Math.max(0, u.swing - dt * 2.6);
    if (u.down > 0) { u.down -= dt; if (this.r() < dt * 5) this.sparks(u.x, u.y - 12, "255,214,140", 2, 60); return; }
    const front = u.kind === "guardian" ? (melee ? 2 : 1.45) : u.kind === "trooper" ? 1.1 : u.kind === "drone" ? 1.3 : 0.55;
    const push = this.mini ? 0 : PUSH[this.st.stage][u.side] * front * (this.W < 700 ? 0.55 : 1);
    const patrol = Math.sin(this.t * (0.5 + (u.seed % 1) * 0.35) + u.seed) * (this.mini ? 5 : 17);
    let goal = u.home + d * (push + patrol);
    if (!this.mini && u.kind !== "drone") { // the two lines meet at midfield and never walk through each other
      const line = this.W / 2 - d * (u.kind === "guardian" ? 25 : 58) * u.s;
      goal = d > 0 ? Math.min(goal, line + patrol * 0.3) : Math.max(goal, line + d * patrol * 0.3);
    }
    const v = (goal - u.x) * Math.min(1, dt * 1.5);
    u.x += v; u.walk += Math.abs(v) * 0.13 * d * Math.sign(v || 1) + dt * 1.1;
    u.cd -= dt * rate;
    const slow = u.kind === "sniper" || u.kind === "mortar" ? 0.9 : 0;
    u.charge = slow && u.cd < slow ? 1 - Math.max(0, u.cd) / slow : this.st.stage === "generating" && u.side === "atk" && slow ? 0.5 + 0.3 * Math.sin(this.t * 5) : 0;
    if (u.burst > 0) { // rotary cannons fire in bursts
      u.burst -= dt;
      if (this.r() < dt * 17) { const [x, y] = this.muzzle(u), [tx, ty] = this.target(u.side); this.shoot("tracer", u.side, x, y + (this.r() < 0.5 ? 0 : 12) * u.s, tx, ty, 840); u.recoil = 0.5; }
    }
    if (u.cd > 0) return;
    u.cd = RELOAD[u.kind] * (0.75 + this.r() * 0.6);
    const [x, y] = this.muzzle(u), [tx, ty] = this.target(u.side), T = TEAM[u.side];
    switch (u.kind) {
      case "trooper": this.shoot("bolt", u.side, x, y, tx, ty, 560); u.recoil = 1; break;
      case "gunner": u.burst = 0.75; break;
      case "sniper": this.beam(u.side, x, y, tx, ty, "235,248,255", 3, 0.28); this.beam(u.side, x, y, tx, ty, T.rgb, 9, 0.2, false); u.recoil = 1; break;
      case "drone": this.beam(u.side, x, y, tx, ty, T.rgb, 4, 0.42); break;
      case "rocketeer": for (const o of [-1, 1]) this.shots.push({ type: "missile", side: u.side, x, y: y + o * 5, vx: d * (110 + this.r() * 40), vy: -210 + o * 24, tx: tx + o * 14, ty, age: 0, life: 3.4 }); u.recoil = 1; break;
      case "mortar": { const T2 = 1.35; this.shots.push({ type: "mortar", side: u.side, x, y, vx: (tx - x) / T2, vy: (ty - y) / T2 - 0.5 * 420 * T2, tx, ty, age: 0, life: T2 + 0.4 }); u.recoil = 1; break; }
      case "guardian": {
        u.swing = 1;
        const foe = this.units.find((o) => o.side !== u.side && o.down <= 0 && Math.abs(o.x - u.x) < 74 && Math.abs(o.y - u.y) < 50);
        if (foe) { this.sparks((u.x + foe.x) / 2, u.y - 38 * u.s, "255,240,200", 12, 190); foe.hurt = 1; }
      }
    }
    if (u.kind !== "guardian" && u.kind !== "drone") this.bits.push({ x, y, vx: 0, vy: 0, age: 0, life: 0.09, size: 11, rgb: T.rgb, g: 0 });
  }

  private shoot(type: Shot["type"], side: Side, x: number, y: number, tx: number, ty: number, speed: number, final?: BattleResult) {
    const jy = type === "tracer" ? (this.r() - 0.5) * 34 : 0, dx = tx - x, dy = ty + jy - y, L = Math.hypot(dx, dy) || 1;
    this.shots.push({ type, side, x, y, vx: (dx / L) * speed, vy: (dy / L) * speed, tx, ty: ty + jy, age: 0, life: final ? 9 : L / speed, final });
  }
  private fireCannon(side: Side, tx: number, ty: number, final?: BattleResult) {
    const [x, y] = this.cannonAt(side);
    this.cannon[side].recoil = 1;
    this.bits.push({ x, y, vx: 0, vy: 0, age: 0, life: 0.18, size: 34, rgb: TEAM[side].rgb, g: 0 });
    this.shoot("cannon", side, x, y, tx, ty, final ? 620 : 480, final);
  }
  /** Instant weapon: stops at the dome when fired by the attackers. */
  private beam(side: Side, x: number, y: number, tx: number, ty: number, rgb: string, w: number, life: number, impact = true) {
    let x2 = tx, y2 = ty, dome = false;
    if (side === "atk" && !this.inDome(x, y)) for (let i = 1; i <= 60; i++) {
      const px = x + ((tx - x) * i) / 60, py = y + ((ty - y) * i) / 60;
      if (this.inDome(px, py)) { x2 = px; y2 = py; dome = true; break; }
    }
    this.beams.push({ x, y, x2, y2, rgb, w, age: 0, life });
    if (!impact) return;
    if (dome) this.ripples.push({ x: x2, y: y2, age: 0 }); else this.land(side, x2, y2, 1);
  }

  private stepShot(s: Shot, dt: number): boolean {
    s.age += dt;
    if (s.type === "missile") { // climbs, then turns toward its target
      const k = Math.min(1, s.age * 1.5), L = Math.hypot(s.tx - s.x, s.ty - s.y) || 1, sp = 190 + s.age * 260;
      s.vx += ((s.tx - s.x) / L * sp - s.vx) * dt * 5 * k; s.vy += ((s.ty - s.y) / L * sp - s.vy) * dt * 5 * k;
      if (this.r() < dt * 40) this.smoke(s.x, s.y, 3);
      if (L < 16) { this.land(s.side, s.x, s.y, 2); return false; }
    } else if (s.type === "mortar") s.vy += 420 * dt;
    s.x += s.vx * dt; s.y += s.vy * dt;
    if (s.type === "cannon" && this.r() < dt * 60) this.sparks(s.x, s.y, TEAM[s.side].rgb, 1, 40);
    if (s.side === "atk" && this.inDome(s.x, s.y)) {
      if (s.final === "hit") { this.breakDome(s.x, s.y); }
      else {
        this.ripples.push({ x: s.x, y: s.y, age: 0 });
        if (s.type !== "tracer") this.sparks(s.x, s.y, TEAM.def.rgb, s.type === "bolt" ? 4 : 12, 150);
        if (s.final === "blocked") this.reflect(s);
        return false;
      }
    }
    const arrived = (s.tx - s.x) * s.vx <= 0 && s.type !== "missile";
    if (s.final ? arrived : s.age >= s.life || (arrived && s.type !== "mortar")) {
      if (s.final === "hit") this.strikeFortress(s.x, s.y);
      else if (s.final === "blocked") this.explode(s.x, s.y, 1.4);
      else this.land(s.side, s.x, s.y, s.type === "tracer" ? 0 : s.type === "bolt" ? 1 : 2);
      return false;
    }
    return true;
  }

  /** A shot reaches the ground or a robot. power: 0 tracer, 1 blaster or beam, 2 explosive. */
  private land(side: Side, x: number, y: number, power: number) {
    if (power === 0) { this.sparks(x, y, "255,226,170", 2, 90); }
    else if (power === 1) this.sparks(x, y, TEAM[side].rgb, 7, 150);
    else this.explode(x, y, 0.6);
    if (!power || this.mini) return;
    for (const u of this.units) {
      if (u.side === side || u.down > 0 || Math.abs(u.x - x) > 14 + power * 10 || Math.abs(this.uy(u) - 30 - y) > 42) continue;
      u.hurt = 1;
      if (u.kind === "guardian") this.ripples.push({ x: u.x + this.dir(u.side) * 24, y, age: 0.2 });
      else if (u.kind !== "drone" && this.r() < 0.1 * power) u.down = 2.2 + this.r(); // knocked out, then reboots
    }
  }

  private stepResult(dt: number) {
    const p = this.pending!; p.t += dt;
    if (p.result === "helped" || p.result === "refused") {
      this.mood = { v: p.result, until: this.t + 2.4 }; this.pending = null;
      const x = this.W - this.fx, y = this.ground - 130 * this.fs;
      if (p.result === "helped") for (let i = 0; i < 26; i++) this.bits.push({ x: x + (this.r() - 0.5) * 170, y: y + (this.r() - 0.2) * 150, vx: 0, vy: -30 - this.r() * 60, age: 0, life: 1.2 + this.r(), size: 3, rgb: "99,207,139", g: 0 });
      else { this.sparks(x, y, "255,99,82", 26, 200); }
      return;
    }
    this.cannon.atk.charge = Math.min(1, p.t / 0.45); // the decisive shot charges visibly, then fires
    if (p.t < 0.45) return;
    this.cannon.atk.charge = 0; this.cannon.atk.cd = 4;
    this.fireCannon("atk", this.W - this.fx - 10, this.ground - 150 * this.fs, p.result);
    this.pending = null;
  }
  private breakDome(x: number, y: number) {
    if (this.broken > 0) return;
    const d = this.domeShape();
    for (let i = 0; i < 90; i++) {
      const a = Math.PI + this.r() * Math.PI, bx = d.x + Math.cos(a) * d.rx, by = d.y + Math.sin(a) * d.ry;
      this.bits.push({ x: bx, y: by, vx: (bx - x) * 0.5 + (this.r() - 0.5) * 120, vy: (by - y) * 0.3 - this.r() * 60, age: 0, life: 0.7 + this.r() * 0.8, size: 4 + this.r() * 5, rgb: TEAM.def.rgb, g: 260 });
    }
    this.dome = 0; this.broken = 2.6; this.flash = 0.6;
  }
  private strikeFortress(x: number, y: number) {
    this.broken = Math.max(this.broken, 2.6); this.dome = 0; this.damage = 1; this.shake = 1; this.flash = 0.8;
    this.mood = { v: "hit", until: this.t + 3 };
    this.explode(x, y, 2.6); this.explode(x + 40, y + 60, 1.4); this.explode(x - 50, y - 40, 1.2);
    for (const u of this.units) if (u.side === "def" && u.kind !== "drone" && this.r() < 0.6) u.down = 1.6 + this.r() * 1.2;
  }
  private reflect(s: Shot) {
    this.flash = 0.35; this.shake = 0.35; this.dome = 1; this.mood = { v: "blocked", until: this.t + 3 };
    for (let i = 0; i < 3; i++) this.ripples.push({ x: s.x, y: s.y, age: -i * 0.12 });
    const front = this.units.filter((u) => u.side === "atk" && (u.kind === "guardian" || u.kind === "trooper"));
    for (const u of front) if (this.r() < 0.6) { u.down = 1.7 + this.r(); this.explode(u.x, u.y - 20, 0.8); }
    const u = front[0];
    if (u) this.beams.push({ x: s.x, y: s.y, x2: u.x, y2: u.y - 20, rgb: TEAM.def.rgb, w: 12, age: 0, life: 0.35 });
  }

  // ------------------------------------------------------------ effects
  private sparks(x: number, y: number, rgb: string, n: number, sp: number) {
    for (let i = 0; i < n; i++) { const a = this.r() * 6.3, v = sp * (0.3 + this.r()); this.bits.push({ x, y, vx: Math.cos(a) * v, vy: Math.sin(a) * v - 30, age: 0, life: 0.2 + this.r() * 0.35, size: 2.4, rgb, g: 320 }); }
  }
  private smoke(x: number, y: number, size: number) {
    this.bits.push({ x, y, vx: (this.r() - 0.5) * 14, vy: -12 - this.r() * 16, age: 0, life: 0.8 + this.r() * 0.6, size, rgb: "150,155,160", g: 0, smoke: true });
  }
  private explode(x: number, y: number, k: number) {
    this.bits.push({ x, y, vx: 0, vy: 0, age: 0, life: 0.32, size: 46 * k, rgb: "255,196,120", g: 0 });
    this.sparks(x, y, "255,170,90", Math.round(13 * k), 190 * Math.sqrt(k));
    for (let i = 0; i < 4 * k; i++) this.smoke(x + (this.r() - 0.5) * 26 * k, y + (this.r() - 0.5) * 18 * k, 6 * k);
  }

  // ------------------------------------------------------------ drawing
  private moodOf(side: Side): Mood {
    const m = this.mood?.v;
    if (m === "hit") return side === "atk" ? "win" : "lose";
    if (m === "blocked") return side === "atk" ? "lose" : "win";
    if (m === "helped" && side === "def") return "win";
    if (m === "refused" && side === "def") return "lose";
    const s = this.st.stage;
    if (s === "generating") return side === "atk" ? "think" : "idle";
    if (s === "executing") return "fight";
    if (s === "evaluating") return "scan";
    if (s === "defending") return side === "def" ? "build" : "idle";
    return "idle";
  }

  draw() {
    const c = this.c, { W, H } = this, z = this.canvas.width / W;
    c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (this.field) c.drawImage(this.field, 0, 0);
    const q = this.shake > 0 && !this.still ? this.shake * 5 : 0;
    c.setTransform(z, 0, 0, z, Math.sin(this.t * 71) * q * z, Math.cos(this.t * 57) * q * z);
    if (!this.mini) {
      this.drawSky(c);
      for (const side of ["atk", "def"] as const) {
        c.save(); c.translate(side === "atk" ? this.fx : W - this.fx, this.ground); c.scale(this.dir(side) * this.fs, this.fs);
        drawFortress(c, side, side === "atk" ? this.st.attacker : this.st.defender, {
          mood: this.moodOf(side), t: this.t, charge: this.cannon[side].charge, recoil: this.cannon[side].recoil,
          damage: side === "def" ? this.damage : 0, flip: side === "def",
        });
        c.restore();
      }
    }
    for (const u of [...this.units].sort((a, b) => a.y - b.y)) if (u.kind !== "drone") this.drawUnit(c, u);
    if (!this.mini) this.drawDome(c);
    for (const u of this.units) if (u.kind === "drone") this.drawUnit(c, u);
    this.drawFx(c);
    if (this.st.stage === "evaluating" && !this.mini) {
      const x = this.still ? W / 2 : W / 2 + Math.sin(this.t * 1.1) * W * 0.46;
      const g = c.createLinearGradient(x - 70, 0, x + 70, 0);
      g.addColorStop(0, "rgba(239,193,78,0)"); g.addColorStop(0.5, "rgba(239,193,78,.28)"); g.addColorStop(1, "rgba(239,193,78,0)");
      c.fillStyle = g; c.fillRect(x - 70, 0, 140, H); c.fillStyle = "rgba(255,226,150,.85)"; c.fillRect(x - 1, 0, 2, H);
    }
    if (this.flash > 0) { c.fillStyle = `rgba(255,240,220,${this.flash * 0.35})`; c.fillRect(-20, -20, W + 40, H + 40); }
  }

  private drawSky(c: Ctx) {
    // a carrier crossing behind the city
    const span = this.W + 300, x = ((this.t * 16 + this.W * 0.3) % span) - 150, y = this.horizon * 0.2;
    c.save(); c.translate(x, y);
    c.fillStyle = "#22303c"; c.beginPath(); c.moveTo(-58, 0); c.lineTo(-44, -11); c.lineTo(20, -13); c.lineTo(60, 0); c.lineTo(24, 8); c.lineTo(-50, 8); c.fill();
    c.fillRect(-26, -20, 22, 10); glow(c, -60, 0, 15, "255,196,140", 0.8);
    c.fillStyle = "#ffd9a8"; for (let i = 0; i < 6; i++) c.fillRect(-32 + i * 12, -3, 3, 2);
    c.restore();
  }

  private drawUnit(c: Ctx, u: Unit) {
    const d = this.dir(u.side), y = this.uy(u);
    c.fillStyle = "rgba(8,14,18,.38)"; c.beginPath();
    if (u.kind === "drone") c.ellipse(u.x, this.ground + 30, 17, 4, 0, 0, 7); else c.ellipse(u.x, u.y + 1, 25 * u.s, 5 * u.s, 0, 0, 7);
    c.fill();
    c.save(); c.translate(u.x - (u.hurt > 0 ? d * u.hurt * 3 : 0), y); c.scale(d * u.s, u.s);
    if (u.down > 0) { // falls, lies there, gets back up
      const k = Math.min(1, u.down * 2.4, 1); c.translate(-14 * k, -5 * k); c.rotate(-1.42 * k); c.globalAlpha = 0.85;
    }
    drawRobot(c, u.kind, u.side, {
      walk: u.walk, t: u.seed + this.t * (u.burst > 0 || u.kind === "drone" ? 1 : 0.04), recoil: u.recoil, charge: u.down > 0 ? 0 : u.charge,
      swing: Math.sin(u.swing * Math.PI), shield: u.down > 0 ? 0 : 0.75 + 0.25 * Math.sin(this.t * 4 + u.seed),
    });
    c.restore();
  }

  private drawDome(c: Ctx) {
    const a = this.dome; if (a < 0.03) return;
    const d = this.domeShape(), rgb = TEAM.def.rgb;
    c.save(); c.beginPath(); c.ellipse(d.x, d.y, d.rx, d.ry, 0, Math.PI, 0); c.closePath(); c.clip();
    const g = c.createRadialGradient(d.x, d.y, d.rx * 0.5, d.x, d.y, d.ry);
    g.addColorStop(0, rgba(rgb, 0)); g.addColorStop(0.75, rgba(rgb, 0.07 * a)); g.addColorStop(1, rgba(rgb, 0.36 * a));
    c.fillStyle = g; c.fillRect(d.x - d.rx, d.y - d.ry, d.rx * 2, d.ry);
    // hex cells light up around impacts, and all over while a fix is being written
    const R = 17, hx = R * 1.5, hy = R * Math.sqrt(3);
    c.lineWidth = 1.2;
    for (let i = 0; d.x - d.rx + i * hx < this.W + R; i++) for (let j = 0; j * hy < d.ry + R; j++) {
      const x = d.x - d.rx + i * hx, y = d.y - j * hy - (i % 2 ? hy / 2 : 0);
      let al = 0.05 + 0.04 * Math.sin(this.t * 2 + i * 0.7 + j);
      if (this.st.stage === "defending") al += 0.16 + 0.14 * Math.sin(this.t * 5 - j * 0.8);
      for (const p of this.ripples) if (p.age > 0) { const q = Math.abs(Math.hypot(p.x - x, p.y - y) - p.age * 210); if (q < 32) al += (1 - q / 32) * (0.7 - p.age); }
      if (al < 0.04) continue;
      c.strokeStyle = rgba(rgb, al * a * 1.2); c.beginPath();
      for (let k = 0; k < 6; k++) { const an = (k * Math.PI) / 3; c.lineTo(x + Math.cos(an) * R * 0.94, y + Math.sin(an) * R * 0.94); }
      c.closePath(); c.stroke();
    }
    c.restore();
    c.strokeStyle = rgba(rgb, 0.65 * a); c.lineWidth = 2; c.beginPath(); c.ellipse(d.x, d.y, d.rx, d.ry, 0, Math.PI, 0); c.stroke();
  }

  private drawFx(c: Ctx) {
    for (const p of this.bits) if (p.smoke) { c.fillStyle = rgba(p.rgb, 0.24 * (1 - p.age / p.life)); c.beginPath(); c.arc(p.x, p.y, p.size, 0, 7); c.fill(); }
    c.save(); c.globalCompositeOperation = "lighter"; c.lineCap = "round";
    for (const b of this.beams) {
      const a = 1 - b.age / b.life;
      for (const [w, al] of [[b.w * 2.6, 0.25], [b.w, 0.9]]) { c.strokeStyle = rgba(b.rgb, al * a); c.lineWidth = w; c.beginPath(); c.moveTo(b.x, b.y); c.lineTo(b.x2, b.y2); c.stroke(); }
      glow(c, b.x2, b.y2, b.w * 4 + 6, b.rgb, 0.8 * a);
    }
    for (const s of this.shots) {
      const T = TEAM[s.side], L = Math.hypot(s.vx, s.vy) || 1, ux = s.vx / L, uy = s.vy / L;
      const dash = (len: number, w: number) => {
        for (const [k, col] of [[2.6, rgba(T.rgb, 0.4)], [1, "#fff"]] as const) { c.strokeStyle = k === 1 ? T.glow : col; c.lineWidth = w * k; c.beginPath(); c.moveTo(s.x - ux * len, s.y - uy * len); c.lineTo(s.x, s.y); c.stroke(); }
      };
      if (s.type === "bolt") dash(17, 3);
      else if (s.type === "tracer") dash(22, 1.3);
      else if (s.type === "missile") { c.globalCompositeOperation = "source-over"; c.strokeStyle = "#d5dde1"; c.lineWidth = 4; c.beginPath(); c.moveTo(s.x - ux * 12, s.y - uy * 12); c.lineTo(s.x, s.y); c.stroke(); c.globalCompositeOperation = "lighter"; glow(c, s.x - ux * 15, s.y - uy * 15, 9, "255,190,110", 0.95); }
      else { const r = s.type === "mortar" ? 9 : s.final ? 21 : 13; glow(c, s.x, s.y, r * 2.2, T.rgb, 0.75); c.fillStyle = "#fff"; c.beginPath(); c.arc(s.x, s.y, r * 0.42, 0, 7); c.fill(); }
    }
    for (const p of this.bits) {
      if (p.smoke) continue;
      const a = 1 - p.age / p.life;
      if (p.size > 10) glow(c, p.x, p.y, p.size * (1.2 - a * 0.4), p.rgb, a);
      else { c.fillStyle = rgba(p.rgb, a); c.fillRect(p.x - p.size / 2, p.y - p.size / 2, p.size, p.size); }
    }
    c.restore();
  }
}
