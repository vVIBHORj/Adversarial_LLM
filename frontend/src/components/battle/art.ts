/** Drawing code for the battle: robots, fortresses and the battlefield. No state lives here. */
export type Side = "atk" | "def";
export type Kind = "trooper" | "gunner" | "sniper" | "rocketeer" | "mortar" | "drone" | "guardian";
export type Mood = "idle" | "think" | "fight" | "scan" | "build" | "win" | "lose";

export interface Team { plate: string; dark: string; glow: string; rgb: string }
export const TEAM: Record<Side, Team> = {
  atk: { plate: "#d8683d", dark: "#6b3020", glow: "#ffb184", rgb: "255,138,85" },
  def: { plate: "#4a9fbd", dark: "#1f4c5e", glow: "#b5ecff", rgb: "108,199,230" },
};
const METAL = "#8d999f", METAL_D = "#4b565d", JOINT = "#2b343a", GUN = "#29323a";

export type Ctx = CanvasRenderingContext2D;
export const rgba = (rgb: string, a: number) => `rgba(${rgb},${Math.max(0, Math.min(1, a))})`;

export function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function poly(c: Ctx, pts: number[], fill?: string, stroke?: string, w = 1) {
  c.beginPath();
  c.moveTo(pts[0], pts[1]);
  for (let i = 2; i < pts.length; i += 2) c.lineTo(pts[i], pts[i + 1]);
  c.closePath();
  if (fill) { c.fillStyle = fill; c.fill(); }
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = w; c.stroke(); }
}
function line(c: Ctx, x1: number, y1: number, x2: number, y2: number, col: string, w: number) {
  c.strokeStyle = col; c.lineWidth = w; c.lineCap = "round";
  c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke();
}
function box(c: Ctx, x: number, y: number, w: number, h: number, fill: string, r = 2) {
  c.fillStyle = fill; c.beginPath(); c.roundRect(x, y, w, h, r); c.fill();
}
export function glow(c: Ctx, x: number, y: number, r: number, rgb: string, a: number) {
  const g = c.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, rgba(rgb, a)); g.addColorStop(1, rgba(rgb, 0));
  c.fillStyle = g; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill();
}

/** One two-part leg. `p` is the walk phase. */
function leg(c: Ctx, hx: number, hy: number, p: number, w: number, plate: string, stride = 9) {
  const fx = hx + Math.sin(p) * stride, fy = -Math.max(0, Math.cos(p)) * 6;
  const kx = (hx + fx) / 2 + 4, ky = (hy + fy) / 2 - 1;
  line(c, hx, hy, kx, ky, plate, w + 1.5);
  line(c, kx, ky, fx, fy - 3, METAL_D, w);
  c.fillStyle = JOINT; c.beginPath(); c.arc(kx, ky, w * 0.55, 0, 7); c.fill();
  box(c, fx - 4, fy - 4, 11, 4, METAL_D, 1.5);
}

export interface Pose {
  /** walk phase */ walk: number;
  /** seconds, for idle motion */ t: number;
  /** 0..1, gun kicks back */ recoil: number;
  /** 0..1, weapon charging */ charge: number;
  /** 0..1, blade swing */ swing: number;
  /** shield opacity 0..1 */ shield: number;
}

/** Muzzle position for each robot, facing right, feet at 0,0. */
export const MUZZLE: Record<Kind, [number, number]> = {
  trooper: [31, -35], gunner: [41, -36], sniper: [57, -45], rocketeer: [12, -50],
  mortar: [17, -46], drone: [6, 11], guardian: [22, -30],
};

/** Draws a robot facing right with its feet at the origin, about 60 units tall. */
export function drawRobot(c: Ctx, kind: Kind, side: Side, p: Pose) {
  const T = TEAM[side];
  const bob = Math.abs(Math.sin(p.walk)) * 1.6;
  const k = p.recoil * 5;
  c.lineJoin = "round";
  switch (kind) {
    case "trooper": { // blaster rifle
      leg(c, -3, -24, p.walk + Math.PI, 4, T.dark);
      leg(c, 3, -24, p.walk, 4, T.plate);
      c.translate(0, -bob);
      box(c, -13, -45, 7, 15, METAL_D); // power pack
      poly(c, [-8, -46, 9, -46, 11, -34, 6, -23, -6, -23, -9, -34], T.plate);
      poly(c, [-3, -42, 7, -42, 6, -34, -2, -34], T.dark);
      box(c, -5, -60, 13, 12, METAL, 3);
      box(c, 1, -56, 8, 4, T.glow, 1);
      line(c, -3, -60, -5, -67, METAL_D, 1.5);
      line(c, 0, -41, 9 - k, -35, METAL_D, 5);
      box(c, 4 - k, -39, 20, 6, GUN, 1.5); box(c, 23 - k, -37.5, 9, 3, METAL, 1);
      box(c, 9 - k, -42, 7, 3, T.glow, 1);
      box(c, -7, -47, 9, 8, T.plate, 2.5);
      break;
    }
    case "gunner": { // twin rotary cannons
      leg(c, -8, -25, p.walk + Math.PI, 7, T.dark, 7);
      leg(c, 6, -25, p.walk, 7, T.plate, 7);
      c.translate(0, -bob);
      poly(c, [-19, -58, 15, -58, 20, -42, 12, -24, -14, -24, -21, -42], T.plate);
      poly(c, [-10, -53, 11, -53, 14, -42, 7, -33, -7, -33, -13, -42], T.dark);
      glow(c, 1, -43, 9, T.rgb, 0.7); box(c, -2, -46, 6, 6, T.glow, 3);
      box(c, -6, -68, 15, 11, METAL, 2); box(c, 1, -64, 9, 3, T.glow, 1);
      box(c, -23, -62, 13, 14, T.plate, 3); box(c, 9, -62, 13, 14, T.plate, 3);
      for (const [oy, d] of [[-45, 0], [-33, 1.6]] as const) {
        box(c, 4 - k * d * 0.6, oy - 3, 16, 9, GUN, 2);
        const spin = p.t * 26 + d;
        for (let i = 0; i < 3; i++) line(c, 20 - k, oy + 1.5 + Math.sin(spin + i * 2.1) * 3, 39 - k, oy + 1.5 + Math.sin(spin + i * 2.1) * 3, i ? METAL : METAL_D, 1.8);
        box(c, 34 - k, oy - 2.5, 4, 8, METAL_D, 1);
      }
      break;
    }
    case "sniper": { // long rail rifle
      leg(c, -2, -31, p.walk + Math.PI, 3, T.dark);
      leg(c, 3, -31, p.walk, 3, T.plate);
      c.translate(0, -bob);
      poly(c, [-6, -53, 6, -53, 7, -42, 4, -30, -4, -30, -7, -42], T.plate);
      poly(c, [-7, -54, -16, -28, -8, -34, -4, -50], T.dark); // cloak plate
      poly(c, [-5, -57, 1, -68, 9, -61, 7, -56], METAL);
      c.fillStyle = T.glow; c.beginPath(); c.arc(4, -61, 2.6, 0, 7); c.fill();
      line(c, -1, -49, 10 - k, -45, METAL_D, 3.5);
      box(c, -4 - k, -48, 22, 5, GUN, 1);
      line(c, 18 - k, -47.5, 56 - k, -47.5, METAL, 1.6); line(c, 18 - k, -43.5, 56 - k, -43.5, METAL, 1.6);
      if (p.charge > 0) line(c, 18 - k, -45.5, 18 + 38 * p.charge - k, -45.5, rgba(T.rgb, 0.95), 2.2);
      box(c, 4 - k, -53, 10, 3.5, METAL_D, 1);
      break;
    }
    case "rocketeer": { // tracked missile carrier
      box(c, -27, -15, 54, 15, JOINT, 7);
      for (let i = 0; i < 5; i++) {
        c.fillStyle = METAL_D; c.beginPath(); c.arc(-20 + i * 10, -7, 4.6, 0, 7); c.fill();
        const a = p.walk * 1.3 + i;
        line(c, -20 + i * 10, -7, -20 + i * 10 + Math.cos(a) * 3.4, -7 + Math.sin(a) * 3.4, METAL, 1.3);
      }
      poly(c, [-24, -15, -19, -30, 17, -30, 25, -15], T.plate);
      poly(c, [2, -28, 15, -28, 20, -18, 2, -18], T.dark); box(c, 7, -25, 9, 4, T.glow, 1);
      c.save(); c.translate(-6 - k * 0.6, -32); c.rotate(-0.62);
      box(c, -14, -14, 32, 20, METAL_D, 3); box(c, -14, -14, 32, 5, T.plate, 2);
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) { box(c, 13 + j * 0.1, -7 + i * 7, 6, 5, GUN, 2); }
      poly(c, [18, -7, 24, -4.5, 18, -2], T.glow); poly(c, [18, 0, 24, 2.5, 18, 5], T.glow);
      c.restore();
      break;
    }
    case "mortar": { // four-legged plasma mortar
      for (const [hx, d, col] of [[-10, 0, T.dark], [10, 2, T.dark], [-14, 3.1, T.plate], [13, 5.1, T.plate]] as const) {
        const s = Math.sin(p.walk + d) * 5, out = hx < 0 ? -1 : 1, up = Math.max(0, Math.cos(p.walk + d)) * 4;
        line(c, hx, -22, hx + out * 13 + s * 0.5, -29, col, 4.5);
        line(c, hx + out * 13 + s * 0.5, -29, hx + out * 17 + s, -up, METAL_D, 3);
      }
      c.translate(0, -bob);
      poly(c, [-18, -22, -13, -34, 14, -34, 19, -22, 10, -15, -10, -15], T.plate);
      box(c, 7, -29, 9, 4, T.glow, 1);
      c.save(); c.translate(-2, -32); c.rotate(-0.95); c.translate(-k, 0);
      box(c, -4, -8, 26, 16, METAL_D, 4); box(c, 15, -9.5, 7, 19, T.plate, 2);
      c.restore();
      glow(c, 11, -48, 6 + 9 * p.charge, T.rgb, 0.25 + 0.6 * p.charge);
      break;
    }
    case "drone": { // flying beam drone; origin is its centre
      const f = 0.6 + 0.4 * Math.sin(p.t * 31);
      glow(c, -17, 7, 12, T.rgb, 0.5 * f); glow(c, 17, 7, 12, T.rgb, 0.5 * f);
      line(c, -17, 0, 17, 0, METAL_D, 4);
      box(c, -24, -4, 14, 8, METAL_D, 3); box(c, 10, -4, 14, 8, METAL_D, 3);
      box(c, -23, -6, 12, 3, T.plate, 1); box(c, 11, -6, 12, 3, T.plate, 1);
      poly(c, [-11, -4, -6, -11, 7, -11, 13, -2, 7, 7, -7, 7], T.plate);
      c.fillStyle = JOINT; c.beginPath(); c.arc(5, -2, 5.2, 0, 7); c.fill();
      c.fillStyle = T.glow; c.beginPath(); c.arc(6, -2, 2.7, 0, 7); c.fill();
      box(c, 3, 6, 6, 6, GUN, 1);
      break;
    }
    case "guardian": { // energy shield and plasma blade
      leg(c, -5, -25, p.walk + Math.PI, 5.5, T.dark, 8);
      leg(c, 4, -25, p.walk, 5.5, T.plate, 8);
      c.translate(0, -bob);
      const a = -1.15 + p.swing * 1.9; // blade arm
      c.save(); c.translate(-3, -45); c.rotate(a);
      line(c, 0, 0, 13, 0, METAL_D, 5); box(c, 11, -3, 7, 6, GUN, 1);
      c.globalCompositeOperation = "lighter";
      line(c, 19, 0, 47, 0, rgba(T.rgb, 0.35), 8); line(c, 19, 0, 47, 0, rgba(T.rgb, 0.8), 4); line(c, 19, 0, 46, 0, "#fff", 1.6);
      c.restore();
      poly(c, [-13, -50, 11, -50, 14, -38, 8, -24, -9, -24, -14, -38], T.plate);
      poly(c, [-5, -45, 8, -45, 9, -36, 2, -28, -5, -36], T.dark);
      poly(c, [-6, -52, -6, -61, 1, -66, 9, -61, 9, -52], METAL); box(c, 2, -60, 8, 3, T.glow, 1);
      line(c, 6, -42, 17, -36, METAL_D, 5);
      if (p.shield > 0.02) {
        c.save(); c.globalCompositeOperation = "lighter";
        poly(c, [19, -66, 28, -58, 30, -30, 26, -6, 19, 1, 16, -8, 17, -58], rgba(T.rgb, 0.2 * p.shield), rgba(T.rgb, 0.9 * p.shield), 2);
        for (let i = 0; i < 4; i++) line(c, 18, -52 + i * 14, 28, -50 + i * 14, rgba(T.rgb, 0.4 * p.shield), 1);
        c.restore();
      }
      break;
    }
  }
}

function face(c: Ctx, x: number, y: number, w: number, h: number, mood: Mood, t: number, T: Team) {
  // a simple AI face: two eyes and a voice line
  const cx = x + w / 2, ey = y + h * 0.4, ex = w * 0.2, r = h * 0.11;
  c.strokeStyle = T.glow; c.fillStyle = T.glow; c.lineWidth = 3; c.lineCap = "round";
  const blink = t % 3.7 < 0.13;
  for (const d of [-1, 1]) {
    const x0 = cx + d * ex;
    if (mood === "lose") {
      line(c, x0 - r, ey - r, x0 + r, ey + r, T.glow, 3); line(c, x0 + r, ey - r, x0 - r, ey + r, T.glow, 3);
    } else if (mood === "win") {
      c.beginPath(); c.arc(x0, ey + r * 0.6, r * 1.2, Math.PI * 1.1, Math.PI * 1.9); c.stroke();
    } else if (blink) line(c, x0 - r, ey, x0 + r, ey, T.glow, 3);
    else {
      const look = mood === "think" ? Math.sin(t * 1.4) * r : mood === "scan" ? Math.sin(t * 4) * r * 1.5 : 0;
      c.beginPath(); c.roundRect(x0 - r + look, ey - r, r * 2, r * 2, r * 0.5); c.fill();
      if (mood === "fight" || mood === "build") { // lowered brow
        c.strokeStyle = "#0b1318"; line(c, x0 - r * 1.6, ey - r * (d < 0 ? 1.5 : 0.5), x0 + r * 1.6, ey - r * (d < 0 ? 0.5 : 1.5), "#0b1318", 4);
      }
    }
  }
  const amp = { idle: 1.2, think: 4, fight: 7, scan: 2.5, build: 5, win: 3, lose: 0.4 }[mood];
  c.beginPath();
  for (let i = 0; i <= 26; i++) {
    const px = cx - w * 0.28 + (i / 26) * w * 0.56, env = Math.sin((i / 26) * Math.PI);
    const py = y + h * 0.72 + Math.sin(i * 1.1 + t * 11) * amp * env * Math.sin(t * 5 + i * 0.3);
    if (i) c.lineTo(px, py); else c.moveTo(px, py);
  }
  c.strokeStyle = T.glow; c.lineWidth = 2; c.stroke();
}

function crenels(c: Ctx, x: number, y: number, w: number, n: number, col: string) {
  const s = w / (n * 2 - 1);
  for (let i = 0; i < n; i++) c.fillStyle = col, c.fillRect(x + i * 2 * s, y - 11, s, 12);
}

/** Turret muzzle, relative to the fortress origin (centre of its base), facing right. */
export const CANNON: [number, number] = [118, -262];

/** Fortress facing right; base centre at the origin, about 290 tall. `damage` 0..1 darkens and cracks it. */
export function drawFortress(c: Ctx, side: Side, name: string, o: {
  mood: Mood; t: number; charge: number; recoil: number; damage: number; flip: boolean;
}) {
  const T = TEAM[side];
  const wall = c.createLinearGradient(-110, 0, 110, 0);
  wall.addColorStop(0, "#28343c"); wall.addColorStop(0.55, "#465660"); wall.addColorStop(1, "#5b6c76");
  // rear spire with beacon
  box(c, -74, -286, 26, 290, "#2c3942", 0); poly(c, [-78, -284, -61, -322, -44, -284], T.dark);
  glow(c, -61, -322, 16, T.rgb, 0.5 + 0.4 * Math.sin(o.t * 3)); c.fillStyle = T.glow; c.fillRect(-62.5, -325, 3, 5);
  // keep
  poly(c, [-92, 0, -82, -206, 66, -206, 76, 0], undefined); c.fillStyle = wall; c.fill();
  crenels(c, -82, -206, 148, 7, "#465660");
  c.fillStyle = T.plate; c.fillRect(-82, -200, 148, 5);
  // gun tower
  poly(c, [44, 0, 50, -232, 106, -232, 114, 0], undefined); c.fillStyle = wall; c.fill();
  crenels(c, 47, -232, 62, 4, "#5b6c76");
  c.fillStyle = T.plate; c.fillRect(50, -226, 56, 5);
  c.strokeStyle = "rgba(10,18,23,.45)"; c.lineWidth = 1.5;
  for (let i = 1; i < 6; i++) { c.beginPath(); c.moveTo(-90 + i, -i * 36); c.lineTo(111 - i, -i * 36); c.stroke(); }
  for (let i = 0; i < 4; i++) { box(c, 70, -196 + i * 36, 17, 9, i === Math.floor(o.t * 2) % 4 ? T.glow : T.dark, 1); }
  // gate
  poly(c, [-40, 0, -40, -44, -26, -60, 14, -60, 28, -44, 28, 0], "#151e24");
  for (let i = 0; i < 5; i++) c.fillStyle = rgba(T.rgb, 0.24 + 0.2 * Math.sin(o.t * 2 + i)), c.fillRect(-35 + i * 13, -48, 4, 48);
  poly(c, [-40, 0, -40, -44, -26, -60, 14, -60, 28, -44, 28, 0], undefined, T.plate, 3);
  // cannon
  c.save(); c.translate(78, -248); box(c, -20, -8, 40, 18, METAL_D, 5);
  c.fillStyle = T.plate; c.beginPath(); c.arc(0, -8, 17, Math.PI, 0); c.fill();
  c.translate(-o.recoil * 9, -14); c.rotate(-0.02);
  box(c, 6, -7, 36, 13, GUN, 2); box(c, 32, -9, 9, 17, METAL, 2);
  if (o.charge > 0) glow(c, 43, -1, 8 + 24 * o.charge, T.rgb, 0.9 * o.charge);
  c.restore();
  // AI screen (drawn unmirrored so the name stays readable)
  c.save(); c.translate(-9, -134); if (o.flip) c.scale(-1, 1);
  box(c, -66, -54, 132, 104, "#0d1519", 4);
  c.fillStyle = rgba(T.rgb, 0.15 + 0.03 * Math.sin(o.t * 9)); c.fillRect(-61, -49, 122, 94);
  face(c, -61, -51, 122, 66, o.mood, o.t, T);
  c.fillStyle = rgba(T.rgb, 0.09); for (let y = -48; y < 44; y += 5) c.fillRect(-61, y, 122, 1.6);
  c.fillStyle = "#0d1519"; c.fillRect(-61, 18, 122, 27);
  let fs = 19; c.textAlign = "center"; c.textBaseline = "middle";
  do { c.font = `600 ${fs}px "Chakra Petch", sans-serif`; } while (c.measureText(name).width > 116 && --fs > 9);
  c.fillStyle = "#fff"; c.fillText(name, 0, 32);
  c.strokeStyle = T.plate; c.lineWidth = 3; c.strokeRect(-64.5, -52.5, 129, 101);
  c.restore();
  if (o.damage > 0) {
    c.save(); c.globalAlpha = o.damage;
    poly(c, [20, -206, 34, -170, 22, -150, 44, -120, 30, -112, 12, -146, 22, -168, 8, -206], "#0c1216");
    poly(c, [84, -232, 90, -196, 78, -170, 96, -150, 104, -196, 100, -232], "#0c1216");
    glow(c, 28, -150, 40, "255,150,70", 0.55); glow(c, 92, -190, 34, "255,150,70", 0.5);
    c.restore();
  }
}

/** The battlefield, painted once per size: dusk sky, planet, ruined city, ridge, scorched ground. */
export function paintField(c: Ctx, W: number, H: number, horizon: number) {
  const r = rng(11);
  const sky = c.createLinearGradient(0, 0, 0, horizon);
  sky.addColorStop(0, "#131f33"); sky.addColorStop(0.5, "#304a63"); sky.addColorStop(0.82, "#7f7078"); sky.addColorStop(1, "#d28a68");
  c.fillStyle = sky; c.fillRect(0, 0, W, horizon + 2);
  for (let i = 0; i < 90; i++) { c.fillStyle = `rgba(255,255,255,${0.15 + r() * 0.6})`; const s = r() < 0.1 ? 2 : 1.1; c.fillRect(r() * W, r() * horizon * 0.62, s, s); }
  // ringed planet
  const px = W * 0.53, py = horizon * 0.33, pr = Math.min(62, W * 0.075);
  c.save(); c.translate(px, py); c.rotate(-0.32);
  const ring = (a0: number, a1: number) => { for (const [k, al] of [[1.55, 0.5], [1.78, 0.3], [1.95, 0.18]]) { c.strokeStyle = `rgba(233,208,186,${al})`; c.lineWidth = 5; c.beginPath(); c.ellipse(0, 0, pr * k, pr * k * 0.24, 0, a0, a1); c.stroke(); } };
  ring(Math.PI, Math.PI * 2);
  const pg = c.createRadialGradient(-pr * 0.4, pr * 0.3, pr * 0.1, 0, 0, pr);
  pg.addColorStop(0, "#edc3a2"); pg.addColorStop(0.55, "#a9736b"); pg.addColorStop(1, "#4a4258");
  c.fillStyle = pg; c.beginPath(); c.arc(0, 0, pr, 0, 7); c.fill();
  ring(0, Math.PI); c.restore();
  // ridge, then city silhouettes
  for (const [base, amp, col] of [[horizon - 26, 34, "#5a5e6d"], [horizon - 8, 24, "#434d59"]] as const) {
    c.fillStyle = col; c.beginPath(); c.moveTo(0, horizon + 2);
    const a = r() * 9, b = r() * 9;
    for (let x = 0; x <= W; x += 12) c.lineTo(x, base - Math.abs(Math.sin(x * 0.011 + a)) * amp - Math.abs(Math.sin(x * 0.031 + b)) * amp * 0.4);
    c.lineTo(W, horizon + 2); c.fill();
  }
  for (let x = W * 0.24; x < W * 0.76;) {
    const w = 9 + r() * 20, h = 14 + r() * 62;
    c.fillStyle = "#2f3b46"; c.fillRect(x, horizon - h, w, h + 2);
    if (r() < 0.35) c.fillRect(x + w / 2, horizon - h - 14, 1.6, 15);
    c.fillStyle = "rgba(255,196,140,.75)";
    for (let y = horizon - h + 6; y < horizon - 5; y += 7) for (let q = x + 3; q < x + w - 3; q += 5) if (r() < 0.22) c.fillRect(q, y, 2, 2.4);
    x += w + r() * 14;
  }
  // ground
  const g = c.createLinearGradient(0, horizon, 0, H);
  g.addColorStop(0, "#6d5f5a"); g.addColorStop(0.2, "#474c50"); g.addColorStop(1, "#20292f");
  c.fillStyle = g; c.fillRect(0, horizon, W, H - horizon);
  for (let i = 0; i < 46; i++) {
    const d = r(), y = horizon + 8 + d * d * (H - horizon - 10), s = 0.35 + (y - horizon) / (H - horizon), x = r() * W;
    if (i % 3) { c.fillStyle = `rgba(16,24,29,${0.16 + r() * 0.2})`; c.beginPath(); c.ellipse(x, y, (18 + r() * 40) * s, (3 + r() * 5) * s, 0, 0, 7); c.fill(); }
    else { c.fillStyle = "#56616a"; c.beginPath(); c.moveTo(x, y); c.lineTo(x + 5 * s, y - 8 * s); c.lineTo(x + 13 * s, y - 5 * s); c.lineTo(x + 16 * s, y); c.fill(); }
  }
}
