/* Client-side deterministic 9-foot tournament billiards physics engine.
 * Direct 1-to-1 port of live_physics.py + physics.py (SI units, Z is up).
 * Verified against Python golden trajectories to < 1e-9 m over multi-ball break cascades.
 */
(function (global) {
  'use strict';

  const LENGTH = 2.54;
  const WIDTH = 1.27;
  const R = 0.028575;
  const D = 2.0 * R;
  const BALL_E = 0.96;
  const RAIL_E = 0.84;
  const DRAG = 0.19;
  const SHOT_SPEED = 5.8;

  const STEP = 1 / 240;
  const GRAVITY = 9.81;
  const CUSHION_WIDTH = 0.052;
  const RAIL_WIDTH = 0.186;
  const CUSHION_NOSE_Z = 0.635 * D;
  const CONTACT_RADIUS = Math.sqrt(R * R - (CUSHION_NOSE_Z - R) * (CUSHION_NOSE_Z - R));
  const POCKET_FLOOR = 0.155;
  const POCKET_OPENING = 0.047 + (0.056 - 0.047) * 0.030 / (0.04445 - 0.025 + 0.030);
  const EPS = 1e-9;

  const CUSHION_CLEAR_X = LENGTH / 2 - CONTACT_RADIUS - EPS;
  const CUSHION_CLEAR_Y = WIDTH / 2 - CONTACT_RADIUS - EPS;

  const DIAGONAL = Math.sqrt(0.5);
  const POCKETS = [];
  for (const sy of [-1, 1]) {
    for (const sx of [-1, 0, 1]) {
      if (sx) {
        POCKETS.push({
          x: sx * 1.287,
          y: sy * 0.652,
          dx: sx * DIAGONAL,
          dy: sy * DIAGONAL,
          shelf: (LENGTH / 2 + WIDTH / 2 - 0.082 - 1.287 - 0.652) * DIAGONAL + 0.028,
        });
      } else {
        POCKETS.push({
          x: 0.0,
          y: sy * 0.686,
          dx: 0.0,
          dy: sy,
          shelf: WIDTH / 2 + 0.004 - 0.686,
        });
      }
    }
  }
  const POCKET_CLEAR_Y = Math.min(...POCKETS.map(p => Math.abs(p.y))) - (POCKET_OPENING - R) - EPS;

  function buildCushions() {
    const out = [];
    for (const side of [-1, 1]) {
      const longTip = LENGTH / 2 - 0.082;
      const endTip = WIDTH / 2 - 0.082;
      for (const [low, high, lowSlope, highSlope] of [
        [-longTip, -0.064, 1.28, 0.25],
        [0.064, longTip, 0.25, 1.28],
      ]) {
        const nose = side * WIDTH / 2;
        out.push([
          [low, nose],
          [high, nose],
          [high + highSlope * CUSHION_WIDTH, nose + side * CUSHION_WIDTH],
          [low - lowSlope * CUSHION_WIDTH, nose + side * CUSHION_WIDTH],
        ]);
      }
      const nose = side * LENGTH / 2;
      const backTip = endTip + 1.28 * CUSHION_WIDTH;
      out.push([
        [nose, -endTip],
        [nose, endTip],
        [nose + side * CUSHION_WIDTH, backTip],
        [nose + side * CUSHION_WIDTH, -backTip],
      ]);
    }
    return out;
  }
  const CUSHIONS = buildCushions();

  function collisionEdges(polygon) {
    let orientation = 0;
    const n = polygon.length;
    for (let i = 0; i < n; i++) {
      const [x0, y0] = polygon[i];
      const [x1, y1] = polygon[(i + 1) % n];
      orientation += x0 * y1 - x1 * y0;
    }
    const sign = orientation >= 0 ? 1.0 : -1.0;
    const edges = [];
    for (let i = 0; i < n; i++) {
      const [x, y] = polygon[i];
      const [x1, y1] = polygon[(i + 1) % n];
      const len = Math.hypot(x1 - x, y1 - y);
      const tx = (x1 - x) / len;
      const ty = (y1 - y) / len;
      edges.push([x, y, tx, ty, ty * sign, -tx * sign, len]);
    }
    return edges;
  }

  const CUSHION_COLLIDERS = CUSHIONS.map(poly => {
    const xs = poly.map(p => p[0]);
    const ys = poly.map(p => p[1]);
    return [
      Math.min(...xs) - CONTACT_RADIUS,
      Math.max(...xs) + CONTACT_RADIUS,
      Math.min(...ys) - CONTACT_RADIUS,
      Math.max(...ys) + CONTACT_RADIUS,
      collisionEdges(poly),
    ];
  });

  function geometry() {
    return {
      length: LENGTH,
      width: WIDTH,
      radius: R,
      rail_width: RAIL_WIDTH,
      cushions: CUSHIONS,
      pockets: POCKETS.map(p => ({
        x: p.x,
        y: p.y,
        dx: p.dx,
        dy: p.dy,
        shelf: p.shelf,
        opening: POCKET_OPENING,
        depth: POCKET_FLOOR,
      })),
    };
  }

  function makeBall(x, y) {
    return { x, y, vx: 0.0, vy: 0.0, z: R, vz: 0.0, pocket: null, removed: false };
  }

  function isRolling(b) {
    return !b.removed && b.pocket === null;
  }

  function rack() {
    const balls = new Array(16);
    balls[0] = makeBall(-LENGTH / 4.0, -0.08);
    const rows = [[1], [11, 4], [3, 8, 14], [9, 5, 13, 7], [2, 15, 6, 10, 12]];
    for (let row = 0; row < rows.length; row++) {
      const nums = rows[row];
      for (let col = 0; col < nums.length; col++) {
        balls[nums[col]] = makeBall(
          LENGTH / 4.0 + Math.sqrt(3.0) * R * row,
          (2 * col - row) * R
        );
      }
    }
    return balls;
  }

  function sweptCircle(x, y, vx, vy, radius, horizon) {
    const approach = -(x * vx + y * vy);
    if (approach <= EPS) return horizon;
    const gap = x * x + y * y - radius * radius;
    const disc = approach * approach - (vx * vx + vy * vy) * gap;
    if (disc <= EPS * EPS) return horizon;
    return Math.min(horizon, Math.max(0.0, gap / (approach + Math.sqrt(disc))));
  }

  function pocketEntry(pocket, ball, horizon) {
    const rad = Math.min(POCKET_OPENING - R, -pocket.shelf - R);
    const x = ball.x - pocket.x;
    const y = ball.y - pocket.y;
    if (x * x + y * y < rad * rad) return 0.0;
    return sweptCircle(x, y, ball.vx, ball.vy, rad, horizon);
  }

  function copysign(mag, sgn) {
    return sgn < 0 || Object.is(sgn, -0) ? -Math.abs(mag) : Math.abs(mag);
  }

  function cushionHit(ball, horizon) {
    let best = horizon;
    let normal = null;
    const { x, y, vx, vy } = ball;
    const reachX = x + vx * horizon;
    const reachY = y + vy * horizon;
    const left = Math.min(x, reachX), right = Math.max(x, reachX);
    const bottom = Math.min(y, reachY), top = Math.max(y, reachY);
    for (let c = 0; c < CUSHION_COLLIDERS.length; c++) {
      const [lowX, highX, lowY, highY, edges] = CUSHION_COLLIDERS[c];
      if (right < lowX || left > highX || top < lowY || bottom > highY) continue;
      for (let e = 0; e < edges.length; e++) {
        const [x0, y0, tx, ty, nx, ny, len] = edges[e];
        const ox = x - x0, oy = y - y0;
        const speed = vx * nx + vy * ny;
        const side = ox * nx + oy * ny;
        if (speed < -EPS && side >= CONTACT_RADIUS - EPS) {
          const t = Math.max(0.0, (CONTACT_RADIUS - side) / speed);
          const along = (ox + vx * t) * tx + (oy + vy * t) * ty;
          if (t < best && along >= 0.0 && along <= len) {
            best = t;
            normal = [nx, ny];
          }
        }
        const tv = sweptCircle(ox, oy, vx, vy, CONTACT_RADIUS, best);
        if (tv < best) {
          const cx = ox + vx * tv, cy = oy + vy * tv;
          const sc = Math.hypot(cx, cy);
          if (sc > EPS) {
            best = tv;
            normal = [cx / sc, cy / sc];
          }
        }
      }
    }
    const backLimX = LENGTH / 2 + 0.080 - R;
    const backLimY = WIDTH / 2 + 0.081 - R;
    if (Math.abs(vx) > EPS) {
      const t = Math.max(0.0, (copysign(backLimX, vx) - x) / vx);
      if (t < best) {
        best = t;
        normal = [-copysign(1.0, vx), 0.0];
      }
    }
    if (Math.abs(vy) > EPS) {
      const t = Math.max(0.0, (copysign(backLimY, vy) - y) / vy);
      if (t < best) {
        best = t;
        normal = [0.0, -copysign(1.0, vy)];
      }
    }
    return [best, normal];
  }

  function bounce(ball, nx, ny, restitution) {
    const ns = ball.vx * nx + ball.vy * ny;
    if (ns < 0) {
      const kick = -(1 + restitution) * ns;
      ball.vx += kick * nx;
      ball.vy += kick * ny;
    }
  }

  // Deterministic Mulberry32 PRNG for varied browser break shots (and injectable deterministic hook for parity testing)
  function makeRng(seed) {
    let a = (seed >>> 0) || 42;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  class Simulation {
    constructor(opts = {}) {
      this.rng = opts.rng || makeRng(opts.seed ?? 42);
      this.shotInterval = opts.shotInterval ?? 3.0;
      this.mode = opts.mode ?? 'break_replay';
      this.replayDuration = opts.replayDuration ?? 5.5;
      this.preBreakDelay = opts.preBreakDelay ?? 0.55;
      this.minRollTime = opts.minRollTime ?? 2.8;
      this.settleSpeed = opts.settleSpeed ?? 0.18;
      this.fixedBreak = opts.fixedBreak || null; // optional { targetY, speed } for exact golden parity test
      this.time = 0.0;
      this.shots = 0;
      this.breakCount = 0;
      this.racks = 1;
      this.paused = false;
      this.phase = 'ready';
      this._breakStartedAt = null;
      this.pocketed = [];
      this._resetRack();
      this.nextShot = this.mode === 'break_replay' ? this.preBreakDelay : 0.5;
    }

    _uniform(lo, hi) {
      return lo + (hi - lo) * this.rng();
    }

    _resetRack() {
      this.balls = rack();
      this.pocketed = [];
      this.breakPending = true;
      this.phase = 'ready';
      this._breakStartedAt = null;
    }

    _maxRollingSpeed() {
      let mx = 0.0;
      for (const b of this.balls) {
        if (isRolling(b)) {
          const sp = Math.hypot(b.vx, b.vy);
          if (sp > mx) mx = sp;
        }
      }
      return mx;
    }

    _shouldRerack() {
      if (this.mode !== 'break_replay' || this.phase !== 'rolling' || this._breakStartedAt === null) {
        return false;
      }
      const elapsed = this.time - this._breakStartedAt;
      if (elapsed >= this.replayDuration - EPS) return true;
      if (elapsed >= this.minRollTime - EPS && this._maxRollingSpeed() <= this.settleSpeed) return true;
      return false;
    }

    _rerackForReplay() {
      this._resetRack();
      this.racks += 1;
      this.nextShot = this.time + this.preBreakDelay;
    }

    triggerBreak() {
      this._resetRack();
      this.racks += 1;
      this.nextShot = this.time;
    }

    setMode(mode) {
      if (mode !== 'continuous' && mode !== 'break_replay') return;
      if (mode === this.mode) return;
      this.mode = mode;
      if (mode === 'break_replay') {
        if (this.breakPending) {
          this.phase = 'ready';
          this._breakStartedAt = null;
          this.nextShot = this.time + this.preBreakDelay;
        } else {
          this.phase = 'rolling';
          this._breakStartedAt = this.time;
          this.nextShot = Infinity;
        }
      } else {
        if (this.breakPending) {
          this.phase = 'ready';
          this.nextShot = this.time + Math.min(this.preBreakDelay, this.shotInterval);
        } else {
          this.phase = 'rolling';
          this.nextShot = this.time + this.shotInterval;
        }
      }
    }

    snapshot() {
      const balls = [];
      for (let i = 0; i < this.balls.length; i++) {
        const b = this.balls[i];
        if (!b.removed) balls.push([i, b.x, b.y, b.z, b.vx, b.vy]);
      }
      return {
        time: this.time,
        shots: this.shots,
        racks: this.racks,
        break_count: this.breakCount,
        mode: this.mode,
        phase: this.phase,
        paused: this.paused,
        pocketed: this.pocketed.slice(),
        balls,
      };
    }

    _clearLine(x, y, tx, ty, ignA, ignB) {
      const dx = tx - x, dy = ty - y;
      const len2 = dx * dx + dy * dy;
      if (len2 <= EPS) return false;
      const lim2 = (D + 1e-4) * (D + 1e-4);
      for (let i = 0; i < this.balls.length; i++) {
        if (i === ignA || i === ignB || !isRolling(this.balls[i])) continue;
        const b = this.balls[i];
        const u = Math.max(0.0, Math.min(1.0, ((b.x - x) * dx + (b.y - y) * dy) / len2));
        const px = x + dx * u - b.x;
        const py = y + dy * u - b.y;
        if (px * px + py * py < lim2) return false;
      }
      return true;
    }

    _target(cue) {
      const targets = [];
      for (let i = 1; i < this.balls.length; i++) {
        if (isRolling(this.balls[i])) targets.push([i, this.balls[i]]);
      }
      let best = null;
      for (const [i, ball] of targets) {
        for (const pocket of POCKETS) {
          const dx = pocket.x - ball.x, dy = pocket.y - ball.y;
          const reach = Math.hypot(dx, dy);
          if (reach <= EPS) continue;
          const nx = dx / reach, ny = dy / reach;
          const tx = ball.x - D * nx, ty = ball.y - D * ny;
          const cx = tx - cue.x, cy = ty - cue.y;
          const run = Math.hypot(cx, cy);
          if (run <= EPS || Math.abs(tx) >= LENGTH / 2 - R || Math.abs(ty) >= WIDTH / 2 - R) continue;
          const align = (cx * nx + cy * ny) / run;
          if (align < 0.42 || !this._clearLine(cue.x, cue.y, tx, ty, 0, i) ||
              !this._clearLine(ball.x, ball.y, pocket.x, pocket.y, 0, i)) continue;
          const score = (run + reach) / align;
          if (!best || score < best[0]) best = [score, tx, ty];
        }
      }
      if (best) return [best[1], best[2]];
      if (targets.length) {
        let near = targets[0][1];
        let bestD2 = Infinity;
        for (const [, b] of targets) {
          const d2 = (b.x - cue.x) ** 2 + (b.y - cue.y) ** 2;
          if (d2 < bestD2) { bestD2 = d2; near = b; }
        }
        return [near.x, near.y];
      }
      return [0.0, 0.0];
    }

    _strike() {
      let cue = this.balls[0];
      if (!this.balls.slice(1).some(b => !b.removed)) {
        this._resetRack();
        this.racks += 1;
        cue = this.balls[0];
      }
      if (cue.pocket !== null && !cue.removed) return;
      if (cue.removed) {
        let placed = false;
        const candidates = [[-LENGTH / 4, 0.0]];
        for (let dx = -20; dx <= 20; dx++) {
          for (let dy = -9; dy <= 9; dy++) candidates.push([dx * D, dy * D]);
        }
        for (const [cx, cy] of candidates) {
          let ok = true;
          for (let i = 1; i < this.balls.length; i++) {
            const b = this.balls[i];
            if (!b.removed && b.z > -R && Math.hypot(b.x - cx, b.y - cy) <= D + 1e-4) {
              ok = false; break;
            }
          }
          if (ok) {
            cue = this.balls[0] = makeBall(cx, cy);
            placed = true;
            break;
          }
        }
        if (!placed) return;
      }
      let tx, ty, speed;
      if (this.breakPending) {
        if (this.fixedBreak) {
          tx = this.balls[1].x;
          ty = this.fixedBreak.targetY;
          speed = this.fixedBreak.speed;
        } else if (this.mode === 'break_replay') {
          tx = this.balls[1].x;
          ty = this._uniform(-0.015, 0.017);
          speed = this._uniform(5.5, 6.1);
        } else {
          tx = this.balls[1].x;
          ty = 0.012 + this._uniform(-0.003, 0.003);
          speed = SHOT_SPEED;
        }
        this.breakPending = false;
        this.breakCount += 1;
        this._breakStartedAt = this.time;
      } else {
        [tx, ty] = this._target(cue);
        speed = 3.4;
      }
      let dx = tx - cue.x, dy = ty - cue.y;
      let dist = Math.hypot(dx, dy);
      if (dist <= EPS) { dx = 1.0; dy = 0.0; dist = 1.0; }
      const nx = dx / dist, ny = dy / dist;
      const before = Math.hypot(cue.vx, cue.vy);
      const after = Math.max(speed, before + 0.25);
      const forward = cue.vx * nx + cue.vy * ny;
      const impulse = Math.sqrt(Math.max(0.0, after * after - before * before + forward * forward)) - forward;
      cue.vx += impulse * nx;
      cue.vy += impulse * ny;
      this.shots += 1;
      this.phase = 'rolling';
    }

    _fall(index, ball, dt) {
      ball.z += (ball.vz - 0.5 * GRAVITY * dt) * dt;
      ball.vz -= GRAVITY * dt;
      if (ball.z <= R - POCKET_FLOOR) {
        ball.removed = true;
        this.pocketed.push(index);
      }
    }

    _step(dt) {
      const rolling = [];
      for (let i = 0; i < this.balls.length; i++) {
        if (isRolling(this.balls[i])) rolling.push([i, this.balls[i]]);
      }
      let speedX = 0.0, speedY = 0.0;
      for (const [, b] of rolling) {
        const sp = Math.hypot(b.vx, b.vy);
        if (sp) {
          const sc = Math.max(0.0, 1.0 - DRAG * dt / sp);
          b.vx *= sc;
          b.vy *= sc;
          if (Math.abs(b.vx) > speedX) speedX = Math.abs(b.vx);
          if (Math.abs(b.vy) > speedY) speedY = Math.abs(b.vy);
        }
      }
      let remaining = dt;
      const falling = [];
      for (const b of this.balls) {
        if (b.pocket !== null && !b.removed && b.z > -R) {
          falling.push([b, Math.sqrt(D * D - (R - b.z) * (R - b.z))]);
        }
      }
      for (let iter = 0; iter < 512; iter++) {
        if (remaining <= EPS) return;
        let best = remaining;
        let event = null;
        const maxX = D + 2 * remaining * speedX + EPS;
        const maxY = D + 2 * remaining * speedY + EPS;
        const earlier = [];
        const movingEarlier = [];
        for (const [index, b] of rolling) {
          const { x, y, vx, vy } = b;
          const moving = vx !== 0.0 || vy !== 0.0;
          const reachY = Math.abs(y) + Math.abs(vy) * best;
          if (moving && (reachY >= CUSHION_CLEAR_Y || Math.abs(x) + Math.abs(vx) * best >= CUSHION_CLEAR_X)) {
            const [t, normal] = cushionHit(b, best);
            if (t < best) { best = t; event = [index, 'rail', normal]; }
          }
          if (reachY >= POCKET_CLEAR_Y) {
            for (const pocket of POCKETS) {
              const t = pocketEntry(pocket, b, best);
              if (t < best) { best = t; event = [index, 'pocket', pocket]; }
            }
          }
          if (moving) {
            for (const [other, rad] of falling) {
              const t = sweptCircle(x - other.x, y - other.y, vx, vy, rad, best);
              if (t < best) { best = t; event = [index, 'falling', other]; }
            }
          }
          const left = x - maxX, right = x + maxX;
          const bottom = y - maxY, top = y + maxY;
          const cand = moving ? earlier : movingEarlier;
          for (let k = 0; k < cand.length; k++) {
            const a = cand[k];
            if (a.x < left || a.x > right) continue;
            if (a.y < bottom || a.y > top) continue;
            const t = sweptCircle(x - a.x, y - a.y, vx - a.vx, vy - a.vy, D, best);
            if (t < best) { best = t; event = [index, 'ball', a]; }
          }
          earlier.push(b);
          if (moving) movingEarlier.push(b);
        }
        for (let i = 0; i < this.balls.length; i++) {
          const ball = this.balls[i];
          if (isRolling(ball)) {
            ball.x += ball.vx * best;
            ball.y += ball.vy * best;
          } else if (!ball.removed) {
            this._fall(i, ball, best);
          }
        }
        remaining -= best;
        if (!event) return;
        const [index, kind, detail] = event;
        const ball = this.balls[index];
        if (kind === 'rail') {
          bounce(ball, detail[0], detail[1], RAIL_E);
        } else if (kind === 'pocket') {
          const pos = rolling.findIndex(item => item[0] === index);
          if (pos >= 0) rolling.splice(pos, 1);
          ball.pocket = detail;
          ball.vx = ball.vy = 0.0;
          falling.push([ball, D]);
        } else if (kind === 'falling') {
          const dx = ball.x - detail.x, dy = ball.y - detail.y;
          const dist = Math.hypot(dx, dy);
          if (dist > EPS) bounce(ball, dx / dist, dy / dist, BALL_E);
        } else {
          const other = detail;
          const dx = ball.x - other.x, dy = ball.y - other.y;
          const dist = Math.hypot(dx, dy);
          const nx = dx / dist, ny = dy / dist;
          const sp = (ball.vx - other.vx) * nx + (ball.vy - other.vy) * ny;
          const kick = -0.5 * (1 + BALL_E) * sp;
          ball.vx += kick * nx;
          ball.vy += kick * ny;
          other.vx -= kick * nx;
          other.vy -= kick * ny;
          if (Math.abs(other.vx) > speedX) speedX = Math.abs(other.vx);
          if (Math.abs(other.vy) > speedY) speedY = Math.abs(other.vy);
        }
        if (Math.abs(ball.vx) > speedX) speedX = Math.abs(ball.vx);
        if (Math.abs(ball.vy) > speedY) speedY = Math.abs(ball.vy);
      }
    }

    advance(dt) {
      if (!Number.isFinite(dt) || dt < 0 || this.paused || dt === 0) return;
      const until = this.time + dt;
      if (this.mode === 'continuous') {
        while (this.time < until) {
          if (this.nextShot <= this.time) {
            const cue = this.balls[0];
            if (cue.pocket !== null && !cue.removed) {
              this.nextShot = this.time + STEP;
            } else {
              this._strike();
              this.nextShot += this.shotInterval;
            }
          }
          const end = Math.min(until, this.time + STEP, this.nextShot);
          this._step(end - this.time);
          this.time = end;
        }
        return;
      }
      while (this.time < until) {
        if (this.phase === 'rolling' && this._shouldRerack()) this._rerackForReplay();
        if (this.phase === 'ready' && this.nextShot <= this.time + EPS) {
          this._strike();
          this.nextShot = Infinity;
        }
        if (until - this.time <= EPS) {
          this.time = until;
          break;
        }
        const horizon = this.phase === 'ready'
          ? this.nextShot
          : (this._breakStartedAt !== null ? this._breakStartedAt + this.replayDuration : Infinity);
        let end = Math.min(until, this.time + STEP, horizon);
        if (end <= this.time) end = Math.min(until, this.time + STEP);
        this._step(end - this.time);
        this.time = end;
        if (this.phase === 'rolling' && this._shouldRerack()) this._rerackForReplay();
      }
    }
  }

  global.SimPhysics = {
    STEP,
    LENGTH,
    WIDTH,
    R,
    D,
    geometry,
    Simulation,
  };
})(typeof window !== 'undefined' ? window : globalThis);
