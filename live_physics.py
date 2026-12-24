"""Continuous pool simulation for the live view. Positions use metres, Z is up."""

import math
import random
from dataclasses import dataclass

from physics import BALL_E, D, DRAG, LENGTH, R, RAIL_E, SHOT_SPEED, WIDTH, Ball, rack


STEP = 1 / 240
GRAVITY = 9.81
CUSHION_WIDTH = .052
RAIL_WIDTH = .186
CUSHION_NOSE_Z = .635 * D
CONTACT_RADIUS = math.sqrt(R * R - (CUSHION_NOSE_Z - R) ** 2)
POCKET_FLOOR = .155
# The slate crosses the upper liner taper between the neck and the seam.
POCKET_OPENING = .047 + (.056 - .047) * .030 / (.04445 - .025 + .030)
EPS = 1e-9

# Cushion faces begin at the table nose. Pad the safe bounds for roundoff
# at the end of a sweep.
CUSHION_CLEAR_X = LENGTH/2 - CONTACT_RADIUS - EPS
CUSHION_CLEAR_Y = WIDTH/2 - CONTACT_RADIUS - EPS


@dataclass(frozen=True)
class Pocket:
    x: float
    y: float
    dx: float
    dy: float
    shelf: float

    def entry(self, ball, horizon):
        # The whole horizontal ball section must fit behind the shelf and
        # inside the circular slate opening before the vertical fall starts.
        radius = min(POCKET_OPENING - R, -self.shelf - R)
        x, y = ball.x - self.x, ball.y - self.y
        if x*x + y*y < radius*radius:
            return 0.
        return _swept_circle(x, y, ball.vx, ball.vy, radius, horizon)


_diagonal = math.sqrt(.5)
POCKETS = tuple(
    Pocket(sx * 1.287, sy * .652, sx * _diagonal, sy * _diagonal,
           (LENGTH/2 + WIDTH/2 - .082 - 1.287 - .652) * _diagonal + .028)
    if sx else Pocket(0., sy * .686, 0., float(sy), WIDTH/2 + .004 - .686)
    for sy in (-1, 1) for sx in (-1, 0, 1)
)
POCKET_CLEAR_Y = min(abs(pocket.y) for pocket in POCKETS) - (POCKET_OPENING - R) - EPS


def _cushions():
    # At the rubber nose height, the facing edges are straight and the
    # middle and corner jaws widen towards the back of the cushion.
    for side in (-1, 1):
        long_tip, end_tip = LENGTH/2 - .082, WIDTH/2 - .082
        for low, high, low_slope, high_slope in (
            (-long_tip, -.064, 1.28, .25), (.064, long_tip, .25, 1.28),
        ):
            nose = side * WIDTH/2
            yield ((low, nose), (high, nose),
                   (high + high_slope*CUSHION_WIDTH, nose + side*CUSHION_WIDTH),
                   (low - low_slope*CUSHION_WIDTH, nose + side*CUSHION_WIDTH))
        nose = side * LENGTH/2
        back_tip = end_tip + 1.28*CUSHION_WIDTH
        yield ((nose, -end_tip), (nose, end_tip),
               (nose + side*CUSHION_WIDTH, back_tip), (nose + side*CUSHION_WIDTH, -back_tip))


CUSHIONS = tuple(_cushions())


def _collision_edges(polygon):
    orientation = sum(x0*y1 - x1*y0 for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]))
    sign = math.copysign(1., orientation)
    for (x, y), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        length = math.hypot(x1 - x, y1 - y)
        tx, ty = (x1 - x)/length, (y1 - y)/length
        yield x, y, tx, ty, ty*sign, -tx*sign, length


CUSHION_COLLIDERS = tuple((
    min(p[0] for p in polygon) - CONTACT_RADIUS, max(p[0] for p in polygon) + CONTACT_RADIUS,
    min(p[1] for p in polygon) - CONTACT_RADIUS, max(p[1] for p in polygon) + CONTACT_RADIUS,
    tuple(_collision_edges(polygon)),
) for polygon in CUSHIONS)


VALID_TABLE_MODES = ('auto', 'pocketed', 'box')


def _resolve_table_mode(table_mode, ball_scale):
    if table_mode not in VALID_TABLE_MODES:
        raise ValueError(f'table_mode must be one of {VALID_TABLE_MODES}')
    if table_mode == 'auto':
        return 'pocketed' if ball_scale == 1.0 else 'box'
    if table_mode == 'pocketed' and ball_scale != 1.0:
        raise ValueError('pocketed table_mode requires canonical ball_scale=1.0')
    return table_mode


def geometry(ball_scale=1.0, table_mode='auto'):
    scale = float(ball_scale)
    if not math.isfinite(scale) or not (0.5 <= scale <= 2.0):
        raise ValueError('ball_scale must be in [0.5, 2.0]')
    resolved_mode = _resolve_table_mode(table_mode, scale)
    ball_r = R if scale == 1.0 else R * scale
    return dict(length=LENGTH, width=WIDTH, radius=ball_r, nominal_radius=R,
                ball_scale=scale, table_mode=resolved_mode,
                pockets_enabled=(resolved_mode == 'pocketed'),
                rail_width=RAIL_WIDTH, cushions=CUSHIONS,
                pockets=[dict(x=p.x, y=p.y, dx=p.dx, dy=p.dy, shelf=p.shelf,
                              opening=POCKET_OPENING, depth=POCKET_FLOOR) for p in POCKETS])


def _q_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _q_roll_step(q, dx, dy, ball_r):
    """Integrate no-slip rolling directly in scene.h's Y-up (x, y_up, z) basis (dx->+X, dy->+Z)."""
    dist = math.hypot(dx, dy)
    if dist <= 1e-12 or ball_r <= 0.0:
        return q
    ux = dy / dist
    uz = -dx / dist
    half = 0.5 * (dist / ball_r)
    s = math.sin(half)
    dq = (math.cos(half), ux * s, 0.0, uz * s)
    nw, nx, ny, nz = _q_mul(dq, q)
    norm = math.hypot(nw, nx, ny, nz)
    if not (norm > 1e-12 and math.isfinite(norm)):
        return (1.0, 0.0, 0.0, 0.0)
    inv = 1.0 / norm
    return (nw * inv, nx * inv, ny * inv, nz * inv)


class LiveBall(Ball):
    def __init__(self, x, y, z=R):
        super().__init__(x, y)
        self.z = z
        self.vz = 0.
        self.pocket = None
        self.removed = False
        self.q = (1.0, 0.0, 0.0, 0.0)

    @property
    def rolling(self):
        return not self.removed and self.pocket is None


def _scaled_rack(ball_r):
    balls = [None] * 16
    balls[0] = LiveBall(-LENGTH / 4.0, 0.0, z=ball_r)
    rows = ((1,), (11, 4), (3, 8, 14), (9, 5, 13, 7), (2, 15, 6, 10, 12))
    for row, numbers in enumerate(rows):
        for col, number in enumerate(numbers):
            balls[number] = LiveBall(
                LENGTH / 4.0 + math.sqrt(3.0) * ball_r * row,
                (2 * col - row) * ball_r,
                z=ball_r,
            )
    return balls


def _box_cushion_hit(ball, horizon, xmax, ymax):
    best, normal = horizon, None
    x, y, vx, vy = ball.x, ball.y, ball.vx, ball.vy
    if vx > EPS:
        time = max(0., (xmax - x) / vx)
        if time < best:
            best, normal = time, (-1., 0.)
    elif vx < -EPS:
        time = max(0., (-xmax - x) / vx)
        if time < best:
            best, normal = time, (1., 0.)
    if vy > EPS:
        time = max(0., (ymax - y) / vy)
        if time < best:
            best, normal = time, (0., -1.)
    elif vy < -EPS:
        time = max(0., (-ymax - y) / vy)
        if time < best:
            best, normal = time, (0., 1.)
    return best, normal


def _swept_circle(x, y, vx, vy, radius, horizon):
    approach = -(x*vx + y*vy)
    if approach <= EPS:
        return horizon
    gap = x*x + y*y - radius*radius
    disc = approach*approach - (vx*vx + vy*vy) * gap
    if disc <= EPS**2:
        return horizon
    return min(horizon, max(0., gap / (approach + math.sqrt(disc))))


def _cushion_hit(ball, horizon):
    best, normal = horizon, None
    x, y, vx, vy = ball.x, ball.y, ball.vx, ball.vy
    reach_x, reach_y = x + vx*horizon, y + vy*horizon
    left, right = min(x, reach_x), max(x, reach_x)
    bottom, top = min(y, reach_y), max(y, reach_y)
    for low_x, high_x, low_y, high_y, edges in CUSHION_COLLIDERS:
        if right < low_x or left > high_x or top < low_y or bottom > high_y:
            continue
        for x0, y0, tx, ty, nx, ny, length in edges:
            ox, oy = x-x0, y-y0
            speed = vx*nx + vy*ny
            side = ox*nx + oy*ny
            if speed < -EPS and side >= CONTACT_RADIUS-EPS:
                time = max(0., (CONTACT_RADIUS-side)/speed)
                along = (ox+vx*time)*tx + (oy+vy*time)*ty
                if time < best and 0. <= along <= length:
                    best, normal = time, (nx, ny)
            time = _swept_circle(ox, oy, vx, vy, CONTACT_RADIUS, best)
            if time < best:
                cx, cy = ox+vx*time, oy+vy*time
                scale = math.hypot(cx, cy)
                if scale > EPS:
                    best, normal = time, (cx/scale, cy/scale)
    # Behind the jaws the backing follows the outer edge of the slate.
    for position, speed, radius, axis in (
        (x, vx, LENGTH/2 + .080 - R, 0), (y, vy, WIDTH/2 + .081 - R, 1),
    ):
        if abs(speed) > EPS:
            time = max(0., (math.copysign(radius, speed)-position)/speed)
            if time < best:
                sign = -math.copysign(1., speed)
                best, normal = time, (sign, 0.) if axis == 0 else (0., sign)
    return best, normal


def _bounce(ball, nx, ny, restitution):
    normal_speed = ball.vx*nx + ball.vy*ny
    if normal_speed < 0:
        kick = -(1 + restitution)*normal_speed
        ball.vx += kick*nx
        ball.vy += kick*ny


VALID_MODES = ('continuous', 'break_replay')


class Simulation:
    def __init__(self, seed=42, shot_interval=3.0, mode='continuous',
                 replay_duration=5.5, pre_break_delay=0.55,
                 min_roll_time=2.8, settle_speed=0.18, ball_scale=1.0, table_mode='auto'):
        if not math.isfinite(shot_interval) or shot_interval < STEP:
            raise ValueError('shot interval must be at least one simulation step')
        if mode not in VALID_MODES:
            raise ValueError(f'mode must be one of {VALID_MODES}')
        if not math.isfinite(replay_duration) or replay_duration < STEP:
            raise ValueError('replay_duration must be at least one simulation step')
        if not math.isfinite(pre_break_delay) or pre_break_delay < 0:
            raise ValueError('pre_break_delay must be finite and nonnegative')
        if not math.isfinite(min_roll_time) or min_roll_time < 0:
            raise ValueError('min_roll_time must be finite and nonnegative')
        if not math.isfinite(settle_speed) or settle_speed < 0:
            raise ValueError('settle_speed must be finite and nonnegative')
        if not math.isfinite(ball_scale) or not (0.5 <= float(ball_scale) <= 2.0):
            raise ValueError('ball_scale must be in [0.5, 2.0]')
        self.random = random.Random(seed)
        self.shot_interval = shot_interval
        self.mode = mode
        self.replay_duration = replay_duration
        self.pre_break_delay = pre_break_delay
        self.min_roll_time = min_roll_time
        self.settle_speed = settle_speed
        self.ball_scale = float(ball_scale)
        self.table_mode = _resolve_table_mode(table_mode, self.ball_scale)
        self._use_canonical_table = (self.table_mode == 'pocketed')
        self.pockets_enabled = self._use_canonical_table
        self.ball_r = R if self._use_canonical_table else R * self.ball_scale
        self.ball_d = D if self._use_canonical_table else 2.0 * self.ball_r
        self._box_xmax = LENGTH / 2.0 - self.ball_r
        self._box_ymax = WIDTH / 2.0 - self.ball_r
        self.time = 0.
        self.shots = 0
        self.break_count = 0
        self.racks = 1
        self.paused = False
        self.phase = 'ready'
        self._break_started_at = None
        self.pocketed = []
        self._reset_rack()
        self.next_shot = self.pre_break_delay if mode == 'break_replay' else .5

    def _reset_rack(self):
        if self._use_canonical_table:
            self.balls = [LiveBall(ball.x, ball.y) for ball in rack()]
        else:
            self.balls = _scaled_rack(self.ball_r)
        self.pocketed.clear()
        self.break_pending = True
        self.phase = 'ready'
        self._break_started_at = None

    def _max_rolling_speed(self):
        return max((math.hypot(b.vx, b.vy) for b in self.balls if b.rolling), default=0.)

    def _should_rerack(self):
        if self.mode != 'break_replay' or self.phase != 'rolling' or self._break_started_at is None:
            return False
        elapsed = self.time - self._break_started_at
        if elapsed >= self.replay_duration - EPS:
            return True
        if elapsed >= self.min_roll_time - EPS and self._max_rolling_speed() <= self.settle_speed:
            return True
        return False

    def _rerack_for_replay(self):
        self._reset_rack()
        self.racks += 1
        self.next_shot = self.time + self.pre_break_delay

    def trigger_break(self):
        self._reset_rack()
        self.racks += 1
        self.next_shot = self.time

    def set_mode(self, mode):
        if mode not in VALID_MODES:
            raise ValueError(f'mode must be one of {VALID_MODES}')
        if mode == self.mode:
            return
        self.mode = mode
        if mode == 'break_replay':
            if self.break_pending:
                self.phase = 'ready'
                self._break_started_at = None
                self.next_shot = self.time + self.pre_break_delay
            else:
                self.phase = 'rolling'
                self._break_started_at = self.time
                self.next_shot = math.inf
        else:
            if self.break_pending:
                self.phase = 'ready'
                self.next_shot = self.time + min(self.pre_break_delay, self.shot_interval)
            else:
                self.phase = 'rolling'
                self.next_shot = self.time + self.shot_interval

    def snapshot(self):
        return dict(
            time=self.time,
            shots=self.shots,
            racks=self.racks,
            break_count=self.break_count,
            mode=self.mode,
            phase=self.phase,
            paused=self.paused,
            pocketed=self.pocketed.copy(),
            balls=[[i, b.x, b.y, b.z, b.vx, b.vy] for i, b in enumerate(self.balls) if not b.removed],
            quats=[[i, b.q[0], b.q[1], b.q[2], b.q[3]] for i, b in enumerate(self.balls) if not b.removed],
        )

    def _clear_line(self, x, y, tx, ty, *ignored):
        dx, dy = tx-x, ty-y
        length2 = dx*dx + dy*dy
        if length2 <= EPS:
            return False
        clear_d2 = (self.ball_d + 1e-4) ** 2
        for i, ball in enumerate(self.balls):
            if i in ignored or not ball.rolling:
                continue
            u = max(0., min(1., ((ball.x-x)*dx + (ball.y-y)*dy) / length2))
            if (x+dx*u-ball.x)**2 + (y+dy*u-ball.y)**2 < clear_d2:
                return False
        return True

    def _target(self, cue):
        targets = [(i, b) for i, b in enumerate(self.balls) if i and b.rolling]
        if self.pockets_enabled:
            best = None
            for i, ball in targets:
                for pocket in POCKETS:
                    dx, dy = pocket.x-ball.x, pocket.y-ball.y
                    reach = math.hypot(dx, dy)
                    if reach <= EPS:
                        continue
                    nx, ny = dx/reach, dy/reach
                    tx, ty = ball.x-self.ball_d*nx, ball.y-self.ball_d*ny
                    cx, cy = tx-cue.x, ty-cue.y
                    run = math.hypot(cx, cy)
                    if run <= EPS or abs(tx) >= LENGTH/2-self.ball_r or abs(ty) >= WIDTH/2-self.ball_r:
                        continue
                    alignment = (cx*nx + cy*ny)/run
                    if (alignment < .42 or not self._clear_line(cue.x, cue.y, tx, ty, 0, i) or
                            not self._clear_line(ball.x, ball.y, pocket.x, pocket.y, 0, i)):
                        continue
                    score = (run + reach) / alignment
                    if best is None or score < best[0]:
                        best = score, tx, ty
            if best is not None:
                return best[1], best[2]
        if targets:
            _, ball = min(targets, key=lambda target: (target[1].x-cue.x)**2 + (target[1].y-cue.y)**2)
            return ball.x, ball.y
        return 0., 0.

    def _strike(self):
        cue = self.balls[0]
        if not any(not ball.removed for ball in self.balls[1:]):
            self._reset_rack()
            self.racks += 1
            cue = self.balls[0]
        if cue.pocket is not None and not cue.removed:
            return
        if cue.removed:
            # Try the head spot first, then nearby unoccupied points on the cloth.
            spots = ((dx*self.ball_d, dy*self.ball_d) for dx in range(-20, 21) for dy in range(-9, 10))
            for x, y in ((-LENGTH/4, 0.), *spots):
                if all(b.removed or b.z <= -self.ball_r or math.hypot(b.x-x, b.y-y) > self.ball_d+1e-4
                       for b in self.balls[1:]):
                    cue = self.balls[0] = LiveBall(x, y, z=self.ball_r)
                    break
            else:
                return
        if self.break_pending:
            if self.mode == 'break_replay':
                x = self.balls[1].x
                y = self.random.uniform(-.015, .017)
                speed = self.random.uniform(5.5, 6.1)
            else:
                x, y = self.balls[1].x, .012 + self.random.uniform(-.003, .003)
                speed = SHOT_SPEED
            self.break_pending = False
            self.break_count += 1
            self._break_started_at = self.time
        else:
            x, y = self._target(cue)
            speed = 3.4
        dx, dy = x-cue.x, y-cue.y
        distance = math.hypot(dx, dy)
        if distance <= EPS:
            dx, dy, distance = 1., 0., 1.
        nx, ny = dx/distance, dy/distance
        before = math.hypot(cue.vx, cue.vy)
        after = max(speed, before+.25)
        forward = cue.vx*nx + cue.vy*ny
        impulse = math.sqrt(max(0., after**2 - before**2 + forward**2)) - forward
        cue.vx += impulse*nx
        cue.vy += impulse*ny
        self.shots += 1
        self.phase = 'rolling'

    def _fall(self, index, ball, dt):
        ball.z += (ball.vz - .5*GRAVITY*dt)*dt
        ball.vz -= GRAVITY*dt
        if ball.z <= self.ball_r-POCKET_FLOOR:
            ball.removed = True
            self.pocketed.append(index)

    def _step(self, dt):
        rolling = [(index, ball) for index, ball in enumerate(self.balls) if ball.rolling]
        speed_x = speed_y = 0.
        for _, ball in rolling:
            speed = math.hypot(ball.vx, ball.vy)
            if speed:
                scale = max(0., 1.-DRAG*dt/speed)
                ball.vx *= scale
                ball.vy *= scale
                speed_x = max(speed_x, abs(ball.vx))
                speed_y = max(speed_y, abs(ball.vy))
        remaining = dt
        ball_r = self.ball_r
        ball_d = self.ball_d
        canonical_table = self._use_canonical_table
        box_xmax = self._box_xmax
        box_ymax = self._box_ymax
        # A falling ball occupies a shrinking horizontal cross-section as
        # seen by balls on the cloth. Its centre stays inside the opening.
        falling = [(b, math.sqrt(ball_d*ball_d - (ball_r-b.z)**2)) for b in self.balls
                   if b.pocket is not None and not b.removed and b.z > -ball_r]
        for _ in range(512):
            if remaining <= EPS:
                return
            best, event = remaining, None
            # Two balls can close by at most twice the speed bound on
            # each axis. Contacts can raise the bound during this step.
            max_x = ball_d + 2*remaining*speed_x + EPS
            max_y = ball_d + 2*remaining*speed_y + EPS
            earlier = []
            moving_earlier = []
            for index, b in rolling:
                x, y, vx, vy = b.x, b.y, b.vx, b.vy
                moving = vx != 0. or vy != 0.
                reach_y = abs(y) + abs(vy)*best
                if canonical_table:
                    if moving and (reach_y >= CUSHION_CLEAR_Y or abs(x) + abs(vx)*best >= CUSHION_CLEAR_X):
                        time, normal = _cushion_hit(b, best)
                        if time < best:
                            best, event = time, (index, 'rail', normal)
                    if reach_y >= POCKET_CLEAR_Y:
                        for pocket in POCKETS:
                            time = pocket.entry(b, best)
                            if time < best:
                                best, event = time, (index, 'pocket', pocket)
                else:
                    if moving and (reach_y >= box_ymax - EPS or abs(x) + abs(vx)*best >= box_xmax - EPS):
                        time, normal = _box_cushion_hit(b, best, box_xmax, box_ymax)
                        if time < best:
                            best, event = time, (index, 'rail', normal)
                if moving:
                    for other, radius in falling:
                        time = _swept_circle(x-other.x, y-other.y, vx, vy, radius, best)
                        if time < best:
                            best, event = time, (index, 'falling', other)
                left, right = x-max_x, x+max_x
                bottom, top = y-max_y, y+max_y
                # Two stationary balls cannot approach. Both lists keep ball order.
                for a in earlier if moving else moving_earlier:
                    ax = a.x
                    if ax < left or ax > right:
                        continue
                    ay = a.y
                    if ay < bottom or ay > top:
                        continue
                    time = _swept_circle(x-ax, y-ay, vx-a.vx, vy-a.vy, ball_d, best)
                    if time < best:
                        best, event = time, (index, 'ball', a)
                earlier.append(b)
                if moving:
                    moving_earlier.append(b)
            for i, ball in enumerate(self.balls):
                if ball.rolling:
                    dx = ball.vx * best
                    dy = ball.vy * best
                    ball.x += dx
                    ball.y += dy
                    ball.q = _q_roll_step(ball.q, dx, dy, ball_r)
                elif not ball.removed:
                    self._fall(i, ball, best)
            remaining -= best
            if event is None:
                return
            index, kind, detail = event
            ball = self.balls[index]
            if kind == 'rail':
                _bounce(ball, *detail, RAIL_E)
            elif kind == 'pocket':
                rolling.remove((index, ball))
                ball.pocket = detail
                ball.vx = ball.vy = 0.
                falling.append((ball, ball_d))
            elif kind == 'falling':
                dx, dy = ball.x-detail.x, ball.y-detail.y
                distance = math.hypot(dx, dy)
                if distance > EPS:
                    _bounce(ball, dx/distance, dy/distance, BALL_E)
            else:
                other = detail
                dx, dy = ball.x-other.x, ball.y-other.y
                distance = math.hypot(dx, dy)
                if distance > EPS:
                    nx, ny = dx/distance, dy/distance
                else:
                    rvx, rvy = ball.vx-other.vx, ball.vy-other.vy
                    rv = math.hypot(rvx, rvy)
                    nx, ny = (rvx/rv, rvy/rv) if rv > EPS else (1.0, 0.0)
                speed = (ball.vx-other.vx)*nx + (ball.vy-other.vy)*ny
                kick = -.5*(1+BALL_E)*speed
                ball.vx += kick*nx
                ball.vy += kick*ny
                other.vx -= kick*nx
                other.vy -= kick*ny
                speed_x = max(speed_x, abs(other.vx))
                speed_y = max(speed_y, abs(other.vy))
            speed_x = max(speed_x, abs(ball.vx))
            speed_y = max(speed_y, abs(ball.vy))
        raise RuntimeError('live pool contacts did not converge')

    def advance(self, dt):
        if not math.isfinite(dt) or dt < 0:
            raise ValueError('time step must be finite and nonnegative')
        if self.paused or dt == 0:
            return
        until = self.time + dt
        if self.mode == 'continuous':
            while self.time < until:
                if self.next_shot <= self.time:
                    cue = self.balls[0]
                    if cue.pocket is not None and not cue.removed:
                        self.next_shot = self.time + STEP
                    else:
                        self._strike()
                        self.next_shot += self.shot_interval
                end = min(until, self.time + STEP, self.next_shot)
                self._step(end-self.time)
                self.time = end
            return

        while self.time < until:
            if self.phase == 'rolling' and self._should_rerack():
                self._rerack_for_replay()
            if self.phase == 'ready' and self.next_shot <= self.time + EPS:
                self._strike()
                self.next_shot = math.inf
            if until - self.time <= EPS:
                self.time = until
                break
            if self.phase == 'ready':
                horizon = self.next_shot
            else:
                horizon = (self._break_started_at + self.replay_duration
                           if self._break_started_at is not None else math.inf)
            end = min(until, self.time + STEP, horizon)
            if end <= self.time:
                end = min(until, self.time + STEP)
            self._step(end-self.time)
            self.time = end
            if self.phase == 'rolling' and self._should_rerack():
                self._rerack_for_replay()
