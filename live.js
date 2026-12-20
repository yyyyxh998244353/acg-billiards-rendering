const $ = id => document.getElementById(id);
const canvas = $('table');
const quality = $('quality');
const BALL_COUNT = 16;
const TAU = Math.PI * 2;
const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));
const palette = ['#f3efe1', '#dfd0a9', '#bf8255', '#aeb6bf', '#9475ad', '#844222', '#b6dfd9', '#873738',
  '#161a1c', '#df9a32', '#397da6', '#c7a55a', '#3764ab', '#6f6a65', '#9ab683', '#b7bec5'];
const ballColor = id => palette[id];

const GLASS_CLEAR = 6, GLASS_AMBER = 9;
const LAMP_HALF_SIZE = [0.72, 0.26];
const POINT_HALF_SIZE = [0.04, 0.04];

const CAMERA_PRESETS = {
  overview: {
    label: '斜俯视全景',
    target: [0.02, 0.08, 0.08],
    yaw: 0.04,
    pitch: 0.56,
    distance: 2.86,
    fov: 38,
  },
  closeup: {
    label: '低机位质感特写',
    target: [0.64, 0.03, 0.035],
    yaw: -0.58,
    pitch: 0.22,
    distance: 0.88,
    fov: 34,
  },
  glass: {
    label: '玻璃折射与焦散',
    target: [0.76, -0.02, 0.03],
    yaw: 0.42,
    pitch: 0.34,
    distance: 0.74,
    fov: 30,
  },
  alpha: {
    label: '屏风 Alpha 阴影',
    target: [0.70, 0.62, 0.09],
    yaw: -0.34,
    pitch: 0.30,
    distance: 1.00,
    fov: 34,
  },
};

const LIGHT_PRESETS = {
  center: { lamp: [0.00, -0.15, 1.24], fill: [0.68, 1.08, 0.86] },
  left: { lamp: [-0.95, 0.15, 0.92], fill: [-1.12, -0.52, 0.82] },
  right: { lamp: [0.95, 0.42, 0.92], fill: [1.18, 1.06, 0.74] },
  low: { lamp: [0.35, -0.32, 0.68], fill: [0.74, 1.08, 0.62] },
};

function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function norm3(v) {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}
function mul4(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] = a[row] * b0 + a[4 + row] * b1 + a[8 + row] * b2 + a[12 + row] * b3;
    }
  }
  return out;
}
function makePerspective(tanHalfY, aspect, near, far) {
  const fy = 1 / tanHalfY;
  const fx = fy / aspect;
  const nf = 1 / (near - far);
  return new Float32Array([
    fx, 0, 0, 0,
    0, fy, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}
function makeLookAt(eye, target, upHint) {
  const fwd = norm3(sub3(target, eye));
  const right = norm3(cross3(fwd, upHint));
  const up = cross3(right, fwd);
  const view = new Float32Array([
    right[0], up[0], -fwd[0], 0,
    right[1], up[1], -fwd[1], 0,
    right[2], up[2], -fwd[2], 0,
    -dot3(right, eye), -dot3(up, eye), dot3(fwd, eye), 1,
  ]);
  return { view, right, up, fwd };
}

function causticVisibility(data, count, slot, radius, lightPos, halfSize = LAMP_HALF_SIZE) {
  const at = slot * 8;
  const x = data[at], y = data[at + 1], z = data[at + 2];
  if (lightPos[2] - z <= 0.08) return 0;
  const sxOff = halfSize[0] / Math.sqrt(3);
  const syOff = halfSize[1] / Math.sqrt(3);
  const inverseDiameter2 = 1 / (4 * radius * radius);
  let total = 0;
  // Four quadrature points on the emitter. At each point, project neighboring
  // spheres onto the lens aperture along rays from the emitter.
  for (let sx = -1; sx <= 1; sx += 2) {
    for (let sy = -1; sy <= 1; sy += 2) {
      const lx = lightPos[0] + sx * sxOff - x;
      const ly = lightPos[1] + sy * syOff - y;
      const lz = lightPos[2] - z;
      const inverseDistance = 1 / Math.sqrt(lx * lx + ly * ly + lz * lz);
      const nx = lx * inverseDistance, ny = ly * inverseDistance, nz = lz * inverseDistance;
      let visible = 1;
      for (let i = 0; i < count; i++) {
        if (i === slot) continue;
        const off = i * 8;
        const dx = data[off] - x, dy = data[off + 1] - y, dz = data[off + 2] - z;
        const front = dx * nx + dy * ny + dz * nz;
        if (front <= 0) continue;
        const q2 = (dx * dx + dy * dy + dz * dz - front * front) * inverseDiameter2;
        if (q2 >= 1) continue;
        const q = Math.sqrt(Math.max(0, q2));
        visible *= 1 - 2 / Math.PI * (Math.acos(q) - q * Math.sqrt(1 - q * q));
      }
      total += visible;
    }
  }
  return total * 0.25;
}

// Geometry is in metres, with the cloth at z = 0. All surfaces participate in depth testing.
const MAT = { floor: 0, cloth: 1, rubber: 2, wood: 3, trim: 4, brass: 5, sight: 6, liner: 7, lip: 8 };

function makeTable(g) {
  const vertices = [];
  function triangle(a, b, c, material) {
    const u = b.map((v, i) => v - a[i]);
    const v = c.map((n, i) => n - a[i]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const len = Math.hypot(...n);
    if (len < 1e-12) return;
    for (const p of [a, b, c]) vertices.push(...p, n[0] / len, n[1] / len, n[2] / len, material);
  }
  function cap(points, material) {
    for (let i = 2; i < points.length; i++) triangle(points[0], points[i - 1], points[i], material);
  }
  function join(a, b, material) {
    for (let i = 0; i < a.length; i++) {
      const j = (i + 1) % a.length;
      triangle(a[i], a[j], b[j], material);
      triangle(a[i], b[j], b[i], material);
    }
  }
  function roundedRect(x, y, z, radius) {
    const points = [];
    for (let corner = 0; corner < 4; corner++) {
      const cx = (corner === 0 || corner === 3 ? 1 : -1) * (x - radius);
      const cy = (corner < 2 ? 1 : -1) * (y - radius);
      for (let step = 0; step <= 8; step++) {
        const angle = (corner + step / 8) * Math.PI / 2;
        points.push([cx + radius * Math.cos(angle), cy + radius * Math.sin(angle), z]);
      }
    }
    return points;
  }
  const hx = g.length / 2, hy = g.width / 2, ox = hx + g.rail_width, oy = hy + g.rail_width;
  const points = g.cushions.flat();
  const ix = Math.max(...points.map(p => Math.abs(p[0]))) - 0.001;
  const iy = Math.max(...points.map(p => Math.abs(p[1]))) - 0.001;
  const railZ = g.radius * 1.57;
  const outer = (inset, z) => roundedRect(ox - inset, oy - inset, z, 0.06);
  const inner = (inset, z) => roundedRect(ix + inset, iy + inset, z, 0.018);
  const floorZ = -Math.max(0.25, ...g.pockets.map(p => p.depth + 0.05));
  cap([[-10, -10, floorZ], [10, -10, floorZ], [10, 10, floorZ], [-10, 10, floorZ]], MAT.floor);
  cap(outer(0.025, 0), MAT.cloth);
  // A bevel and a fine metal stringer follow the entire wooden skirt.
  const railSkirt = [[0.039, -0.14], [0.030, -0.135], [0.012, -0.070], [0.010, -0.063], [0.010, -0.060], [0.001, -0.019], [0, -0.010], [0, railZ - 0.009], [0.008, railZ]];
  const finish = [MAT.trim, MAT.wood, MAT.trim, MAT.brass, MAT.wood, MAT.trim, MAT.wood, MAT.wood];
  for (let i = 0; i < finish.length; i++) join(outer(...railSkirt[i]), outer(...railSkirt[i + 1]), finish[i]);
  join(outer(0.008, railZ), inner(0.003, railZ), MAT.wood);
  join(inner(0.003, railZ), inner(0, railZ - 0.004), MAT.wood);
  join(inner(0, railZ - 0.004), inner(0, 0.0001), MAT.wood);

  for (const outline of g.cushions) {
    let area = 0;
    for (let i = 0; i < outline.length; i++) {
      const a = outline[i], b = outline[(i + 1) % outline.length];
      area += a[0] * b[1] - a[1] * b[0];
    }
    const ccw = area > 0 ? outline : outline.slice().reverse();
    const inward = ccw.map(([x, y], i) => {
      const [bx, by] = ccw[(i + 1) % ccw.length];
      const len = Math.hypot(bx - x, by - y);
      return [(y - by) / len, (bx - x) / len];
    });
    const layer = (inset, z) => ccw.map(([x, y], i) => {
      const a = inward[(i + ccw.length - 1) % ccw.length], b = inward[i];
      const scale = inset / Math.max(0.1, 1 + a[0] * b[0] + a[1] * b[1]);
      return [x + scale * (a[0] + b[0]), y + scale * (a[1] + b[1]), z];
    });
    const foot = layer(0.009, 0.0002), nose = layer(0, g.radius * 1.18), shoulder = layer(0.002, railZ - 0.004), top = layer(0.006, railZ);
    join(foot, nose, MAT.rubber);
    join(nose, shoulder, MAT.rubber);
    join(shoulder, top, MAT.rubber);
    cap(top, MAT.rubber);
  }

  for (const p of g.pockets) {
    const endAngle = Math.acos(clamp(p.shelf / p.opening, -1, 1));
    function wall(radius, z, angle) {
      const ring = [];
      for (let i = 0; i <= 80; i++) {
        const theta = (2 * i / 80 - 1) * angle;
        const a = radius * Math.cos(theta), b = radius * Math.sin(theta);
        ring.push([p.x + a * p.dx - b * p.dy, p.y + a * p.dy + b * p.dx, z]);
      }
      return ring;
    }
    const mouth = wall(p.opening, 0, endAngle);
    const seam = wall(p.opening * 0.96, -0.016, endAngle);
    const bottom = wall(p.opening * 0.72, -p.depth, endAngle);
    join(mouth, seam, MAT.liner);
    join(seam, bottom, MAT.liner);
    cap(bottom, MAT.liner);
    join(wall(p.opening, railZ, Math.PI), wall(p.opening, 0, Math.PI), MAT.lip);
  }
  function diamond(x, y, dx, dy) {
    cap([[x + dx, y, railZ + 0.00015], [x, y + dy, railZ + 0.00015], [x - dx, y, railZ + 0.00015], [x, y - dy, railZ + 0.00015]], MAT.sight);
  }
  for (const sign of [-1, 1]) {
    for (const i of [-3, -2, -1, 1, 2, 3]) diamond(hx * i / 4, sign * (iy + oy) / 2, 0.005, 0.011);
    for (const i of [-1, 0, 1]) diamond(sign * (ix + ox) / 2, hy * i / 2, 0.011, 0.005);
  }
  return { vertices: new Float32Array(vertices), inner: [ix, iy], outer: [ox, oy], railZ };
}

function makeScreenMesh(railZ) {
  const verts = [];
  const y = 0.705, x0 = 0.42, x1 = 0.98, z0 = 0.062, z1 = 0.252;
  function pushTri(a, b, c, n, part) {
    for (const p of [a, b, c]) verts.push(p[0], p[1], p[2], n[0], n[1], n[2], part);
  }
  // Two triangles for the filigree panel (part = 0)
  pushTri([x0, y, z0], [x1, y, z0], [x1, y, z1], [0, -1, 0], 0);
  pushTri([x0, y, z0], [x1, y, z1], [x0, y, z1], [0, -1, 0], 0);
  // Two slender brass mounting posts connecting panel to far walnut rail (part = 1)
  function box(cx, cy, zb, zt, hw, hd) {
    const xA = cx - hw, xB = cx + hw, yA = cy - hd, yB = cy + hd;
    const faces = [
      [[xA, yA, zb], [xB, yA, zb], [xB, yA, zt], [xA, yA, zt], [0, -1, 0]],
      [[xB, yB, zb], [xA, yB, zb], [xA, yB, zt], [xB, yB, zt], [0, 1, 0]],
      [[xA, yB, zb], [xA, yA, zb], [xA, yA, zt], [xA, yB, zt], [-1, 0, 0]],
      [[xB, yA, zb], [xB, yB, zb], [xB, yB, zt], [xB, yA, zt], [1, 0, 0]],
    ];
    for (const [p0, p1, p2, p3, n] of faces) {
      pushTri(p0, p1, p2, n, 1);
      pushTri(p0, p2, p3, n, 1);
    }
  }
  box(x0 + 0.025, y, railZ, z0 + 0.002, 0.005, 0.005);
  box(x1 - 0.025, y, railZ, z0 + 0.002, 0.005, 0.005);
  return new Float32Array(verts);
}

function makeLightVizMeshes() {
  // Unit box [-1,1]^3 for area lamp glowing bar & frame
  const boxVerts = [];
  const faces = [
    [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]],
    [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
    [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]],
    [[-1, 1, -1], [1, 1, -1], [1, 1, 1], [-1, 1, 1]],
    [[-1, -1, -1], [-1, 1, -1], [-1, 1, 1], [-1, -1, 1]],
    [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]],
  ];
  for (const [a, b, c, d] of faces) {
    boxVerts.push(...a, ...b, ...c, ...a, ...c, ...d);
  }
  // Wireframe edges for area lamp outline & point light 3-axis crosshair
  const lampWire = new Float32Array([
    -1, -1, -1,  1, -1, -1,   1, -1, -1,  1,  1, -1,   1,  1, -1, -1,  1, -1,  -1,  1, -1, -1, -1, -1,
    -1, -1,  1,  1, -1,  1,   1, -1,  1,  1,  1,  1,   1,  1,  1, -1,  1,  1,  -1,  1,  1, -1, -1,  1,
    -1, -1, -1, -1, -1,  1,   1, -1, -1,  1, -1,  1,   1,  1, -1,  1,  1,  1,  -1,  1, -1, -1,  1,  1,
  ]);
  const crossWire = new Float32Array([
    -1, 0, 0,  1, 0, 0,
     0,-1, 0,  0, 1, 0,
     0, 0,-1,  0, 0, 1,
    -0.65,-0.65, 0,  0.65, 0.65, 0,
    -0.65, 0.65, 0,  0.65,-0.65, 0,
  ]);
  return { box: new Float32Array(boxVerts), lampWire, crossWire };
}

const header = '#version 300 es\nprecision highp float;\nprecision highp int;\n';

const pocketUniforms = `
uniform vec4 uPockets[6]; // xy, opening radius, shelf projection
uniform vec2 uDirections[6];
float slateCut(vec2 p) {
  float cut = 1.0;
  for (int i = 0; i < 6; i++) {
    vec2 d = p - uPockets[i].xy;
    cut = min(cut, max(length(d) - uPockets[i].z, uPockets[i].w - dot(d, uDirections[i])));
  }
  return cut;
}`;

const glassMaterial = `
bool glassBall(int id) { return id == ${GLASS_CLEAR} || id == ${GLASS_AMBER}; }
float glassIor(int id) { return id == ${GLASS_AMBER} ? 1.47 : 1.52; }
vec3 glassAbsorption(int id) { return id == ${GLASS_AMBER} ? vec3(0.18, 6.0, 45.0) : vec3(0.35, 0.12, 0.28); }
`;

const lightSource = `
uniform vec3 uLampPos;
uniform vec3 uFillPos;
uniform int uLightMask;
uniform int uEnvMode;
uniform vec4 uFeatures; // x: reflections, y: relief, z: glass/caustics, w: alpha screen
const vec2 lampHalfSize = vec2(${LAMP_HALF_SIZE.join(',')});
const vec2 pointHalfSize = vec2(${POINT_HALF_SIZE.join(',')});
`;

const screenCommon = `
const float SCREEN_Y = 0.705;
const vec2 SCREEN_X = vec2(0.42, 0.98);
const vec2 SCREEN_Z = vec2(0.062, 0.252);
// 3-state non-binary alpha filigree motif matching scene.h:
//   1.00 = solid frame & carved diamond ribs
//   0.65 = semi-transparent inner lattice medallion
//   0.00 = open cutouts
float screenCoverage(vec2 xz) {
  float lx = xz.x - SCREEN_X.x;
  float lz = xz.y - SCREEN_Z.x;
  float w = SCREEN_X.y - SCREEN_X.x;
  float h = SCREEN_Z.y - SCREEN_Z.x;
  if (lx < 0.0 || lz < 0.0 || lx > w || lz > h) return 0.0;
  // When feat-alpha is OFF (uFeatures.w < 0.5), render solid opaque rectangle (coverage = 1.0)
  // for honest A/B comparison against 3-state non-binary alpha filigree (matching ACG_EXTRAS_OPAQUE_MASK=1).
  if (uFeatures.w < 0.5) return 1.0;
  if (lx < 0.014 || lz < 0.014 || lx > w - 0.014 || lz > h - 0.014) return 1.0;
  float cell = 0.056;
  float u = abs(fract((lx - 0.014) / cell) - 0.5);
  float v = abs(fract((lz - 0.014) / cell) - 0.5);
  if (u + v > 0.68 || abs(u + v - 0.50) < 0.055) return 1.0;
  return (u * u + v * v < 0.032) ? 0.65 : 0.0;
}
float screenTransmittancePoint(vec3 p, vec3 lightPos) {
  float denom = lightPos.y - p.y;
  if (abs(denom) < 1e-4) return 1.0;
  float t = (SCREEN_Y - p.y) / denom;
  if (t <= 0.001 || t >= 0.999) return 1.0;
  vec2 hitXZ = mix(p.xz, lightPos.xz, t);
  return 1.0 - screenCoverage(hitXZ);
}
float screenTransmittanceArea(vec3 p) {
  if ((p.y <= SCREEN_Y && uLampPos.y + lampHalfSize.y <= SCREEN_Y) ||
      (p.y >= SCREEN_Y && uLampPos.y - lampHalfSize.y >= SCREEN_Y)) {
    return 1.0;
  }
  float vis = 0.0;
  for (int ix = -1; ix <= 1; ix++) {
    for (int iy = -1; iy <= 1; iy++) {
      vec3 sp = uLampPos + vec3(float(ix) * lampHalfSize.x * 0.52,
                                float(iy) * lampHalfSize.y * 0.52, 0.0);
      vis += screenTransmittancePoint(p, sp);
    }
  }
  return vis * (1.0 / 9.0);
}
`;

const hdrSkyCommon = `
vec3 hdrSky(vec3 dir, float roughness) {
  vec3 d = normalize(dir);
  vec3 sunDir = normalize(vec3(-0.36, 0.88, 0.26));
  vec3 warmBox = normalize(vec3(0.68, 0.42, 0.60));
  vec3 coolBox = normalize(vec3(-0.18, -0.52, 0.83));
  // Gentle horizon depression so elevated camera angles still see the glowing sunset sky behind the table.
  float hz = d.z + 0.24;
  vec3 rad;
  if (hz >= 0.0) {
    float hT = pow(1.0 - clamp(hz / 1.24, 0.0, 1.0), 2.2);
    vec3 zenith = vec3(0.06, 0.18, 0.56);
    vec3 midSky = vec3(0.28, 0.36, 0.64);
    vec3 horizon = vec3(1.52, 0.62, 0.24);
    rad = mix(mix(zenith, midSky, smoothstep(0.0, 0.55, hT)), horizon, smoothstep(0.32, 1.0, hT));
    float cs = max(0.0, dot(d, sunDir));
    float haloPow = mix(14.0, 4.0, clamp(roughness * 1.4, 0.0, 1.0));
    rad += vec3(2.2, 1.05, 0.38) * pow(cs, haloPow);
    float diskEdge = mix(0.9935, 0.955, clamp(roughness * roughness, 0.0, 1.0));
    float diskPeak = 1.0 / (1.0 + 18.0 * roughness * roughness);
    rad += vec3(34.0, 22.0, 10.0) * smoothstep(diskEdge, min(0.999, diskEdge + 0.004), cs) * diskPeak;
    float cw = max(0.0, dot(d, warmBox));
    rad += vec3(2.2, 1.45, 0.85) * smoothstep(0.90, 0.97, cw) * diskPeak;
    float cc = max(0.0, dot(d, coolBox));
    rad += vec3(0.95, 1.35, 2.2) * smoothstep(0.88, 0.96, cc) * diskPeak;
  } else {
    float gT = pow(1.0 - clamp(-hz / 0.76, 0.0, 1.0), 2.0);
    rad = mix(vec3(0.055, 0.048, 0.052), vec3(0.55, 0.28, 0.16), gT);
  }
  return rad;
}
vec3 displayColor(vec3 linear) {
  if (any(isnan(linear))) linear = vec3(0.0);
  vec3 t = max(linear, vec3(0.0));
  t /= 1.0 + t;
  return mix(12.92 * t, 1.055 * pow(t, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), t));
}
`;

const glassFocus = `
uniform vec2 uLensVisibility;
struct Focus { vec2 width; vec3 gain; };
Focus glassFocusAt(vec3 toLight, vec2 emitterHalf, float projection, float radius, int id, float strength, float gainBoost) {
  float ior = glassIor(id);
  float inverseFocalLength = 2.0 * (ior - 1.0) / (radius * ior);
  float distance = length(toLight);
  float aperture = 0.5 * (1.0 + projection - projection * distance * inverseFocalLength);
  vec2 emitter = projection * emitterHalf / (sqrt(3.0) * radius);
  vec2 slope = toLight.xy / max(0.15, toLight.z);
  vec2 width = sqrt(aperture * aperture * (1.0 + slope * slope) + emitter * emitter + 0.022);
  float reflectance = (ior - 1.0) / (ior + 1.0);
  float transmission = 1.0 - reflectance * reflectance;
  vec3 optical = transmission * transmission * exp(-glassAbsorption(id) * (2.0 * radius));
  float incidence = max(0.0, toLight.z) / max(0.15, distance);
  float visible = id == ${GLASS_AMBER} ? uLensVisibility.y : uLensVisibility.x;
  return Focus(width, optical * (gainBoost * strength * visible * incidence / (width.x * width.y)));
}
`;

const focusKernel = `
float focusDensity(float radius2) {
  return exp(-0.5 * radius2) * (1.0 - smoothstep(6.25, 9.0, radius2));
}
`;

const contactShadow = `
float shadowOpacity(vec2 contact, vec2 penumbra, vec2 penScale, float strength) {
  vec2 scaled = penumbra / penScale;
  float soft = exp(-1.18 * dot(scaled, scaled)), tight = exp(-4.2 * dot(contact, contact));
  return strength * (0.48 * soft + 0.22 * tight);
}
`;

const lighting = lightSource + screenCommon + hdrSkyCommon + `
const vec3 lampColor = vec3(6.8, 6.2, 5.4);
const vec3 fillColor = vec3(5.8, 5.2, 4.4);
float fifth(float x) { float x2 = x * x; return x2 * x2 * x; }
float textureBand(float extent) {
  return 1.0 - smoothstep(0.65, 3.1, extent);
}
float footprint(vec3 p) {
  return max(length(dFdx(p)), length(dFdy(p)));
}
vec4 relief(vec3 p, vec3 frequency, float pixel, float depth) {
  float phase = dot(p, frequency), band = textureBand(length(frequency) * pixel);
  return band * vec4(sin(phase), depth * cos(phase) * frequency);
}
vec3 reliefNormal(vec3 n, vec3 gradient) {
  return normalize(n - gradient + n * dot(n, gradient));
}
float roundedDistance(vec2 p, vec2 halfSize, float radius) {
  vec2 q = abs(p) - halfSize + radius;
  return min(max(q.x, q.y), 0.0) + length(max(q, vec2(0.0))) - radius;
}
float panel(vec2 p, vec2 center, vec2 size, float blur) {
  return 1.0 - smoothstep(-blur, blur, max(abs(p.x - center.x) - size.x, abs(p.y - center.y) - size.y));
}
vec3 directLight(vec3 p, vec3 n, float visLamp, float visFill) {
  vec3 amb = uEnvMode == 1 ? vec3(0.24, 0.20, 0.17) : vec3(0.20, 0.22, 0.21);
  vec3 total = amb * (0.72 + 0.28 * max(n.z, 0.0));
  float lampBoost = (uLightMask == 2) ? 1.28 : 0.90;
  float fillBoost = (uLightMask == 1) ? 1.48 : 0.78;
  if ((uLightMask & 2) != 0) {
    vec3 toLamp = uLampPos - p;
    float d2 = max(0.22, dot(toLamp, toLamp));
    vec3 key = toLamp * inversesqrt(d2);
    float emitterCos = clamp(key.z * 0.75 + 0.25, 0.15, 1.0);
    float diff = max(dot(n, key), 0.0) * emitterCos;
    total += vec3(1.04, 0.99, 0.91) * (2.45 * lampBoost * diff / d2) * visLamp;
  }
  if ((uLightMask & 1) != 0) {
    vec3 toFill = uFillPos - p;
    float d2 = max(0.20, dot(toFill, toFill));
    vec3 fDir = toFill * inversesqrt(d2);
    float diff = max(dot(n, fDir), 0.0);
    total += vec3(1.06, 0.96, 0.84) * (1.88 * fillBoost * diff / d2) * visFill;
  }
  return total;
}
float ggxD(float ndh, float alpha) {
  float a2 = alpha * alpha;
  float denom = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / (3.14159265 * denom * denom + 1e-5);
}
vec3 directSpecular(vec3 p, vec3 n, vec3 eye, vec3 f0, float roughness, float visLamp, float visFill) {
  float alpha = max(0.045, roughness * roughness);
  vec3 spec = vec3(0.0);
  if ((uLightMask & 2) != 0 && visLamp > 0.001) {
    vec3 r = reflect(-eye, n);
    float t = (uLampPos.z - p.z) / max(0.08, r.z);
    vec2 hit = p.xy + clamp(t, 0.0, 6.0) * r.xy;
    vec2 clamped = clamp(hit - uLampPos.xy, -lampHalfSize, lampHalfSize);
    vec3 rep = vec3(uLampPos.xy + clamped, uLampPos.z);
    vec3 toRep = rep - p;
    float d2 = max(0.25, dot(toRep, toRep));
    vec3 l = toRep * inversesqrt(d2);
    float ndl = max(dot(n, l), 0.0);
    if (ndl > 0.0) {
      vec3 h = normalize(l + eye);
      float ndh = max(dot(n, h), 0.0);
      float vdh = max(dot(eye, h), 0.0);
      vec3 F = f0 + (1.0 - f0) * fifth(1.0 - vdh);
      float D = ggxD(ndh, max(alpha, 0.10));
      spec += F * D * ndl * (0.34 / d2) * vec3(1.05, 0.99, 0.90) * visLamp;
    }
  }
  if ((uLightMask & 1) != 0 && visFill > 0.001) {
    vec3 toF = uFillPos - p;
    float d2 = max(0.20, dot(toF, toF));
    vec3 l = toF * inversesqrt(d2);
    float ndl = max(dot(n, l), 0.0);
    if (ndl > 0.0) {
      vec3 h = normalize(l + eye);
      float ndh = max(dot(n, h), 0.0);
      float vdh = max(dot(eye, h), 0.0);
      vec3 F = f0 + (1.0 - f0) * fifth(1.0 - vdh);
      float D = ggxD(ndh, alpha);
      spec += F * D * ndl * (0.28 / d2) * vec3(1.06, 0.95, 0.82) * visFill;
    }
  }
  return spec;
}
vec3 feltRadiance(vec3 p, vec3 n, vec3 eye, float pixel, vec2 play, bool cushion, bool endRail) {
  vec3 normal = n;
  float tone = 0.94;
  if (uFeatures.y > 0.5) {
    vec3 yarn = endRail ? p.yxz : p;
    vec4 warp = relief(yarn, vec3(495.0, 188.0, 240.0), pixel, 0.00036);
    vec4 weft = relief(yarn, vec3(171.0, -540.0, 260.0), pixel, 0.00028);
    vec3 slope = warp.yzw + weft.yzw;
    normal = reliefNormal(n, endRail ? slope.yxz : slope);
    float nap = 0.038 * sin(39.0 * p.x + 17.0 * p.y + 0.8 * sin(12.0 * p.y));
    tone = 0.94 + nap + 0.15 * (0.62 * warp.x + 0.38 * weft.x);
  }
  vec3 base = (cushion ? vec3(0.029, 0.205, 0.112) : vec3(0.026, 0.236, 0.139)) * tone;
  float visLamp = screenTransmittanceArea(p);
  float visFill = screenTransmittancePoint(p, uFillPos);
  vec3 light = directLight(p, normal, visLamp, visFill);
  if (!cushion) {
    vec2 edge = play - abs(p.xy);
    light *= 0.74 + 0.26 * smoothstep(-0.006, 0.055, min(edge.x, edge.y));
    float spot = 1.0 - smoothstep(0.0035, 0.0055, length(p.xy - vec2(0.5 * play.x, 0.0)));
    base = mix(base, vec3(0.48, 0.58, 0.47), spot * 0.68);
  }
  vec3 rad = base * light;
  if (uFeatures.y > 0.5) {
    float ndv = max(dot(normal, eye), 0.0);
    float sheen = pow(1.0 - ndv, 4.0) * 0.24;
    rad += vec3(0.06, 0.28, 0.16) * sheen * light;
  }
  return rad;
}
vec3 reflectedRoom(vec3 p, vec3 r, float roughness, float pixel) {
  vec3 roomEnv;
  if (uEnvMode == 1) {
    roomEnv = hdrSky(r, roughness);
  } else {
    vec3 low = mix(vec3(0.028, 0.105, 0.062), vec3(0.056, 0.036, 0.022), smoothstep(-0.72, -0.15, r.z));
    roomEnv = mix(low, vec3(0.18, 0.21, 0.20), smoothstep(-0.16, 0.55, r.z));
  }
  float peak = 1.0 / (1.0 + 4.2 * roughness * roughness);
  if ((uLightMask & 2) != 0 && r.z > 0.04 && uLampPos.z > p.z + 0.04) {
    float up = max(0.08, r.z);
    vec2 ceiling = p.xy + (uLampPos.z - p.z) * r.xy / up;
    float blur = 0.020 + (1.55 * roughness * roughness + pixel) / up;
    float key = panel(ceiling, uLampPos.xy, lampHalfSize, blur);
    float rim = panel(ceiling, uLampPos.xy + vec2(0.55, 0.48), vec2(0.38, 0.10), blur);
    roomEnv += lampColor * (key + 0.18 * rim) * peak * smoothstep(0.04, 0.20, r.z) * (uEnvMode == 1 ? 0.48 : 1.0);
  }
  if ((uLightMask & 1) != 0) {
    vec3 toFill = uFillPos - p;
    float dist = length(toFill);
    vec3 fDir = toFill / max(dist, 0.01);
    float specCos = max(0.0, dot(r, fDir));
    float tight = mix(200.0, 14.0, clamp(roughness * roughness * 2.0, 0.0, 1.0));
    float fillGlow = pow(specCos, tight) * (2.6 / (0.55 + dist * dist));
    roomEnv += fillColor * fillGlow * peak;
  }
  return roomEnv;
}
`;

const skyVert = header + `
out vec2 vNdc;
void main() {
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vNdc = pos;
  gl_Position = vec4(pos, 0.9999, 1.0);
}`;

const skyFrag = header + hdrSkyCommon + `
in vec2 vNdc;
uniform vec3 uCamRight, uCamUp, uCamFwd;
uniform float uTanHalf, uAspect;
uniform int uEnvMode;
out vec4 color;
void main() {
  vec3 dir = normalize(uCamFwd + vNdc.x * uAspect * uTanHalf * uCamRight + vNdc.y * uTanHalf * uCamUp);
  vec3 rad;
  if (uEnvMode == 1) {
    rad = hdrSky(dir, 0.02);
  } else {
    float g = clamp(dir.z * 0.8 + 0.35, 0.0, 1.0);
    rad = mix(vec3(0.012, 0.019, 0.017), vec3(0.048, 0.068, 0.062), g);
  }
  color = vec4(displayColor(rad), 1.0);
}`;

const staticVert = header + `
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in float material;
uniform mat4 uProjection;
out vec3 world, norm;
flat out int mat;
void main() {
  world = position; norm = normal; mat = int(material);
  gl_Position = uProjection * vec4(position, 1.0);
}`;

const staticFrag = header + pocketUniforms + lighting + `
in vec3 world, norm;
flat in int mat;
uniform vec2 uInner, uOuter, uPlay;
uniform vec3 uCamPos;
out vec4 color;
float woodLattice(vec2 p) {
  uvec2 k = uvec2(ivec2(p));
  uint h = k.x * 0x9e3779b9u ^ k.y * 0x85ebca6bu;
  h = (h ^ (h >> 16u)) * 0x7feb352du;
  h = (h ^ (h >> 15u)) * 0x846ca68bu;
  h ^= h >> 16u;
  return float(h >> 8u) * (2.0 / 16777216.0) - 1.0;
}
vec3 woodBand(vec2 p) {
  vec2 cell = floor(p), f = fract(p);
  vec2 weight = f * f * (3.0 - 2.0 * f), derivative = 6.0 * f * (1.0 - f);
  float a = woodLattice(cell), b = woodLattice(cell + vec2(1.0, 0.0));
  float c = woodLattice(cell + vec2(0.0, 1.0)), d = woodLattice(cell + vec2(1.0, 1.0));
  float lo = mix(a, b, weight.x), hi = mix(c, d, weight.x);
  return vec3(mix(lo, hi, weight.y), derivative.x * mix(b - a, d - c, weight.y), derivative.y * (hi - lo));
}
void main() {
  vec2 p = world.xy;
  vec3 n = normalize(norm);
  vec3 eye = normalize(uCamPos - world);
  vec3 dx = dFdx(world), dy = dFdy(world);
  float pixel = max(length(dx), length(dy));
  float visLamp = screenTransmittanceArea(world);
  float visFill = screenTransmittancePoint(world, uFillPos);
  vec3 shade = directLight(world, n, visLamp, visFill);
  vec3 rad = vec3(0.0);

  if (mat == ${MAT.floor}) {
    float distance = roundedDistance(p - vec2(0.018, -0.038), uOuter - vec2(0.023), 0.07);
    if (uEnvMode == 1 && distance > 0.85) discard;
    float penumbra = smoothstep(-0.045, 0.16, distance);
    vec3 base = vec3(0.019, 0.027, 0.024) * (0.34 + 0.66 * penumbra) / (1.0 + 0.055 * dot(p, p));
    if (uEnvMode == 1) {
      float edgeFade = smoothstep(0.35, 0.85, distance);
      vec3 skyCol = hdrSky(-eye, 0.04);
      rad = mix(base * 1.15, skyCol, edgeFade);
    } else {
      float floorVis = (uLightMask == 1) ? visFill : ((uLightMask == 2) ? visLamp : (0.55 * visLamp + 0.45 * visFill));
      rad = base * (0.72 + 0.28 * floorVis);
    }
  } else if (mat == ${MAT.cloth} || mat == ${MAT.rubber}) {
    if (mat == ${MAT.cloth} && slateCut(p) < 0.0) discard;
    bool endRail = uOuter.x - abs(p.x) < uOuter.y - abs(p.y);
    rad = feltRadiance(world, n, eye, pixel, uPlay, mat == ${MAT.rubber}, mat == ${MAT.rubber} && endRail);
  } else if (mat == ${MAT.liner} || mat == ${MAT.lip}) {
    if (mat == ${MAT.lip} && (roundedDistance(p, uInner, 0.018) < -0.0001 || roundedDistance(p, uOuter, 0.06) > 0.0001)) discard;
    float pebTone = 0.88;
    if (uFeatures.y > 0.5) {
      vec4 pebble = relief(world, vec3(495.0, -670.0, 410.0), pixel, 0.00022);
      n = reliefNormal(n, pebble.yzw);
      pebTone = 0.88 + 0.14 * pebble.x;
    }
    vec3 base = vec3(0.039, 0.027, 0.021) * pebTone * (0.28 + 0.72 * smoothstep(-0.10, 0.04, world.z));
    base += vec3(0.030, 0.022, 0.016) * fifth(1.0 - abs(dot(n, eye)));
    rad = base * directLight(world, n, visLamp, visFill);
  } else {
    float bore = 1.0;
    for (int i = 0; i < 6; i++) bore = min(bore, length(p - uPockets[i].xy) - uPockets[i].z);
    if (bore < 0.0) discard;
    if (mat == ${MAT.wood}) {
      bool endRail = uOuter.x - abs(p.x) < uOuter.y - abs(p.y);
      float along = endRail ? p.y : p.x;
      float across = endRail ? p.x : p.y;
      vec3 warp = woodBand(vec2(3.0 * along, 14.0 * across));
      float crossGrain = across + 0.42 * world.z + 0.019 * warp.x;
      float bend = 1.0 + 0.266 * warp.z;
      vec3 crossGradient = vec3(0.057 * warp.y, bend, 0.42);
      if (endRail) crossGradient = crossGradient.yxz;
      float alongExtent = endRail ? abs(dx.y) + abs(dy.y) : abs(dx.x) + abs(dy.x);
      float crossExtent = abs(dot(crossGradient, dx)) + abs(dot(crossGradient, dy));
      vec2 extent = vec2(alongExtent, crossExtent) * 6.2831853;
      float figureBand = textureBand(dot(vec2(6.0, 47.0), extent));
      float growthBand = textureBand(dot(vec2(16.0, 232.0), extent));
      float poreBand = textureBand(dot(vec2(73.0, 660.0), extent));
      float figure = figureBand > 0.0 ? figureBand * woodBand(vec2(6.0 * along, 47.0 * crossGrain)).x : 0.0;
      vec3 growth = growthBand > 0.0 ? growthBand * woodBand(vec2(16.0 * along, 232.0 * crossGrain)) : vec3(0.0);
      vec3 pores = poreBand > 0.0 ? poreBand * woodBand(vec2(73.0 * along, 660.0 * crossGrain)) : vec3(0.0);
      float rings = clamp(0.52 + 0.16 * figure + 0.27 * growth.x + 0.10 * pores.x, 0.0, 1.0);
      if (uFeatures.y > 0.5) {
        vec3 alongAxis = endRail ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 slope = 1.35 * ((0.00352 * growth.y + 0.003431 * pores.y) * alongAxis +
                             (0.05104 * growth.z + 0.03102 * pores.z) * crossGradient);
        n = reliefNormal(n, slope);
      }
      vec3 base = mix(vec3(0.046, 0.016, 0.006), vec3(0.328, 0.138, 0.052), rings);
      base = mix(vec3(0.045, 0.031, 0.023), base, smoothstep(0.021, 0.024, bore));
      vec3 lit = directLight(world, n, visLamp, visFill);
      rad = base * lit;
      if (uFeatures.x > 0.5) {
        float varnish = 0.052 + 0.948 * fifth(1.0 - max(dot(n, eye), 0.0));
        float railRough = 0.18 + 0.12 * rings;
        vec3 envRefl = reflectedRoom(world, reflect(-eye, n), railRough, pixel) * (uEnvMode == 1 ? 0.44 : 1.0);
        float activeVis = (uLightMask == 1) ? visFill : ((uLightMask == 2) ? visLamp : (0.55 * visLamp + 0.45 * visFill));
        float reflShadow = mix(0.45, 1.0, activeVis);
        rad += varnish * envRefl * reflShadow;
        rad += directSpecular(world, n, eye, vec3(0.055), railRough, visLamp, visFill);
      }
    } else if (mat == ${MAT.sight}) {
      vec3 base = vec3(0.84, 0.79, 0.60);
      rad = base * shade;
    } else if (mat == ${MAT.brass}) {
      vec3 f0 = vec3(0.78, 0.56, 0.24);
      rad = vec3(0.49, 0.32, 0.13) * shade;
      if (uFeatures.x > 0.5) {
        rad += f0 * reflectedRoom(world, reflect(-eye, n), 0.22, pixel) * 0.45;
        rad += directSpecular(world, n, eye, f0, 0.22, visLamp, visFill);
      }
    } else {
      rad = vec3(0.034, 0.025, 0.019) * shade;
    }
  }
  color = vec4(displayColor(rad), 1.0);
}`;

function makeSphere() {
  const rows = 32, cols = 48;
  const south = 1 + (rows - 1) * cols;
  const pos = new Float32Array((south + 1) * 3);
  const indices = new Uint16Array((rows - 1) * cols * 6);
  pos[2] = 1;
  pos[south * 3 + 2] = -1;

  const longitude = new Float64Array(cols * 2);
  for (let i = 0; i < cols; i++) {
    const phi = TAU * i / cols;
    longitude[i * 2] = Math.cos(phi);
    longitude[i * 2 + 1] = Math.sin(phi);
  }
  for (let j = 1; j < rows; j++) {
    const theta = Math.PI * j / rows;
    const radius = Math.sin(theta), z = Math.cos(theta);
    for (let i = 0; i < cols; i++) {
      const at = (1 + (j - 1) * cols + i) * 3;
      pos[at] = radius * longitude[i * 2];
      pos[at + 1] = radius * longitude[i * 2 + 1];
      pos[at + 2] = z;
    }
  }

  let at = 0;
  for (let j = 0; j < rows; j++) {
    const upper = 1 + (j - 1) * cols, lower = upper + cols;
    for (let i = 0; i < cols; i++) {
      const next = (i + 1) % cols;
      if (j < rows - 1) {
        indices[at++] = j === 0 ? 0 : upper + i;
        indices[at++] = lower + i;
        indices[at++] = lower + next;
      }
      if (j > 0) {
        indices[at++] = upper + i;
        indices[at++] = j === rows - 1 ? south : lower + next;
        indices[at++] = upper + next;
      }
    }
  }
  return { pos, indices };
}

const ballVert = header + `
layout(location=0) in vec3 unitNormal;
layout(location=3) in vec4 ball;
layout(location=4) in vec4 orientation;
uniform mat4 uProjection;
uniform float uRadius;
out vec3 norm, world, local;
flat out vec3 center;
flat out vec4 rotation;
flat out int number;
void main() {
  norm = unitNormal; world = ball.xyz + norm * uRadius; number = int(ball.w);
  center = ball.xyz; rotation = orientation;
  vec3 q = -orientation.xyz;
  local = norm + 2.0 * cross(q, cross(q, norm) + orientation.w * norm);
  gl_Position = uProjection * vec4(world, 1.0);
}`;

const ballFrag = header + pocketUniforms + glassMaterial + lighting + glassFocus + focusKernel + contactShadow + `
in vec3 norm, world, local;
flat in vec3 center;
flat in vec4 rotation;
flat in int number;
uniform vec3 uCamPos;
uniform float uRadius;
uniform float uPocketDepth;
uniform vec2 uPlay, uOuter;
uniform int uBallCount;
uniform vec4 uBalls[${BALL_COUNT * 2}];
uniform sampler2D uNumbers;
out vec4 color;

struct Finish { vec3 base, f0, slope; float roughness; float clearcoat; };
Finish ballFinish(int id, vec3 p, float pixel) {
  vec3 base = vec3(0.0), f0 = vec3(0.044), slope = vec3(0.0);
  float roughness = 0.18;
  float clearcoat = 0.0;
  vec4 grain;
  switch (id) {
    case 0:
      base = mix(vec3(0.88, 0.83, 0.69), vec3(0.48, 0.046, 0.041),
        smoothstep(0.993 - 0.14 * pixel, 0.994 + 0.14 * pixel, max(abs(p.x), max(abs(p.y), abs(p.z)))));
      roughness = 0.14; clearcoat = 0.92;
      break;
    case 1:
      grain = relief(p, vec3(29.0, 37.0, 53.0), pixel, 0.00024 / uRadius);
      base = vec3(0.89, 0.78, 0.58) * (0.91 + 0.08 * grain.x);
      roughness = 0.46 + 0.10 * grain.x; slope = grain.yzw; clearcoat = 0.55;
      break;
    case 2:
      f0 = vec3(0.955, 0.614, 0.358); roughness = 0.12;
      break;
    case 3:
      grain = relief(p, vec3(5.0, 24.0, 69.0), pixel, 0.000095 / uRadius);
      f0 = vec3(0.65, 0.70, 0.76); roughness = 0.22 + 0.06 * grain.x; slope = grain.yzw;
      break;
    case 4: {
      float phase = 13.0 * (p.y + 0.21 * sin(8.0 * p.z) + 0.07 * sin(17.0 * p.x));
      float vein = 1.0 - abs(sin(phase));
      vein *= vein; vein *= vein; vein *= vein;
      vein = mix(0.0714, vein, textureBand(68.0 * pixel));
      grain = relief(p, vec3(13.0, 47.0, -24.0), pixel, 0.00018 / uRadius);
      base = mix(vec3(0.64, 0.53, 0.78), vec3(0.18, 0.104, 0.31), vein);
      roughness = 0.36 + 0.10 * grain.x; slope = grain.yzw; clearcoat = 0.72;
      break;
    }
    case 5: {
      float bend = 2.8 * sin(3.76 * p.x + 1.54 * p.z) + 1.5 * sin(9.17 * p.x + 3.71 * p.y);
      float rings = sin(51.0 * p.z + 31.0 * p.y + bend) * textureBand(80.0 * pixel);
      float pores = sin(127.0 * p.z + 65.0 * p.y + 2.3 * bend) * textureBand(175.0 * pixel);
      grain = relief(p, vec3(12.0, 30.0, 76.0), pixel, 0.00011 / uRadius);
      base = mix(vec3(0.085, 0.027, 0.008), vec3(0.57, 0.24, 0.067), 0.53 + 0.27 * rings + 0.12 * pores);
      roughness = 0.22 + 0.04 * grain.x; slope = grain.yzw; clearcoat = 0.85;
      break;
    }
    case 7: {
      grain = relief(p, vec3(52.0, 24.0, 34.0), pixel, 0.00028 / uRadius);
      vec4 pebble = relief(p, vec3(-32.0, 51.0, 21.0), pixel, 0.00021 / uRadius);
      base = vec3(0.48, 0.047, 0.034) * (0.85 + 0.08 * grain.x + 0.07 * pebble.x);
      roughness = 0.68 + 0.07 * grain.x; slope = grain.yzw + pebble.yzw; clearcoat = 0.35;
      break;
    }
    case 8:
      base = vec3(0.011, 0.014, 0.016); roughness = 0.13; clearcoat = 0.96;
      break;
    case 10:
      grain = relief(p, vec3(0.0, 53.0, 3.0), pixel, 0.00018 / uRadius);
      f0 = vec3(0.085, 0.42, 0.70); roughness = 0.20 + 0.07 * grain.x; slope = grain.yzw;
      break;
    case 11:
      grain = relief(p, vec3(42.0, 4.0, 54.0), pixel, 0.00007 / uRadius);
      f0 = vec3(0.92, 0.70, 0.34); roughness = 0.25 + 0.05 * grain.x; slope = grain.yzw;
      break;
    case 12:
      grain = relief(p, vec3(37.0, 30.0, -49.0), pixel, 0.00016 / uRadius);
      base = mix(vec3(0.014, 0.05, 0.32), vec3(0.09, 0.35, 0.73), 0.43 + 0.35 * grain.x);
      roughness = 0.16 + 0.08 * grain.x; slope = grain.yzw; clearcoat = 0.90;
      break;
    case 13: {
      grain = relief(p, vec3(56.0, 31.0, 47.0), pixel, 0.00028 / uRadius);
      vec4 pebble = relief(p, vec3(-31.0, 35.0, 44.0), pixel, 0.00021 / uRadius);
      base = vec3(0.24, 0.23, 0.22) * (0.52 + 0.28 * grain.x + 0.13 * pebble.x);
      roughness = 0.72 + 0.11 * grain.x; slope = grain.yzw + pebble.yzw; clearcoat = 0.25;
      break;
    }
    case 14:
      grain = relief(p, vec3(22.0, 41.0, -16.0), pixel, 0.00010 / uRadius);
      base = mix(vec3(0.12, 0.40, 0.20), vec3(0.61, 0.82, 0.54), 0.56 + 0.35 * grain.x);
      roughness = 0.22 + 0.06 * grain.x; slope = grain.yzw; clearcoat = 0.88;
      break;
    default:
      grain = relief(p, vec3(0.0, 39.0, 0.0), pixel, 0.00010 / uRadius);
      f0 = vec3(0.84, 0.86, 0.90); roughness = 0.08 + 0.03 * grain.x; slope = grain.yzw;
      break;
  }
  if (uFeatures.y < 0.5) slope = vec3(0.0);
  return Finish(base, f0, slope, roughness, clearcoat);
}

// Secondary-ray shading (non-recursive) used inside throughScene().
vec3 shadeOpaqueSecondary(Finish finish, vec3 p, vec3 n, vec3 eye, float pixel) {
  vec3 lit = directLight(p, n, 1.0, 1.0);
  if (uFeatures.x < 0.5) {
    vec3 fallbackDiff = max(finish.base, finish.f0 * 0.45);
    return fallbackDiff * lit;
  }
  vec3 fresnel = finish.f0 + (1.0 - finish.f0) * fifth(1.0 - max(dot(n, eye), 0.0));
  vec3 mirror = reflectedRoom(p, reflect(-eye, n), finish.roughness, pixel);
  vec3 spec = directSpecular(p, n, eye, finish.f0, finish.roughness, 1.0, 1.0);
  return finish.base * lit * (1.0 - fresnel) + mirror * fresnel + spec;
}

// Reduced static geometry + all spheres for secondary reflection/refraction rays.
vec3 throughScene(vec3 origin, vec3 ray, float pixel, int from, vec3 fromCenter, out int glassHit, out vec3 hitPoint) {
  const float farClip = 8.0;
  float closest = farClip;
  int surface = 0;
  vec3 normal = vec3(0.0, 0.0, 1.0);
  float railZ = 1.57 * uRadius;
  if (ray.z < -0.001 && origin.z >= railZ) {
    float distance = (railZ - origin.z) / ray.z;
    vec2 p = origin.xy + distance * ray.xy;
    if (roundedDistance(p, uOuter - 0.008, 0.06) <= 0.0 && any(greaterThan(abs(p), uPlay))) {
      bool bore = false;
      for (int i = 0; i < 6; i++) bore = bore || length(p - uPockets[i].xy) < uPockets[i].z;
      if (!bore && distance < closest) { closest = distance; surface = 3; }
    }
  }
  for (int axis = 0; axis < 2; axis++) {
    if (abs(ray[axis]) < 0.001 || abs(origin[axis]) > uPlay[axis]) continue;
    float side = sign(ray[axis]);
    float distance = (side * uPlay[axis] - origin[axis]) / ray[axis];
    vec3 p = origin + distance * ray;
    if (distance >= 0.0 && distance < closest && abs(p[1 - axis]) < uPlay[1 - axis] &&
        p.z >= 0.0 && p.z <= railZ && slateCut(p.xy) >= 0.0) {
      closest = distance; surface = 2;
      normal = axis == 0 ? vec3(-side, 0.0, 0.0) : vec3(0.0, -side, 0.0);
    }
  }
  if (ray.z < -0.001) {
    float distance = max(0.0, -origin.z / ray.z);
    vec2 p = origin.xy + distance * ray.xy;
    if (distance < closest && roundedDistance(p, uOuter - 0.025, 0.06) <= 0.0) {
      if (origin.z >= 0.0 && slateCut(p) >= 0.0) {
        closest = distance; surface = 1; normal = vec3(0.0, 0.0, 1.0);
      } else {
        for (int i = 0; i < 6; i++) {
          vec4 pocket = uPockets[i];
          vec2 delta = p - pocket.xy;
          if (dot(delta, delta) > pocket.z * pocket.z || dot(delta, uDirections[i]) < pocket.w) continue;
          float bottom = max(distance, (-uPocketDepth - origin.z) / ray.z);
          float taper = 0.28 * pocket.z / uPocketDepth;
          float width = pocket.z + taper * (origin.z + distance * ray.z);
          float dr = taper * ray.z;
          float a = dot(ray.xy, ray.xy) - dr * dr;
          float b = dot(delta, ray.xy) - width * dr;
          float c = min(0.0, dot(delta, delta) - width * width);
          float root = sqrt(max(0.0, b * b - a * c));
          float wall = b > 0.0 ? -c / max(1e-8, b + root) : (a > 1e-8 ? (root - b) / a : farClip);
          float liner = distance + wall;
          float hit = min(liner, bottom);
          if (hit < closest) {
            closest = hit; surface = 4;
            normal = liner < bottom ? normalize(vec3(-delta - wall * ray.xy, taper * width)) : vec3(0.0, 0.0, 1.0);
          }
          break;
        }
      }
    }
  }
  int ballIndex = -1;
  for (int i = 0; i < uBallCount; i++) {
    vec4 ball = uBalls[2 * i];
    int id = int(ball.w);
    if (id == number || id == from) continue;
    vec3 delta = ball.xyz - origin;
    float projected = dot(delta, ray);
    if (projected <= 0.0 || projected >= closest + uRadius) continue;
    vec3 perpendicular = delta - projected * ray;
    float span = uRadius * uRadius - dot(perpendicular, perpendicular);
    if (span < 0.0) continue;
    float distance = projected - sqrt(span);
    if (distance > 0.0001 && distance < closest) { closest = distance; ballIndex = i; }
  }
  hitPoint = origin + closest * ray;
  glassHit = -1;
  if (ballIndex >= 0) {
    vec4 ball = uBalls[2 * ballIndex], q = uBalls[2 * ballIndex + 1];
    int id = int(ball.w);
    if (glassBall(id)) {
      glassHit = ballIndex;
      return vec3(0.0);
    }
    vec3 n = normalize(hitPoint - ball.xyz), v = -q.xyz;
    vec3 localNormal = n + 2.0 * cross(v, cross(v, n) + q.w * n);
    float localPixel = pixel / uRadius;
    Finish finish = ballFinish(id, localNormal, localPixel);
    if (id == 8) {
      float badge = smoothstep(0.892, 0.898, abs(localNormal.z));
      vec2 stamp = clamp(0.5 + vec2(sign(localNormal.z) * localNormal.x, -localNormal.y) / 0.89, 0.005, 0.995);
      float ink = texture(uNumbers, stamp).a;
      finish.base = mix(finish.base, mix(vec3(0.91, 0.87, 0.73), vec3(0.009, 0.012, 0.012), ink), badge);
    }
    vec3 slope = finish.slope + 2.0 * cross(q.xyz, cross(q.xyz, finish.slope) + q.w * finish.slope);
    return shadeOpaqueSecondary(finish, hitPoint, reliefNormal(n, slope), -ray, localPixel);
  }
  if (surface == 1 || surface == 2) {
    vec3 felt = feltRadiance(hitPoint, normal, -ray, pixel, uPlay, surface == 2, abs(normal.x) > 0.5);
    if (surface == 1 && fromCenter.z > 0.0 && glassBall(from) && uFeatures.z > 0.5) {
      vec3 activeLight = ((uLightMask & 2) != 0) ? uLampPos : uFillPos;
      vec2 activeHalf = ((uLightMask & 2) != 0) ? lampHalfSize : pointHalfSize;
      vec3 toLamp = activeLight - fromCenter;
      float dz = max(0.18, toLamp.z);
      float projection = fromCenter.z / dz;
      vec2 contact = (hitPoint.xy - fromCenter.xy) / uRadius;
      vec2 penumbra = contact + projection * toLamp.xy / uRadius;
      float shadow = shadowOpacity(contact, penumbra, vec2(1.0), 0.50 * smoothstep(-0.002, 0.018, fromCenter.z));
      Focus focus = glassFocusAt(vec3(toLamp.xy, dz), activeHalf, projection, uRadius, from, smoothstep(0.0, 0.018, fromCenter.z), 0.52);
      vec2 q = penumbra / focus.width;
      vec3 lift = focus.gain * focusDensity(dot(q, q));
      felt = felt * (1.0 - shadow + lift) + shadow * vec3(0.00093, 0.00359, 0.00272);
    }
    return felt;
  }
  if (surface == 3) {
    float vl = screenTransmittanceArea(hitPoint);
    float vf = screenTransmittancePoint(hitPoint, uFillPos);
    return vec3(0.16, 0.068, 0.024) * directLight(hitPoint, normal, vl, vf);
  }
  if (surface == 4) {
    float depthLight = 0.28 + 0.72 * smoothstep(-0.10, 0.04, hitPoint.z);
    return vec3(0.039, 0.027, 0.021) * directLight(hitPoint, normal, 1.0, 1.0) * depthLight;
  }
  return reflectedRoom(origin, ray, 0.22, pixel / uRadius);
}

// Primary opaque ball shader with 1-bounce analytic ball-to-ball + environment + clearcoat reflections.
vec3 shadeOpaquePrimary(Finish finish, vec3 p, vec3 n, vec3 eye, float pixel, float localPixel) {
  float visLamp = screenTransmittanceArea(p);
  float visFill = screenTransmittancePoint(p, uFillPos);
  vec3 lit = directLight(p, n, visLamp, visFill);
  if (uFeatures.x < 0.5) {
    vec3 fallbackDiff = max(finish.base, finish.f0 * 0.55);
    return fallbackDiff * lit;
  }
  float ndv = max(dot(n, eye), 0.0);
  vec3 fresnel = finish.f0 + (1.0 - finish.f0) * fifth(1.0 - ndv);
  vec3 reflDir = reflect(-eye, n);
  vec3 envRefl = reflectedRoom(p, reflDir, finish.roughness, localPixel);
  float sharpMix = 1.0 - smoothstep(0.08, 0.58, finish.roughness);
  vec3 mirror = envRefl;
  if (sharpMix > 0.02 || finish.clearcoat > 0.25) {
    int glassHit;
    vec3 hitPoint;
    vec3 secCol = throughScene(p + n * 0.0004, reflDir, pixel * 1.4, number, center, glassHit, hitPoint);
    if (glassHit >= 0) {
      vec4 gb = uBalls[2 * glassHit];
      int gid = int(gb.w);
      vec3 gn = normalize(hitPoint - gb.xyz);
      float gf = 0.06 + 0.94 * fifth(1.0 - max(dot(gn, -reflDir), 0.0));
      vec3 gTint = gid == ${GLASS_AMBER} ? vec3(0.85, 0.44, 0.08) : vec3(0.70, 0.88, 0.84);
      secCol = gTint * 0.42 + gf * reflectedRoom(hitPoint, reflect(reflDir, gn), 0.05, localPixel);
    }
    mirror = mix(envRefl, secCol, sharpMix);
    if (finish.clearcoat > 0.0) {
      float fCoat = 0.05 + 0.95 * fifth(1.0 - ndv);
      vec3 coatEnv = mix(reflectedRoom(p, reflDir, 0.06, localPixel), secCol, 0.85);
      vec3 coatSpec = directSpecular(p, n, eye, vec3(0.055), 0.08, visLamp, visFill);
      vec3 baseSpec = directSpecular(p, n, eye, finish.f0, finish.roughness, visLamp, visFill);
      vec3 baseLayer = finish.base * lit * (1.0 - fresnel) + mirror * fresnel + baseSpec;
      return baseLayer * (1.0 - 0.35 * finish.clearcoat * fCoat) +
             finish.clearcoat * (0.85 * fCoat * coatEnv + 0.90 * coatSpec);
    }
  }
  vec3 spec = directSpecular(p, n, eye, finish.f0, finish.roughness, visLamp, visFill);
  return finish.base * lit * (1.0 - fresnel) + mirror * fresnel + spec;
}

// Double-interface Snell refraction + Beer-Lambert absorption for #6 clear & #9 amber glass balls.
vec3 glassRadiance(vec3 eye, float pixel, float pocketLight) {
  vec3 incident = -eye;
  // Exact analytic ray-sphere entry hit under true perspective projection.
  vec3 oc = uCamPos - center;
  float b = dot(oc, incident);
  float c = dot(oc, oc) - uRadius * uRadius;
  float disc = max(0.0, b * b - c);
  float tHit = -b - sqrt(disc);
  vec3 entry = uCamPos + max(0.0, tHit) * incident;
  vec3 n = normalize(entry - center);

  if (uFeatures.z < 0.5) {
    // Non-refractive comparison mode when glass refraction/caustics is toggled OFF.
    vec3 tint = number == ${GLASS_AMBER} ? vec3(0.68, 0.32, 0.06) : vec3(0.62, 0.78, 0.75);
    float f = 0.06 + 0.94 * fifth(1.0 - max(dot(n, eye), 0.0));
    vec3 refl = uFeatures.x > 0.5 ? reflectedRoom(entry, reflect(incident, n), 0.06, pixel / uRadius) : vec3(0.0);
    vec3 lit = directLight(entry, n, 1.0, 1.0);
    return (tint * lit * (1.0 - f) + refl * f) * pocketLight;
  }

  vec3 ballCenter = center;
  vec3 result = vec3(0.0), throughput = vec3(1.0);
  int id = number;
  for (int i = 0; i < 2; i++) {
    float ior = glassIor(id);
    vec3 absorption = glassAbsorption(id);
    vec3 inside = refract(incident, n, 1.0 / ior);
    float ci = max(-dot(incident, n), 0.0), ct = max(-dot(inside, n), 0.0);
    float rs = (ci - ior * ct) / max(1e-5, ci + ior * ct);
    float rp = (ior * ci - ct) / max(1e-5, ior * ci + ct);
    float reflectance = 0.5 * (rs * rs + rp * rp);
    if (uFeatures.x > 0.5) {
      result += throughput * reflectance * reflectedRoom(entry, reflect(incident, n), 0.035, pixel / uRadius) * pocketLight;
      result += throughput * directSpecular(entry, n, -incident, vec3(0.045), 0.05, 1.0, 1.0) * pocketLight;
    }
    float chord = 2.0 * uRadius * ct;
    vec3 exitNormal = normalize(n + 2.0 * ct * inside);
    incident = refract(inside, -exitNormal, ior);
    if (dot(incident, incident) < 0.5 || reflectance >= 0.999) break;
    float transmittance = 1.0 - reflectance;
    throughput *= transmittance * transmittance * exp(-absorption * chord);
    pixel *= 1.4 + 1.0 / max(0.13, ci);
    int glassHit;
    vec3 behind = throughScene(ballCenter + uRadius * exitNormal, incident, pixel, id, ballCenter, glassHit, entry);
    if (glassHit < 0) return result + throughput * behind;
    vec4 next = uBalls[2 * glassHit];
    ballCenter = next.xyz; id = int(next.w);
    n = normalize(entry - ballCenter);
    pocketLight = 0.17 + 0.83 * smoothstep(-0.105, 0.008, entry.z);
  }
  return result;
}

void main() {
  vec3 n = normalize(norm), l = normalize(local);
  vec3 eye = normalize(uCamPos - world);
  float pixel = footprint(world), localPixel = footprint(l);
  float pocketLight = 0.17 + 0.83 * smoothstep(-0.105, 0.008, world.z);
  vec3 radiance;
  if (glassBall(number)) {
    radiance = glassRadiance(eye, pixel, pocketLight);
  } else {
    Finish finish = ballFinish(number, l, localPixel);
    if (number == 8) {
      float edge = max(0.003, 0.5 * localPixel);
      float badge = smoothstep(0.895 - edge, 0.895 + edge, abs(l.z));
      vec2 stamp = clamp(0.5 + vec2(sign(l.z) * l.x, -l.y) / 0.89, 0.005, 0.995);
      float ink = texture(uNumbers, stamp).a;
      finish.base = mix(finish.base, mix(vec3(0.91, 0.87, 0.73), vec3(0.009, 0.012, 0.012), ink), badge);
    }
    vec3 q = rotation.xyz;
    vec3 slope = finish.slope + 2.0 * cross(q, cross(q, finish.slope) + rotation.w * finish.slope);
    radiance = shadeOpaquePrimary(finish, world, reliefNormal(n, slope), eye, pixel, localPixel) * pocketLight;
  }
  color = vec4(displayColor(radiance), 1.0);
}`;

const shadowVert = header + glassMaterial + lightSource + `
layout(location=0) in vec2 corner;
layout(location=3) in vec4 ball;
uniform mat4 uProjection;
uniform float uRadius;
uniform int uShadowPass; // 0 = area lamp soft shadow, 1 = point fill hard shadow
out vec2 offset, worldXY;
flat out float strength;
flat out vec2 shift;
flat out vec3 ballCenter;
void main() {
  strength = smoothstep(-0.002, 0.018, ball.z);
  if (strength == 0.0) {
    gl_Position = vec4(2.0, 0.0, 0.0, 1.0);
    return;
  }
  if (glassBall(int(ball.w)) && uFeatures.z > 0.5) strength *= 0.48;
  ballCenter = ball.xyz;
  if (uShadowPass == 0) {
    float dz = max(0.18, uLampPos.z - ball.z);
    vec2 rawShift = -max(ball.z, 0.0) * (uLampPos.xy - ball.xy) / (dz * uRadius);
    float sLen = length(rawShift);
    if (sLen > 5.0) rawShift *= 5.0 / sLen;
    vec2 halfShift = 0.5 * rawShift;
    float span = 2.7 + 0.55 * length(rawShift) + 0.55 * max(lampHalfSize.x, lampHalfSize.y) * max(ball.z, 0.01) / (dz * uRadius);
    offset = corner * span;
    shift = halfShift;
    worldXY = ball.xy + (offset + halfShift) * uRadius;
    gl_Position = uProjection * vec4(worldXY, 0.00035, 1.0);
  } else {
    // Project upper tangent tip so elliptical hard shadows never clip even at low fill.z.
    float dzTop = max(0.10, uFillPos.z - (ball.z + uRadius));
    vec2 tipShift = -max(ball.z + uRadius, 0.0) * (uFillPos.xy - ball.xy) / (dzTop * uRadius);
    float sLen = length(tipShift);
    if (sLen > 18.0) tipShift *= 18.0 / sLen;
    vec2 midShift = 0.5 * tipShift;
    float span = 1.85 + 0.55 * length(tipShift);
    offset = corner * span;
    shift = midShift;
    worldXY = ball.xy + (offset + midShift) * uRadius;
    gl_Position = uProjection * vec4(worldXY, 0.00042, 1.0);
  }
}`;

const shadowFrag = header + pocketUniforms + lightSource + contactShadow + `
in vec2 offset, worldXY;
flat in float strength;
flat in vec2 shift;
flat in vec3 ballCenter;
uniform float uRadius;
uniform int uShadowPass;
out vec4 color;
void main() {
  if (slateCut(worldXY) < 0.0) discard;
  if (uShadowPass == 0) {
    float dz = max(0.18, uLampPos.z - ballCenter.z);
    vec2 penScale = max(vec2(1.0), vec2(0.85) + lampHalfSize * max(ballCenter.z, 0.01) / (dz * uRadius * 1.15));
    float weight = (uLightMask == 3) ? 0.84 : 1.06;
    float opacity = clamp(shadowOpacity(offset + shift, offset - shift, penScale, strength * weight), 0.0, 0.90);
    if (opacity < 0.002) discard;
    color = vec4(0.012, 0.044, 0.032, opacity);
  } else {
    vec3 q = vec3(worldXY, 0.0);
    vec3 toL = uFillPos - q;
    float distL = length(toL);
    vec3 d = toL / max(distL, 1e-4);
    vec3 oc = ballCenter - q;
    float proj = dot(oc, d);
    float hard = 0.0;
    if (proj > 0.0 && proj < distL) {
      float perp = sqrt(max(0.0, dot(oc, oc) - proj * proj));
      float edge = max(0.0008, 0.70 * max(length(dFdx(worldXY)), length(dFdy(worldXY))));
      hard = 1.0 - smoothstep(uRadius - edge, uRadius + edge, perp);
    }
    vec2 cOff = (worldXY - ballCenter.xy) / uRadius;
    float tight = (uLightMask == 1) ? 0.22 * exp(-4.8 * dot(cOff, cOff)) : 0.0;
    float weight = (uLightMask == 3) ? 0.56 : 0.84;
    float opacity = clamp(strength * (weight * hard + tight), 0.0, 0.92);
    if (opacity < 0.002) discard;
    color = vec4(0.007, 0.024, 0.017, opacity);
  }
}`;

const focusVert = header + glassMaterial + lightSource + glassFocus + `
layout(location=0) in vec2 corner;
layout(location=3) in vec4 ball;
uniform mat4 uProjection;
uniform float uRadius;
uniform int uFocusPass; // 0 = area lamp caustic, 1 = point fill caustic
out vec2 worldXY, offset;
flat out vec3 gain;
void main() {
  int id = int(ball.w);
  if (!glassBall(id) || ball.z <= 0.0 || uFeatures.z < 0.5) {
    gl_Position = vec4(2.0, 0.0, 0.0, 1.0);
    return;
  }
  vec3 lPos = (uFocusPass == 0) ? uLampPos : uFillPos;
  vec2 eHalf = (uFocusPass == 0) ? lampHalfSize : pointHalfSize;
  float dz = lPos.z - ball.z;
  if (dz <= 0.14) {
    gl_Position = vec4(2.0, 0.0, 0.0, 1.0);
    return;
  }
  vec3 toLight = lPos - ball.xyz;
  float projection = min(6.0, ball.z / dz);
  float boost = (uFocusPass == 0) ? 0.48 : 0.62;
  if (uLightMask == 3) boost *= 0.82;
  Focus focus = glassFocusAt(toLight, eHalf, projection, uRadius, id, smoothstep(0.0, 0.018, ball.z), boost);
  offset = corner * 3.0;
  worldXY = ball.xy - projection * toLight.xy + uRadius * focus.width * offset;
  gain = focus.gain;
  gl_Position = uProjection * vec4(worldXY, 0.00060, 1.0);
}`;

const focusFrag = header + pocketUniforms + lighting + focusKernel + `
in vec2 worldXY, offset;
flat in vec3 gain;
uniform vec2 uPlay, uOuter;
uniform vec3 uCamPos;
out vec4 color;
void main() {
  float pixel = max(length(dFdx(worldXY)), length(dFdy(worldXY)));
  float radius2 = dot(offset, offset);
  if (radius2 >= 9.0 || slateCut(worldXY) < 0.0 || roundedDistance(worldXY, uOuter - 0.025, 0.06) > 0.0) discard;
  vec3 p = vec3(worldXY, 0.0);
  vec3 eye = normalize(uCamPos - p);
  vec3 felt = feltRadiance(p, vec3(0.0, 0.0, 1.0), eye, pixel, uPlay, false, false);
  vec3 lift = displayColor(felt * (1.0 + focusDensity(radius2) * gain)) - displayColor(felt);
  color = vec4(lift, 0.0);
}`;

const screenVert = header + `
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in float part;
uniform mat4 uProjection;
out vec3 world, norm;
flat out int vPart;
void main() {
  world = position; norm = normal; vPart = int(part);
  gl_Position = uProjection * vec4(position, 1.0);
}`;

const screenFrag = header + lighting + `
in vec3 world, norm;
flat in int vPart;
uniform vec3 uCamPos;
uniform int uScreenPass; // 0 = opaque brass posts + solid 1.0 frame/ribs, 1 = translucent 0.65 tracery
out vec4 color;
void main() {
  vec3 eye = normalize(uCamPos - world);
  vec3 n = normalize(norm);
  if (vPart == 0 && dot(n, eye) < 0.0) n = -n;
  if (vPart == 1) {
    if (uScreenPass != 0) discard;
    vec3 lit = directLight(world, n, 1.0, 1.0);
    vec3 f0 = vec3(0.80, 0.58, 0.25);
    vec3 rad = vec3(0.42, 0.28, 0.12) * lit;
    if (uFeatures.x > 0.5) {
      rad += f0 * reflectedRoom(world, reflect(-eye, n), 0.22, 0.002) * 0.45;
      rad += directSpecular(world, n, eye, f0, 0.22, 1.0, 1.0);
    }
    color = vec4(displayColor(rad), 1.0);
    return;
  }
  float cov = screenCoverage(world.xz);
  if (cov < 0.01) discard;
  if (uScreenPass == 0) {
    if (cov <= 0.9) discard;
    // State 1.0: solid carved bronze-ebony frame and diamond ribs (writes Z-depth)
    vec3 lit = directLight(world, n, 1.0, 1.0);
    vec3 base = vec3(0.14, 0.095, 0.058);
    vec3 rad = base * lit;
    if (uFeatures.x > 0.5) {
      float f = 0.08 + 0.92 * fifth(1.0 - max(dot(n, eye), 0.0));
      rad += f * reflectedRoom(world, reflect(-eye, n), 0.28, 0.002) * 0.55;
      rad += directSpecular(world, n, eye, vec3(0.35, 0.25, 0.14), 0.28, 1.0, 1.0);
    }
    color = vec4(displayColor(rad), 1.0);
  } else {
    if (cov > 0.9) discard;
    // State 0.65: semi-transparent smoked inner diamond tracery
    vec3 lit = directLight(world, n, 1.0, 1.0);
    vec3 base = vec3(0.46, 0.36, 0.22);
    vec3 rad = base * (lit * 0.72 + 0.32);
    if (uFeatures.x > 0.5) {
      rad += directSpecular(world, n, eye, vec3(0.18), 0.18, 1.0, 1.0) * 0.7;
    }
    color = vec4(displayColor(rad), 0.65);
  }
}`;

const lightVizVert = header + `
layout(location=0) in vec3 position;
uniform mat4 uProjection;
uniform vec3 uCenter, uScale;
out vec3 localPos, vWorld, vNormal;
void main() {
  localPos = position;
  vNormal = position;
  vWorld = uCenter + position * uScale;
  gl_Position = uProjection * vec4(vWorld, 1.0);
}`;

const lightVizFrag = header + `
in vec3 localPos, vWorld, vNormal;
uniform vec3 uCamPos;
uniform vec3 uColor;
uniform float uAlpha;
uniform int uKind;
out vec4 color;
void main() {
  float a = uAlpha;
  vec3 col = uColor;
  if (uKind == 0) {
    float edge = max(abs(localPos.x), abs(localPos.y));
    float glow = 1.0 - smoothstep(0.55, 1.0, edge);
    col = mix(uColor * 0.75, uColor * 1.25, glow);
  } else if (uKind == 1) {
    vec3 viewDir = normalize(uCamPos - vWorld);
    float core = max(abs(dot(normalize(vNormal), viewDir)), 0.0);
    a *= pow(core, 2.5);
  }
  color = vec4(col, a);
}`;

function compileProgram(gl, vertex, fragment, names) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  const uniforms = {};
  for (const name of names) uniforms[name] = gl.getUniformLocation(program, name);
  return { program, uniforms };
}

function eightBadge(gl) {
  const sheet = document.createElement('canvas');
  sheet.width = sheet.height = 128;
  const ctx = sheet.getContext('2d');
  ctx.fillStyle = 'white'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.font = 'bold 94px Arial, sans-serif';
  ctx.fillText('8', 64, 68);
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sheet);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
}

function createRenderer(gl, g) {
  const sky = compileProgram(gl, skyVert, skyFrag, [
    'uCamRight', 'uCamUp', 'uCamFwd', 'uTanHalf', 'uAspect', 'uEnvMode',
  ]);
  const surface = compileProgram(gl, staticVert, staticFrag, [
    'uProjection', 'uCamPos', 'uPockets[0]', 'uDirections[0]', 'uInner', 'uOuter', 'uPlay',
    'uLampPos', 'uFillPos', 'uLightMask', 'uEnvMode', 'uFeatures',
  ]);
  const shadow = compileProgram(gl, shadowVert, shadowFrag, [
    'uProjection', 'uPockets[0]', 'uDirections[0]', 'uRadius',
    'uLampPos', 'uFillPos', 'uLightMask', 'uShadowPass', 'uFeatures',
  ]);
  const focus = compileProgram(gl, focusVert, focusFrag, [
    'uProjection', 'uCamPos', 'uPockets[0]', 'uDirections[0]', 'uRadius',
    'uPlay', 'uOuter', 'uLampPos', 'uFillPos', 'uLightMask', 'uEnvMode', 'uFeatures',
    'uFocusPass', 'uLensVisibility',
  ]);
  const sphere = compileProgram(gl, ballVert, ballFrag, [
    'uProjection', 'uCamPos', 'uRadius', 'uNumbers',
    'uPockets[0]', 'uDirections[0]', 'uPlay', 'uOuter', 'uPocketDepth',
    'uBallCount', 'uBalls[0]', 'uLensVisibility',
    'uLampPos', 'uFillPos', 'uLightMask', 'uEnvMode', 'uFeatures',
  ]);
  const screen = compileProgram(gl, screenVert, screenFrag, [
    'uProjection', 'uCamPos', 'uLampPos', 'uFillPos', 'uLightMask', 'uEnvMode', 'uFeatures', 'uScreenPass',
  ]);
  const lightViz = compileProgram(gl, lightVizVert, lightVizFrag, [
    'uProjection', 'uCamPos', 'uCenter', 'uScale', 'uColor', 'uAlpha', 'uKind',
  ]);

  const table = makeTable(g);
  const balls = makeSphere();
  const screenVerts = makeScreenMesh(table.railZ);
  const vizMeshes = makeLightVizMeshes();

  function vao() {
    const result = gl.createVertexArray(); gl.bindVertexArray(result); return result;
  }
  function buffer(target, data, usage = gl.STATIC_DRAW) {
    const buf = gl.createBuffer(); gl.bindBuffer(target, buf); gl.bufferData(target, data, usage); return buf;
  }
  function attr(index, size, stride, offset, divisor = 0) {
    gl.enableVertexAttribArray(index);
    gl.vertexAttribPointer(index, size, gl.FLOAT, false, stride * 4, offset * 4);
    if (divisor) gl.vertexAttribDivisor(index, divisor);
  }

  const instances = buffer(gl.ARRAY_BUFFER, BALL_COUNT * 8 * 4, gl.DYNAMIC_DRAW);
  const emptyVAO = vao();

  const staticVAO = vao();
  buffer(gl.ARRAY_BUFFER, table.vertices); attr(0, 3, 7, 0); attr(1, 3, 7, 3); attr(2, 1, 7, 6);

  const screenVAO = vao();
  buffer(gl.ARRAY_BUFFER, screenVerts); attr(0, 3, 7, 0); attr(1, 3, 7, 3); attr(2, 1, 7, 6);

  const lampBoxVAO = vao();
  buffer(gl.ARRAY_BUFFER, vizMeshes.box); attr(0, 3, 3, 0);
  const lampWireVAO = vao();
  buffer(gl.ARRAY_BUFFER, vizMeshes.lampWire); attr(0, 3, 3, 0);
  const crossWireVAO = vao();
  buffer(gl.ARRAY_BUFFER, vizMeshes.crossWire); attr(0, 3, 3, 0);
  const bulbVAO = vao();
  buffer(gl.ARRAY_BUFFER, balls.pos); attr(0, 3, 3, 0);
  buffer(gl.ELEMENT_ARRAY_BUFFER, balls.indices);

  const sphereVAO = vao();
  buffer(gl.ARRAY_BUFFER, balls.pos); attr(0, 3, 3, 0);
  buffer(gl.ELEMENT_ARRAY_BUFFER, balls.indices);
  gl.bindBuffer(gl.ARRAY_BUFFER, instances); attr(3, 4, 8, 0, 1); attr(4, 4, 8, 4, 1);

  const shadowVAO = vao();
  buffer(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1])); attr(0, 2, 2, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, instances); attr(3, 4, 8, 0, 1);

  eightBadge(gl);

  const pockets = g.pockets.flatMap(p => [p.x, p.y, p.opening, p.shelf]);
  const directions = g.pockets.flatMap(p => [p.dx, p.dy]);
  const tablePasses = [surface, shadow, focus, sphere];
  for (const pass of tablePasses) {
    gl.useProgram(pass.program);
    gl.uniform4fv(pass.uniforms['uPockets[0]'], pockets);
    gl.uniform2fv(pass.uniforms['uDirections[0]'], directions);
    if (pass !== surface) gl.uniform1f(pass.uniforms.uRadius, g.radius);
    if (pass !== shadow) {
      gl.uniform2f(pass.uniforms.uPlay, g.length / 2, g.width / 2);
      gl.uniform2fv(pass.uniforms.uOuter, table.outer);
    }
  }
  gl.useProgram(surface.program);
  gl.uniform2fv(surface.uniforms.uInner, table.inner);
  gl.useProgram(sphere.program);
  gl.uniform1i(sphere.uniforms.uNumbers, 0);
  gl.uniform1f(sphere.uniforms.uPocketDepth, g.pockets[0].depth);

  gl.enable(gl.DEPTH_TEST);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0.06, 0.09, 0.08, 1);

  const dims = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
  const maxBuffer = gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);
  let oldWidth = 0, oldHeight = 0, oldClientWidth = 0, oldClientHeight = 0, aspect = 1.9;
  const lastDrawn = new Float32Array(BALL_COUNT * 8);
  const lensVisLamp = new Float32Array([1, 1]);
  const lensVisFill = new Float32Array([1, 1]);
  let lastDrawnCount = -1;
  let sceneDirty = true;

  const scenePrograms = [surface, shadow, focus, sphere, screen];
  const projPrograms = [surface, shadow, focus, sphere, screen, lightViz];

  function resize() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return false;
    const scale = Math.min(devicePixelRatio * Number(quality.value), dims[0] / width, dims[1] / height, maxBuffer / width, maxBuffer / height);
    const w = Math.max(1, Math.round(width * scale)), h = Math.max(1, Math.round(height * scale));
    const bufferChanged = w !== oldWidth || h !== oldHeight;
    if (!bufferChanged && width === oldClientWidth && height === oldClientHeight) return false;
    oldClientWidth = width; oldClientHeight = height;
    aspect = width / height;
    if (bufferChanged) {
      oldWidth = w; oldHeight = h; canvas.width = w; canvas.height = h;
      const dw = gl.drawingBufferWidth, dh = gl.drawingBufferHeight;
      gl.viewport(0, 0, dw, dh);
      $('resolution').textContent = `${dw} × ${dh}`;
    }
    sceneDirty = true;
    return true;
  }

  function applyCamera(cam) {
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const sy = Math.sin(cam.yaw), cy = Math.cos(cam.yaw);
    const camPos = [
      cam.target[0] + cam.distance * cp * sy,
      cam.target[1] - cam.distance * cp * cy,
      Math.max(0.055, cam.target[2] + cam.distance * sp),
    ];
    const baseTan = Math.tan((cam.fov * Math.PI / 180) * 0.5);
    const tanHalfY = aspect < 1.5 ? baseTan * (1.5 / Math.max(0.55, aspect)) : baseTan;
    const { view, right, up, fwd } = makeLookAt(camPos, cam.target, [0, 0, 1]);
    const proj = makePerspective(tanHalfY, aspect, 0.04, 45.0);
    const viewProj = mul4(proj, view);

    gl.useProgram(sky.program);
    gl.uniform3fv(sky.uniforms.uCamRight, right);
    gl.uniform3fv(sky.uniforms.uCamUp, up);
    gl.uniform3fv(sky.uniforms.uCamFwd, fwd);
    gl.uniform1f(sky.uniforms.uTanHalf, tanHalfY);
    gl.uniform1f(sky.uniforms.uAspect, aspect);

    for (const pass of projPrograms) {
      gl.useProgram(pass.program);
      gl.uniformMatrix4fv(pass.uniforms.uProjection, false, viewProj);
      if (pass.uniforms.uCamPos) gl.uniform3fv(pass.uniforms.uCamPos, camPos);
    }
    return camPos;
  }

  function applySceneUniforms(state) {
    gl.useProgram(sky.program);
    gl.uniform1i(sky.uniforms.uEnvMode, state.envMode);
    for (const pass of scenePrograms) {
      gl.useProgram(pass.program);
      gl.uniform3fv(pass.uniforms.uLampPos, state.lampPos);
      gl.uniform3fv(pass.uniforms.uFillPos, state.fillPos);
      gl.uniform1i(pass.uniforms.uLightMask, state.lightMask);
      if (pass.uniforms.uEnvMode !== undefined && pass.uniforms.uEnvMode !== null) {
        gl.uniform1i(pass.uniforms.uEnvMode, state.envMode);
      }
      gl.uniform4fv(pass.uniforms.uFeatures, state.features);
    }
  }

  function recomputeLensVisibility(data, count, state) {
    lensVisLamp.fill(1);
    lensVisFill.fill(1);
    for (let i = 0; i < count; i++) {
      const at = i * 8, id = data[at + 3];
      if ((id === GLASS_CLEAR || id === GLASS_AMBER) && data[at + 2] > 0) {
        const slotIdx = id === GLASS_AMBER ? 1 : 0;
        lensVisLamp[slotIdx] = causticVisibility(data, count, i, g.radius, state.lampPos, LAMP_HALF_SIZE);
        lensVisFill[slotIdx] = causticVisibility(data, count, i, g.radius, state.fillPos, POINT_HALF_SIZE);
      }
    }
  }

  return {
    resize,
    markDirty() { sceneDirty = true; },
    isDirty() { return sceneDirty; },
    draw(data, count, state, force = false) {
      let uploadNeeded = count !== lastDrawnCount;
      for (let i = 0; !uploadNeeded && i < count * 8; i++) {
        uploadNeeded = !Object.is(data[i], lastDrawn[i]);
      }
      if (!uploadNeeded && !force && !sceneDirty) return false;
      if (uploadNeeded) {
        lastDrawn.set(data);
        lastDrawnCount = count;
      }
      if (uploadNeeded || sceneDirty || force) {
        recomputeLensVisibility(data, count, state);
      }
      sceneDirty = false;

      const camPos = applyCamera(state.camera);
      applySceneUniforms(state);

      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      // Pass 0: Backdrop / HDR Sunset Skybox
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.useProgram(sky.program);
      gl.bindVertexArray(emptyVAO);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);

      // Pass 1: Static Table Geometry
      gl.useProgram(surface.program);
      gl.bindVertexArray(staticVAO);
      gl.drawArrays(gl.TRIANGLES, 0, table.vertices.length / 7);

      if (count > 0) {
        if (uploadNeeded) {
          gl.bindBuffer(gl.ARRAY_BUFFER, instances);
          gl.bufferSubData(gl.ARRAY_BUFFER, 0, data, 0, count * 8);
        }

        // Pass 2: Dual-Light Ball Shadows (Area Soft + Point Hard)
        gl.useProgram(shadow.program);
        gl.bindVertexArray(shadowVAO);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        if ((state.lightMask & 2) !== 0) {
          gl.uniform1i(shadow.uniforms.uShadowPass, 0);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
        }
        if ((state.lightMask & 1) !== 0) {
          gl.uniform1i(shadow.uniforms.uShadowPass, 1);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
        }

        // Pass 3: Glass Ball Caustic Focus Spots
        if (state.features[2] > 0.5) {
          gl.useProgram(focus.program);
          gl.blendFuncSeparate(gl.ONE, gl.ONE, gl.ZERO, gl.ONE);
          if ((state.lightMask & 2) !== 0) {
            gl.uniform1i(focus.uniforms.uFocusPass, 0);
            gl.uniform2fv(focus.uniforms.uLensVisibility, lensVisLamp);
            gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
          }
          if ((state.lightMask & 1) !== 0) {
            gl.uniform1i(focus.uniforms.uFocusPass, 1);
            gl.uniform2fv(focus.uniforms.uLensVisibility, lensVisFill);
            gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
          }
        }
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.disable(gl.BLEND);
        gl.depthMask(true);

        // Pass 4: Billiard Balls (Opaque Reflections + Glass Refraction)
        gl.useProgram(sphere.program);
        gl.bindVertexArray(sphereVAO);
        gl.uniform1i(sphere.uniforms.uBallCount, count);
        gl.uniform4fv(sphere.uniforms['uBalls[0]'], data, 0, count * 8);
        gl.uniform2fv(sphere.uniforms.uLensVisibility, (state.lightMask & 2) !== 0 ? lensVisLamp : lensVisFill);
        gl.drawElementsInstanced(gl.TRIANGLES, balls.indices.length, gl.UNSIGNED_SHORT, 0, count);
      }

      // Pass 5: Carved 3-State Alpha Diamond Filigree Screen (0.0 / 0.65 / 1.0)
      // When feat-alpha is OFF (features[3] < 0.5), screenCoverage() returns 1.0 across the panel,
      // so Subpass 0 renders a solid opaque screen casting a solid opaque shadow for A/B comparison.
      gl.useProgram(screen.program);
      gl.bindVertexArray(screenVAO);
      gl.disable(gl.BLEND);
      gl.depthMask(true);
      gl.uniform1i(screen.uniforms.uScreenPass, 0);
      gl.drawArrays(gl.TRIANGLES, 0, screenVerts.length / 7);

      if (state.features[3] > 0.5) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.uniform1i(screen.uniforms.uScreenPass, 1);
        gl.drawArrays(gl.TRIANGLES, 0, screenVerts.length / 7);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
      }

      // Pass 6: Sleek Visual Indicators for Movable Area Lamp & Point Fill Light
      gl.useProgram(lightViz.program);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      if ((state.lightMask & 2) !== 0) {
        const camToLamp = Math.hypot(
          camPos[0] - state.lampPos[0],
          camPos[1] - state.lampPos[1],
          camPos[2] - state.lampPos[2],
        );
        const lampAlpha = clamp((camToLamp - 0.35) * 0.45, 0.18, 0.56);
        gl.bindVertexArray(lampBoxVAO);
        gl.uniform3fv(lightViz.uniforms.uCenter, state.lampPos);
        gl.uniform3f(lightViz.uniforms.uScale, LAMP_HALF_SIZE[0] * 0.72, LAMP_HALF_SIZE[1] * 0.62, 0.012);
        gl.uniform3f(lightViz.uniforms.uColor, 1.0, 0.94, 0.80);
        gl.uniform1f(lightViz.uniforms.uAlpha, lampAlpha);
        gl.uniform1i(lightViz.uniforms.uKind, 0);
        gl.drawArrays(gl.TRIANGLES, 0, vizMeshes.box.length / 3);

        gl.bindVertexArray(lampWireVAO);
        gl.uniform3f(lightViz.uniforms.uScale, LAMP_HALF_SIZE[0] * 0.74, LAMP_HALF_SIZE[1] * 0.64, 0.016);
        gl.uniform3f(lightViz.uniforms.uColor, 0.92, 0.80, 0.55);
        gl.uniform1f(lightViz.uniforms.uAlpha, Math.min(0.85, lampAlpha + 0.25));
        gl.uniform1i(lightViz.uniforms.uKind, 2);
        gl.drawArrays(gl.LINES, 0, vizMeshes.lampWire.length / 3);
      }
      if ((state.lightMask & 1) !== 0) {
        gl.bindVertexArray(bulbVAO);
        gl.uniform3fv(lightViz.uniforms.uCenter, state.fillPos);
        gl.uniform3f(lightViz.uniforms.uScale, 0.028, 0.028, 0.028);
        gl.uniform3f(lightViz.uniforms.uColor, 1.0, 0.86, 0.52);
        gl.uniform1f(lightViz.uniforms.uAlpha, 0.92);
        gl.uniform1i(lightViz.uniforms.uKind, 2);
        gl.drawElements(gl.TRIANGLES, balls.indices.length, gl.UNSIGNED_SHORT, 0);

        gl.uniform3f(lightViz.uniforms.uScale, 0.082, 0.082, 0.082);
        gl.uniform3f(lightViz.uniforms.uColor, 1.0, 0.80, 0.38);
        gl.uniform1f(lightViz.uniforms.uAlpha, 0.44);
        gl.uniform1i(lightViz.uniforms.uKind, 1);
        gl.drawElements(gl.TRIANGLES, balls.indices.length, gl.UNSIGNED_SHORT, 0);

        gl.bindVertexArray(crossWireVAO);
        gl.uniform3f(lightViz.uniforms.uScale, 0.075, 0.075, 0.075);
        gl.uniform3f(lightViz.uniforms.uColor, 1.0, 0.85, 0.52);
        gl.uniform1f(lightViz.uniforms.uAlpha, 0.75);
        gl.uniform1i(lightViz.uniforms.uKind, 2);
        gl.drawArrays(gl.LINES, 0, vizMeshes.crossWire.length / 3);
      }
      gl.depthMask(true);
      gl.disable(gl.BLEND);

      return true;
    },
  };
}

// Interpolate two authoritative snapshots by ID with rack-reset, seq-ordering, and speed-aware tracking.
class Playback {
  constructor(radius) {
    this.radius = radius;
    this.queue = [];
    this.head = 0;
    this.cursor = 0;
    this.period = 1 / 60;
    this.count = 0;
    this.lastRack = null;
    this.lastSeq = -1;
    this.lastServerId = null;
    this.data = new Float32Array(BALL_COUNT * 8);
    this.last = new Float64Array(BALL_COUNT * 7);
    this.visible = new Uint8Array(BALL_COUNT);
    this.nextVisible = new Uint8Array(BALL_COUNT);
  }
  push(s, reconnect) {
    const serverChanged = s.server_id !== undefined && this.lastServerId !== null && s.server_id !== this.lastServerId;
    if (serverChanged) this.lastSeq = -1;
    if (!serverChanged && s.seq !== undefined && s.seq <= this.lastSeq) return;
    if (s.seq !== undefined) this.lastSeq = s.seq;
    if (s.server_id !== undefined) this.lastServerId = s.server_id;

    const q = this.queue, prev = q[q.length - 1];
    let head = this.head;
    const spd = (typeof s.speed === 'number' && Number.isFinite(s.speed) && s.speed > 0) ? s.speed : 1.0;
    const gap = prev ? s.time - prev.time : 0;
    const rackChanged = prev ? prev.racks !== s.racks : (this.lastRack !== null && this.lastRack !== s.racks);
    if (!prev || reconnect || serverChanged || rackChanged || gap < 0 || gap > 0.75 * Math.max(1.0, spd)) {
      q.length = 0; head = 0; this.visible.fill(0); this.cursor = s.time;
      this.period = spd / 60;
    } else if (gap === 0) {
      q.pop();
    } else if (prev.speed !== undefined && prev.speed !== s.speed) {
      this.period = clamp(gap, 0.002, 0.25);
    } else {
      this.period += 0.12 * (gap - this.period);
    }
    this.lastRack = s.racks;
    s.byId = new Array(BALL_COUNT);
    for (const b of s.balls) s.byId[b[0]] = b;
    q.push(s);
    const keepWindow = Math.max(1.0, spd);
    while (q.length - head > 2 && q[head + 1].time < s.time - keepWindow) head++;
    if (head >= 32) {
      q.splice(0, head);
      head = 0;
    }
    this.head = head;
  }
  pack(id, x, y, z, index, forceReset = false, jumpLimit = 0.35) {
    const last = this.last, at = id * 7;
    const offset = index * 8, data = this.data;
    if (!forceReset && this.visible[id] && index < this.count && data[offset + 3] === id &&
        Object.is(x, last[at]) && Object.is(y, last[at + 1]) && Object.is(z, last[at + 2])) {
      this.nextVisible[id] = 1;
      return;
    }
    let qx, qy, qz, qw;
    const dx = this.visible[id] ? x - last[at] : 0;
    const dy = this.visible[id] ? y - last[at + 1] : 0;
    const distance = Math.hypot(dx, dy);
    if (!forceReset && this.visible[id] && distance <= jumpLimit) {
      qx = last[at + 3]; qy = last[at + 4]; qz = last[at + 5]; qw = last[at + 6];
      if (distance > 1e-8 && Math.min(last[at + 2], z) >= this.radius - 0.001) {
        const angle = 0.5 * distance / this.radius, k = Math.sin(angle) / distance;
        const ax = -dy * k, ay = dx * k, w = Math.cos(angle);
        const nx = w * qx + ax * qw + ay * qz, ny = w * qy + ay * qw - ax * qz;
        const nz = w * qz + ax * qy - ay * qx, nw = w * qw - ax * qx - ay * qy;
        const inv = 1 / Math.hypot(nx, ny, nz, nw);
        qx = nx * inv; qy = ny * inv; qz = nz * inv; qw = nw * inv;
      }
    } else {
      const angle = 0.20 * Math.sin(id * 4.13);
      qx = Math.sin(angle); qy = 0; qz = 0; qw = Math.cos(angle);
    }
    last[at] = x; last[at + 1] = y; last[at + 2] = z; last[at + 3] = qx; last[at + 4] = qy; last[at + 5] = qz; last[at + 6] = qw;
    data[offset] = x; data[offset + 1] = y; data[offset + 2] = z; data[offset + 3] = id;
    data[offset + 4] = qx; data[offset + 5] = qy; data[offset + 6] = qz; data[offset + 7] = qw;
    this.nextVisible[id] = 1;
  }
  sample(dt) {
    const q = this.queue, newest = q[q.length - 1];
    const spd = (typeof newest.speed === 'number' && Number.isFinite(newest.speed) && newest.speed > 0) ? newest.speed : 1.0;
    const delay = clamp(this.period * 2.2, 0.045 * spd, 0.28 * spd);
    const snapLimit = Math.max(0.4, 0.35 * spd);
    const jumpLimit = Math.max(0.35, 0.25 * spd);
    if (newest.paused) {
      this.cursor = newest.time;
    } else {
      const error = newest.time - delay - this.cursor;
      if (error > snapLimit) { this.cursor = newest.time - delay; this.visible.fill(0); }
      const rate = clamp(1 + error * 2 / Math.max(0.25, spd), 0.82, 1.3);
      this.cursor = Math.min(newest.time, this.cursor + dt * spd * rate);
    }
    let head = this.head;
    while (head + 1 < q.length && q[head + 1].time <= this.cursor) head++;
    this.head = head;
    const a = q[head], b = q[head + 1];
    const sameRack = b && b.racks === a.racks;
    const t = sameRack && b.time > a.time ? clamp((this.cursor - a.time) / (b.time - a.time), 0, 1) : 0;
    const nextById = sameRack ? b.byId : null;
    const respotHeight = this.radius - 0.001;
    this.nextVisible.fill(0);
    let index = 0;
    for (const ball of a.balls) {
      const id = ball[0], x = ball[1], y = ball[2], z = ball[3];
      const next = nextById?.[id];
      const respotted = next && z < respotHeight && next[3] >= respotHeight;
      const jump = next ? Math.hypot(next[1] - x, next[2] - y) : 0;
      const snappedJump = jump > jumpLimit;
      if (next && !respotted && !snappedJump) {
        this.pack(id, x + (next[1] - x) * t, y + (next[2] - y) * t, z + (next[3] - z) * t, index++, false, jumpLimit);
      } else if (snappedJump && t >= 0.5) {
        this.pack(id, next[1], next[2], next[3], index++, true, jumpLimit);
      } else {
        this.pack(id, x, y, z, index++, snappedJump || respotted, jumpLimit);
      }
    }
    this.visible.set(this.nextVisible);
    this.count = index;
    return a;
  }
}

let scoreState = null, clockSecond = -1;
function updateScore(s, time) {
  if (scoreState !== s) {
    if (scoreState?.racks !== s.racks) $('rack').textContent = String(s.racks);
    if (scoreState?.shots !== s.shots) $('shots').textContent = String(s.shots);
    if (!scoreState || s.pocketed.length !== scoreState.pocketed.length || s.pocketed.some((id, i) => id !== scoreState.pocketed[i])) {
      const row = $('pocketed'); row.replaceChildren();
      if (!s.pocketed.length) {
        const empty = document.createElement('span'); empty.className = 'empty'; empty.textContent = '暂无'; row.append(empty);
      }
      for (const id of s.pocketed) {
        const chip = document.createElement('span'), number = document.createElement('b');
        chip.className = 'ball-chip' + (id > 8 ? ' stripe' : ''); chip.style.setProperty('--ball', ballColor(id));
        chip.title = id === 0 ? '母球' : `${id} 号球`; number.textContent = id === 0 ? '白' : String(id);
        chip.append(number); row.append(chip);
      }
    }
    const badge = $('phase-badge');
    const pauseBtn = $('btn-pause');
    if (s.paused) {
      badge.textContent = '已暂停';
      badge.dataset.phase = 'paused';
      pauseBtn.textContent = '继续';
      pauseBtn.classList.add('gold-active');
    } else if (s.phase === 'rolling') {
      badge.textContent = s.mode === 'break_replay' ? '动态散球' : '连续击球';
      badge.dataset.phase = 'rolling';
      pauseBtn.textContent = '暂停';
      pauseBtn.classList.remove('gold-active');
    } else {
      badge.textContent = '准备开球';
      badge.dataset.phase = 'ready';
      pauseBtn.textContent = '暂停';
      pauseBtn.classList.remove('gold-active');
    }
    const modeSelect = $('mode-select');
    if (s.mode && modeSelect.value !== s.mode && document.activeElement !== modeSelect) {
      modeSelect.value = s.mode;
    }
    const speedSelect = $('speed-select');
    if (typeof s.speed === 'number' && Number.isFinite(s.speed) && document.activeElement !== speedSelect) {
      const matched = Array.from(speedSelect.options).find(opt => Math.abs(Number(opt.value) - s.speed) < 0.01);
      if (matched && speedSelect.value !== matched.value) speedSelect.value = matched.value;
    }
    scoreState = s;
  }
  const sec = Math.floor(Math.max(0, time));
  if (sec !== clockSecond) {
    $('clock').textContent = `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, '0')}`;
    clockSecond = sec;
  }
}

function status(text, state) {
  const node = $('status');
  if (node.textContent !== text) { node.textContent = text; node.dataset.state = state; }
}
function notice(text) {
  const node = $('notice'); node.textContent = text; node.hidden = !text;
}

async function sendControl(payload) {
  try {
    const resp = await fetch('/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) console.warn('Control rejected:', resp.status);
    return resp.ok ? await resp.json() : null;
  } catch (err) {
    console.warn('Control request failed:', err);
    return null;
  }
}

function cloneCamera(preset) {
  return {
    target: preset.target.slice(),
    yaw: preset.yaw,
    pitch: preset.pitch,
    distance: preset.distance,
    fov: preset.fov,
  };
}

async function start() {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: true, depth: true, powerPreference: 'high-performance' });
  let g;
  try {
    const response = await fetch('/geometry', { cache: 'no-store' });
    if (!response.ok) throw Error(`HTTP ${response.status}`);
    g = await response.json();
  } catch (error) {
    console.error(error); status('连接失败', 'error'); notice('未能读取球台，请刷新重试'); return;
  }

  let renderer = null;
  if (gl) {
    try {
      renderer = createRenderer(gl, g);
    } catch (err) {
      console.warn('WebGL 2 renderer unavailable (PT streaming still works):', err);
    }
  }
  const playback = new Playback(g.radius);

  let activeCamKey = 'overview';
  const camCurrent = cloneCamera(CAMERA_PRESETS.overview);
  const camTarget = cloneCamera(CAMERA_PRESETS.overview);

  const renderState = {
    camera: camCurrent,
    lampPos: new Float32Array(LIGHT_PRESETS.center.lamp),
    fillPos: new Float32Array(LIGHT_PRESETS.center.fill),
    lightMask: 3,
    envMode: 0,
    features: new Float32Array([1, 1, 1, 1]), // reflect, relief, glass, alpha
    orbitLight: false,
    orbitPhase: 0,
  };

  function markDirty() {
    if (renderer) renderer.markDirty();
  }

  function syncLightSliders() {
    const fmt = v => (v >= 0 ? ` ${v.toFixed(2)}` : v.toFixed(2));
    $('lamp-x').value = renderState.lampPos[0].toFixed(2);
    $('lamp-y').value = renderState.lampPos[1].toFixed(2);
    $('lamp-z').value = renderState.lampPos[2].toFixed(2);
    $('lamp-x-val').textContent = fmt(renderState.lampPos[0]);
    $('lamp-y-val').textContent = fmt(renderState.lampPos[1]);
    $('lamp-z-val').textContent = fmt(renderState.lampPos[2]);
    $('fill-x').value = renderState.fillPos[0].toFixed(2);
    $('fill-y').value = renderState.fillPos[1].toFixed(2);
    $('fill-z').value = renderState.fillPos[2].toFixed(2);
    $('fill-x-val').textContent = fmt(renderState.fillPos[0]);
    $('fill-y-val').textContent = fmt(renderState.fillPos[1]);
    $('fill-z-val').textContent = fmt(renderState.fillPos[2]);
  }

  function setActiveButton(containerId, selector) {
    const container = $(containerId);
    for (const btn of container.querySelectorAll('button')) {
      btn.classList.toggle('active', btn.matches(selector));
    }
  }

  function selectCameraPreset(key) {
    const preset = CAMERA_PRESETS[key];
    if (!preset) return;
    activeCamKey = key;
    camTarget.target = preset.target.slice();
    camTarget.yaw = preset.yaw;
    camTarget.pitch = preset.pitch;
    camTarget.distance = preset.distance;
    camTarget.fov = preset.fov;
    $('cam-label').textContent = preset.label;
    setActiveButton('cam-presets', `button[data-cam="${key}"]`);
    markDirty();
  }

  function selectLightPreset(key) {
    const preset = LIGHT_PRESETS[key];
    if (!preset) return;
    renderState.orbitLight = false;
    $('feat-orbit-light').checked = false;
    renderState.lampPos.set(preset.lamp);
    renderState.fillPos.set(preset.fill);
    syncLightSliders();
    setActiveButton('light-presets', `button[data-light-preset="${key}"]`);
    markDirty();
  }

  // Bind Playback Controls & Studio Demo Actions
  $('btn-break').addEventListener('click', () => sendControl({ action: 'break_now' }));
  $('btn-pause').addEventListener('click', () => sendControl({ action: 'toggle_pause' }));
  $('mode-select').addEventListener('change', e => sendControl({ action: 'set_mode', mode: e.target.value }));
  $('speed-select').addEventListener('change', e => sendControl({ action: 'set_speed', speed: Number(e.target.value) }));

  // Dual-Engine Studio State (Wave-10 Real-Time Path Tracing first; explicit WebGL 2 raster preview)
  const ptImg = $('pt-stream');
  const ptTelemetry = $('pt-telemetry');
  const ptToast = $('pt-toast');
  const webglBanner = $('webgl-banner');
  const ptErrorBanner = $('pt-error-banner');
  const ptErrorMsg = $('pt-error-msg');
  const btnPtRetry = $('btn-pt-retry');
  const btnPtFallbackWebgl = $('btn-pt-fallback-webgl');
  const ptPresetGroup = $('pt-preset-group');
  const btnPtDenoise = $('btn-pt-denoise');
  const btnEnginePt = $('btn-engine-pt');
  const btnEngineWebgl = $('btn-engine-webgl');
  const canvasHint = $('canvas-hint');
  const canvasReadout = $('canvas-readout');
  const PT_UNAVAILABLE_HINT = '未检测到 C++/CUDA 路径追踪二进制。\n请运行 `./scripts/run_live_pt.sh mac`（本机 15 核 OpenMP 真光追）或在 H100 上运行 `./scripts/run_live_pt.sh h100`。';

  let engineMode = 'pathtrace';
  let engineSwitchSeq = 0;
  let resetRequestSeq = 0;
  let ptAvailable = false;
  let ptStrict = false;
  let ptPreset = 'balanced';
  let ptDenoise = true;
  let ptPollTimer = null;
  let ptPollInFlight = false;
  let ptPollEpoch = 0;
  let ptPollCtrl = null;
  let ptDenoiseInFlight = false;
  let ptStreamOk = false;
  let ptStreamGen = 0;
  let ptStreamRetryTimer = null;
  let ptStreamRetryMs = 250;
  let ptLastFramesRendered = -1;
  let ptLastFrameAdvanceMs = 0;
  let ptToastTimer = null;
  let hadSseConnected = false;
  let lastPhysicsError = '';
  let connected = false, lastMessage = 0, lastFrame = 0, frames = 0, measureSince = 0, forceDraw = true;
  function resetMeter() {
    frames = 0; measureSince = 0;
    $('fps').textContent = '— FPS';
    $('fps-overlay').textContent = '— FPS';
  }

  function showToast(text, kind = 'warn', durationMs = 5200) {
    if (ptToastTimer) { clearTimeout(ptToastTimer); ptToastTimer = null; }
    ptToast.textContent = text;
    ptToast.dataset.kind = kind;
    ptToast.hidden = !text;
    if (text && durationMs > 0) {
      ptToastTimer = setTimeout(() => {
        ptToast.hidden = true;
        ptToastTimer = null;
      }, durationMs);
    }
  }

  function showPtError(message) {
    ptErrorMsg.textContent = message || PT_UNAVAILABLE_HINT;
    btnPtFallbackWebgl.hidden = ptStrict || !renderer;
    ptErrorBanner.hidden = false;
  }

  function hidePtError() {
    ptErrorBanner.hidden = true;
  }

  function clearPtStreamRetry() {
    if (ptStreamRetryTimer !== null) {
      clearTimeout(ptStreamRetryTimer);
      ptStreamRetryTimer = null;
    }
  }

  function disconnectPtImg() {
    ++ptStreamGen;
    delete ptImg.dataset.streamGen;
    ptStreamOk = false;
    ptImg.hidden = true;
    ptImg.removeAttribute('src');
  }

  function connectPtStream() {
    clearPtStreamRetry();
    ptStreamOk = false;
    ptLastFramesRendered = -1;
    ptLastFrameAdvanceMs = performance.now();
    const gen = ++ptStreamGen;
    ptImg.dataset.streamGen = String(gen);
    ptImg.hidden = false;
    ptImg.src = `/pt/stream?g=${gen}`;
  }

  function schedulePtStreamReconnect() {
    if (engineMode !== 'pathtrace' || ptStreamRetryTimer !== null) return;
    const delay = ptStreamRetryMs;
    ptStreamRetryMs = Math.min(2000, ptStreamRetryMs * 2);
    ptStreamRetryTimer = setTimeout(() => {
      ptStreamRetryTimer = null;
      if (engineMode !== 'pathtrace' || ptStreamOk) return;
      connectPtStream();
    }, delay);
  }

  async function fetchPtStats(externalCtrl = null) {
    const ctrl = externalCtrl || (typeof AbortController === 'function' ? new AbortController() : null);
    const timer = ctrl ? setTimeout(() => ctrl.abort(), 2500) : null;
    try {
      const resp = await fetch('/pt/stats', {
        cache: 'no-store',
        signal: ctrl ? ctrl.signal : undefined,
      });
      if (!resp.ok) return null;
      return await resp.json();
    } catch (err) {
      if (!(err && err.name === 'AbortError')) {
        console.warn('PT stats request failed:', err);
      }
      return null;
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  }

  function syncPtDenoiseButton(denoise) {
    ptDenoise = !!denoise;
    btnPtDenoise.dataset.denoise = ptDenoise ? 'on' : 'off';
    btnPtDenoise.textContent = ptDenoise ? '降噪: Wave-10 SVGF' : '原始 MC 噪点 (无降噪)';
  }

  function formatBackendTag(stats) {
    if (!stats) return 'PT';
    if (stats.backend === 'cuda') {
      const mb = stats.cuda_min_blocks ? ` mb=${stats.cuda_min_blocks}` : '';
      return `CUDA${mb}`;
    }
    if (stats.backend === 'cpu') return stats.openmp ? 'CPU+OMP' : 'CPU';
    return 'PT';
  }

  function formatPtTelemetry(stats) {
    const tag = formatBackendTag(stats);
    const sceneTag = stats && stats.scene && stats.scene !== 'unknown' ? stats.scene : 'canonical';
    const sppTag = stats && stats.spp ? `${stats.spp}spp` : '';
    const denoiseTag = (stats && stats.denoise === false) ? '原始 MC (无降噪)' : 'SVGF 开';
    const bvhTag = stats && stats.bvh ? `bvh=${stats.bvh}` : '';
    const shaTag = stats && stats.git_sha && stats.git_sha !== 'unknown'
      ? `${stats.git_sha}${stats.git_dirty ? '*' : ''}` : '';
    if (!stats || !stats.frames_rendered) {
      return `真路径追踪 · ${tag} · ${sceneTag} · ${sppTag} · ${denoiseTag} | 启动管线…`;
    }
    const r = Number(stats.render_ms || 0).toFixed(1);
    const s = Number(stats.svgf_ms || 0).toFixed(1);
    const rfps = Number(stats.render_fps || 0).toFixed(1);
    const dfps = Number(stats.delivered_fps != null ? stats.delivered_fps : (stats.fps || 0)).toFixed(1);
    const dim = (stats.width && stats.height) ? `${stats.width}×${stats.height}` : '';
    const kb = Number(stats.avg_frame_kb || 0);
    const sizeText = kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : (kb > 0 ? `${Math.round(kb)} KB` : '');
    const encTag = stats.encoding === 'bmp'
      ? `BMP${sizeText ? ` ${sizeText}` : ''}`
      : sizeText;
    const extra = [bvhTag, encTag, shaTag].filter(Boolean).join(' · ');
    return `真路径追踪 · ${tag} · ${sceneTag} · ${dim} ${sppTag} · 渲染 ${rfps} FPS (推流 ${dfps} FPS) · ${denoiseTag} · 光追 ${r}ms + SVGF ${s}ms${extra ? ' · ' + extra : ''}`;
  }

  function syncPtAvailability(stats) {
    ptAvailable = !!(stats && stats.available);
    ptStrict = !!(stats && stats.strict_pt);
    if (stats && stats.preset) {
      ptPreset = stats.preset;
      setActiveButton('pt-preset-group', `button[data-pt-preset="${ptPreset}"]`);
    }
    if (stats && typeof stats.denoise === 'boolean') {
      syncPtDenoiseButton(stats.denoise);
    }
    btnEnginePt.dataset.unavailable = ptAvailable ? 'false' : 'true';
    btnEnginePt.title = ptAvailable
      ? 'Wave-10 C++/CUDA 实时全路径追踪流'
      : PT_UNAVAILABLE_HINT;
    if (btnEngineWebgl) {
      btnEngineWebgl.hidden = ptStrict;
    }
  }

  function stopPtPolling() {
    ++ptPollEpoch;
    if (ptPollTimer !== null) {
      clearInterval(ptPollTimer);
      ptPollTimer = null;
    }
    if (ptPollCtrl !== null) {
      try { ptPollCtrl.abort(); } catch (_) {}
      ptPollCtrl = null;
    }
    ptPollInFlight = false;
  }

  function pollPtStatsOnce() {
    if (engineMode !== 'pathtrace' || ptPollInFlight) return;
    const epoch = ptPollEpoch;
    const ctrl = typeof AbortController === 'function' ? new AbortController() : null;
    ptPollCtrl = ctrl;
    ptPollInFlight = true;
    fetchPtStats(ctrl).then(stats => {
      if (ptPollCtrl === ctrl) ptPollCtrl = null;
      if (epoch !== ptPollEpoch) return;
      ptPollInFlight = false;
      if (engineMode !== 'pathtrace' || !stats) return;
      syncPtAvailability(stats);
      ptTelemetry.textContent = formatPtTelemetry(stats);
      if (stats.width && stats.height) {
        $('resolution').textContent = `${stats.width} × ${stats.height} (${formatBackendTag(stats)} PT)`;
      }
      if (stats.frames_rendered > 0) {
        const rfps = Number(stats.render_fps || 0).toFixed(1);
        const dfps = Number(stats.delivered_fps != null ? stats.delivered_fps : (stats.fps || 0)).toFixed(1);
        $('fps').textContent = `${rfps} / ${dfps} FPS`;
        const stallThresholdMs = Math.max(8000, 4 * Math.max(250, Number(stats.cpp_total_ms || 0)));
        if (stats.frames_rendered !== ptLastFramesRendered) {
          ptLastFramesRendered = stats.frames_rendered;
          ptLastFrameAdvanceMs = performance.now();
        } else if (ptStreamOk && !stats.last_error && (
          stats.stream_clients === 0 ||
          (performance.now() - ptLastFrameAdvanceMs) > stallThresholdMs
        )) {
          ptStreamOk = false;
          status('路径追踪流中断，正在重连', 'error');
          schedulePtStreamReconnect();
        }
      }
      if (stats.last_error) {
        showPtError(`路径追踪运行错误（不静默降级为光栅）：\n${stats.last_error}`);
      } else if (ptStreamOk && stats.available && stats.frames_rendered > 0) {
        hidePtError();
      }
    });
  }

  function startPtPolling() {
    stopPtPolling();
    pollPtStatsOnce();
    ptPollTimer = setInterval(pollPtStatsOnce, 400);
  }

  async function setEngineMode(mode) {
    const reqSeq = ++engineSwitchSeq;
    if (mode === 'pathtrace') {
      engineMode = 'pathtrace';
      document.body.dataset.engine = 'pathtrace';
      setActiveButton('engine-switch', 'button[data-engine="pathtrace"]');
      webglBanner.hidden = true;
      canvasHint.hidden = true;
      canvasReadout.hidden = true;
      const stats = await fetchPtStats();
      if (reqSeq !== engineSwitchSeq) return;
      syncPtAvailability(stats);
      if (!stats || !stats.available) {
        stopPtPolling();
        clearPtStreamRetry();
        disconnectPtImg();
        ptTelemetry.hidden = true;
        ptPresetGroup.hidden = true;
        btnPtDenoise.hidden = true;
        status('真路径追踪未就绪', 'error');
        notice('');
        showPtError(PT_UNAVAILABLE_HINT);
        return;
      }
      hidePtError();
      notice('');
      status('真路径追踪运行中', 'live');
      ptPresetGroup.hidden = false;
      btnPtDenoise.hidden = false;
      ptTelemetry.hidden = false;
      ptTelemetry.textContent = formatPtTelemetry(stats);
      ptStreamRetryMs = 250;
      connectPtStream();
      if (stats.width && stats.height) {
        $('resolution').textContent = `${stats.width} × ${stats.height} (${formatBackendTag(stats)} PT)`;
      }
      startPtPolling();
      return;
    }

    if (ptStrict) {
      showToast('当前服务以 --engine pt 强制模式启动，禁止切回 WebGL 2 光栅预览。', 'warn', 4000);
      return;
    }
    if (!renderer) {
      showToast('当前浏览器不支持 WebGL 2，仅可使用 Wave-10 真路径追踪。', 'warn', 4500);
      return;
    }
    engineMode = 'webgl';
    document.body.dataset.engine = 'webgl';
    hidePtError();
    stopPtPolling();
    clearPtStreamRetry();
    disconnectPtImg();
    ptTelemetry.hidden = true;
    ptPresetGroup.hidden = true;
    btnPtDenoise.hidden = true;
    webglBanner.hidden = false;
    canvasHint.hidden = false;
    canvasReadout.hidden = false;
    setActiveButton('engine-switch', 'button[data-engine="webgl"]');
    resetMeter();
    if (connected) {
      status('WebGL 2 预览运行中', 'live');
      notice('');
    }
    $('resolution').textContent = `${gl.drawingBufferWidth} × ${gl.drawingBufferHeight} (WebGL 2)`;
    forceDraw = true;
    markDirty();
  }

  ptImg.addEventListener('load', () => {
    if (engineMode !== 'pathtrace' || ptImg.dataset.streamGen !== String(ptStreamGen)) return;
    ptStreamOk = true;
    ptStreamRetryMs = 250;
    clearPtStreamRetry();
    hidePtError();
    notice('');
    if (connected) {
      status('真路径追踪运行中', 'live');
    }
  });

  ptImg.addEventListener('error', () => {
    if (engineMode !== 'pathtrace' || ptImg.dataset.streamGen !== String(ptStreamGen)) return;
    ptStreamOk = false;
    status('路径追踪流重连中', 'error');
    schedulePtStreamReconnect();
    const errGen = ptStreamGen;
    fetchPtStats().then(stats => {
      if (engineMode !== 'pathtrace' || ptStreamOk || errGen !== ptStreamGen) return;
      const errDetail = (stats && stats.last_error) ? stats.last_error : 'MJPEG 流连接中断，正在自动重连…';
      showPtError(`真路径追踪流中断（不静默降级为光栅）：\n${errDetail}`);
    });
  });

  btnPtRetry.addEventListener('click', () => setEngineMode('pathtrace'));
  btnPtFallbackWebgl.addEventListener('click', () => setEngineMode('webgl'));

  $('engine-switch').addEventListener('click', e => {
    const btn = e.target.closest('button[data-engine]');
    if (!btn) return;
    const target = btn.dataset.engine;
    if (target === engineMode && target === 'webgl') return;
    setEngineMode(target);
  });

  ptPresetGroup.addEventListener('click', async e => {
    const btn = e.target.closest('button[data-pt-preset]');
    if (!btn) return;
    const prevPreset = ptPreset;
    const preset = btn.dataset.ptPreset;
    ptPreset = preset;
    setActiveButton('pt-preset-group', `button[data-pt-preset="${preset}"]`);
    ptTelemetry.textContent = '真路径追踪 | 切换预设中…';
    const res = await sendControl({ action: 'set_pt_preset', preset });
    if (res && res.ok && res.pt) {
      syncPtAvailability(res.pt);
      showToast(`已切换真路径追踪预设：${btn.textContent}`, 'info', 2500);
    } else {
      ptPreset = prevPreset;
      setActiveButton('pt-preset-group', `button[data-pt-preset="${prevPreset}"]`);
      showToast('切换路径追踪预设失败', 'warn', 3200);
    }
  });

  async function togglePtDenoise() {
    if (engineMode !== 'pathtrace' || !ptAvailable || ptDenoiseInFlight) return;
    ptDenoiseInFlight = true;
    const nextDenoise = !ptDenoise;
    syncPtDenoiseButton(nextDenoise);
    ptTelemetry.textContent = nextDenoise
      ? '真路径追踪 | 切换到 Wave-10 SVGF 时空降噪…'
      : '真路径追踪 | 切换到原始未降噪 Monte Carlo 路径追踪…';
    try {
      const res = await sendControl({ action: 'set_pt_denoise', denoise: nextDenoise });
      if (res && res.ok && res.pt) {
        syncPtAvailability(res.pt);
        showToast(
          nextDenoise ? '已开启 Wave-10 SVGF 时空降噪' : '已关闭降噪：正在展示原始 1–2 spp Monte Carlo 真路径追踪噪点',
          'info',
          3200
        );
      } else {
        syncPtDenoiseButton(!nextDenoise);
        showToast('切换降噪状态失败', 'warn', 3000);
      }
    } finally {
      ptDenoiseInFlight = false;
    }
  }
  btnPtDenoise.addEventListener('click', togglePtDenoise);

  async function resetDemoState() {
    if (engineMode === 'pathtrace') {
      const startEngine = engineMode;
      const reqSeq = ++resetRequestSeq;
      try {
        const resBreak = await sendControl({ action: 'break_now' });
        if (engineMode !== startEngine || reqSeq !== resetRequestSeq) return;
        if (!resBreak || !resBreak.ok) {
          showToast('重置失败：无法重开球，请检查后端连接', 'warn', 3200);
          return;
        }
        if (!ptDenoise && ptAvailable) {
          const resDen = await sendControl({ action: 'set_pt_denoise', denoise: true });
          if (engineMode !== startEngine || reqSeq !== resetRequestSeq) return;
          if (!resDen || !resDen.ok) {
            showToast('已重开球，但恢复 SVGF 降噪失败', 'warn', 3200);
            return;
          }
          if (resDen.pt) syncPtAvailability(resDen.pt);
        }
        showToast('已重开球并恢复默认 Wave-10 SVGF 真路径追踪状态', 'info', 2600);
      } catch (err) {
        if (engineMode === startEngine && reqSeq === resetRequestSeq) {
          showToast('重置失败，请检查路径追踪后端连接', 'warn', 3200);
        }
      }
      return;
    }
    selectCameraPreset('overview');
    renderState.orbitPhase = 0;
    renderState.lightMask = 3;
    setActiveButton('light-mask-group', 'button[data-light-mask="3"]');
    selectLightPreset('center');
    renderState.features[0] = 1;
    renderState.features[1] = 1;
    renderState.features[2] = 1;
    renderState.features[3] = 1;
    renderState.envMode = 0;
    $('feat-reflect').checked = true;
    $('feat-relief').checked = true;
    $('feat-glass').checked = true;
    $('feat-alpha').checked = true;
    $('feat-hdr').checked = false;
    forceDraw = true;
    markDirty();
    showToast('已复原默认演示视角、光源与渲染开关', 'info', 2600);
  }

  function formatTimestamp() {
    const d = new Date();
    const pad = n => String(n).padStart(2, '0');
    return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  }

  function triggerDownload(href, filename, revoke = false) {
    const link = document.createElement('a');
    link.href = href;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    if (revoke) setTimeout(() => URL.revokeObjectURL(href), 1500);
  }

  async function saveScreenshot() {
    const stamp = formatTimestamp();
    if (engineMode === 'pathtrace') {
      try {
        const resp = await fetch('/pt/frame', { cache: 'no-store' });
        if (!resp.ok) {
          showToast('未能获取 C++ 路径追踪截图', 'warn', 3500);
          return;
        }
        const ctype = (resp.headers.get('Content-Type') || '').toLowerCase();
        const ext = ctype.includes('jpeg') ? 'jpg' : (ctype.includes('bmp') ? 'bmp' : 'png');
        const blob = await resp.blob();
        triggerDownload(URL.createObjectURL(blob), `billiards-pt-${ptPreset}-${stamp}.${ext}`, true);
        showToast('已保存 C++ 路径追踪截图', 'info', 2500);
      } catch (err) {
        console.warn('PT screenshot failed:', err);
        showToast('路径追踪截图失败', 'warn', 3500);
      }
      return;
    }

    if (!renderer) {
      showToast('WebGL 画布尚未就绪', 'warn', 3000);
      return;
    }
    // Draw synchronously in the current turn so WebGL default backbuffer is populated before readback.
    renderer.resize();
    renderer.draw(playback.data, playback.count || 0, renderState, true);
    const filename = `billiards-webgl-${stamp}.png`;
    if (canvas.toBlob) {
      canvas.toBlob(blob => {
        if (!blob) {
          showToast('WebGL 截图导出失败', 'warn', 3000);
          return;
        }
        triggerDownload(URL.createObjectURL(blob), filename, true);
        showToast('已保存 WebGL 2 截图', 'info', 2500);
      }, 'image/png');
    } else {
      triggerDownload(canvas.toDataURL('image/png'), filename, false);
      showToast('已保存 WebGL 2 截图', 'info', 2500);
    }
  }

  $('btn-reset-demo').addEventListener('click', resetDemoState);
  $('btn-screenshot').addEventListener('click', saveScreenshot);
  window.addEventListener('pagehide', () => {
    stopPtPolling();
    clearPtStreamRetry();
    if (ptImg.getAttribute('src')) {
      ptImg.removeAttribute('src');
    }
  });
  const initialStats = await fetchPtStats();
  if (initialStats) syncPtAvailability(initialStats);
  const urlEngine = (new URLSearchParams(window.location.search).get('engine') || '').toLowerCase();
  const bootIntoPt =
    (!initialStats) ||
    (urlEngine === 'pathtrace' || urlEngine === 'pt') ||
    initialStats.strict_pt ||
    (urlEngine !== 'webgl' && initialStats.default_engine === 'pathtrace');
  if (bootIntoPt) {
    setEngineMode('pathtrace');
  } else if (renderer) {
    setEngineMode('webgl');
  } else {
    setEngineMode('pathtrace');
  }

  // Bind Camera Presets
  $('cam-presets').addEventListener('click', e => {
    const btn = e.target.closest('button[data-cam]');
    if (btn) selectCameraPreset(btn.dataset.cam);
  });

  // Bind Light Mask Buttons
  $('light-mask-group').addEventListener('click', e => {
    const btn = e.target.closest('button[data-light-mask]');
    if (!btn) return;
    renderState.lightMask = Number(btn.dataset.lightMask);
    setActiveButton('light-mask-group', `button[data-light-mask="${renderState.lightMask}"]`);
    markDirty();
  });

  // Bind Light Presets
  $('light-presets').addEventListener('click', e => {
    const btn = e.target.closest('button[data-light-preset]');
    if (btn) selectLightPreset(btn.dataset.lightPreset);
  });

  // Bind Auto-Orbit Light Toggle
  $('feat-orbit-light').addEventListener('change', e => {
    renderState.orbitLight = e.target.checked;
    if (renderState.orbitLight) setActiveButton('light-presets', '.__none__');
    markDirty();
  });

  // Bind Light Sliders (Area Lamp X/Y/Z & Point Fill X/Y/Z)
  const sliderBindings = [
    ['lamp-x', renderState.lampPos, 0],
    ['lamp-y', renderState.lampPos, 1],
    ['lamp-z', renderState.lampPos, 2],
    ['fill-x', renderState.fillPos, 0],
    ['fill-y', renderState.fillPos, 1],
    ['fill-z', renderState.fillPos, 2],
  ];
  for (const [id, vec, axis] of sliderBindings) {
    $(id).addEventListener('input', e => {
      renderState.orbitLight = false;
      $('feat-orbit-light').checked = false;
      setActiveButton('light-presets', '.__none__');
      vec[axis] = Number(e.target.value);
      syncLightSliders();
      markDirty();
    });
  }

  // Bind Topic 1 Rubric Feature Toggles
  $('feat-reflect').addEventListener('change', e => { renderState.features[0] = e.target.checked ? 1 : 0; markDirty(); });
  $('feat-relief').addEventListener('change', e => { renderState.features[1] = e.target.checked ? 1 : 0; markDirty(); });
  $('feat-glass').addEventListener('change', e => { renderState.features[2] = e.target.checked ? 1 : 0; markDirty(); });
  $('feat-alpha').addEventListener('change', e => { renderState.features[3] = e.target.checked ? 1 : 0; markDirty(); });
  $('feat-hdr').addEventListener('change', e => { renderState.envMode = e.target.checked ? 1 : 0; markDirty(); });
  quality.addEventListener('change', () => markDirty());

  // Pointer Orbit & Wheel Zoom on Canvas
  let dragging = false, dragButton = 0, lastX = 0, lastY = 0;
  canvas.addEventListener('pointerdown', e => {
    dragging = true;
    dragButton = e.button;
    lastX = e.clientX; lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', e => {
    if (!dragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (dragButton === 2 || e.shiftKey) {
      const panScale = camCurrent.distance * 0.0014;
      const cy = Math.cos(camCurrent.yaw), sy = Math.sin(camCurrent.yaw);
      camTarget.target[0] = clamp(camTarget.target[0] - (dx * cy + dy * sy) * panScale, -1.4, 1.4);
      camTarget.target[1] = clamp(camTarget.target[1] + (dy * cy - dx * sy) * panScale, -0.9, 0.9);
      camCurrent.target[0] = camTarget.target[0];
      camCurrent.target[1] = camTarget.target[1];
    } else {
      camTarget.yaw -= dx * 0.0065;
      camTarget.pitch = clamp(camTarget.pitch + dy * 0.0055, 0.08, 1.48);
      camCurrent.yaw = camTarget.yaw;
      camCurrent.pitch = camTarget.pitch;
    }
    $('cam-label').textContent = '自由视角';
    markDirty();
  });
  function stopDrag(e) {
    if (!dragging) return;
    dragging = false;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
  }
  canvas.addEventListener('pointerup', stopDrag);
  canvas.addEventListener('pointercancel', stopDrag);
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    const factor = Math.exp(e.deltaY * 0.0012);
    camTarget.distance = clamp(camTarget.distance * factor, 0.32, 5.2);
    camCurrent.distance = camTarget.distance;
    markDirty();
  }, { passive: false });
  canvas.addEventListener('dblclick', () => selectCameraPreset(activeCamKey));

  // Keyboard shortcuts
  window.addEventListener('keydown', e => {
    if (e.target && ['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(e.target.tagName)) return;
    if (e.code === 'Space') { e.preventDefault(); sendControl({ action: 'toggle_pause' }); }
    else if (e.key === 'r' || e.key === 'R') sendControl({ action: 'break_now' });
    else if ((e.key === 'd' || e.key === 'D') && engineMode === 'pathtrace') togglePtDenoise();
    else if (e.key === '1') selectCameraPreset('overview');
    else if (e.key === '2') selectCameraPreset('closeup');
    else if (e.key === '3') selectCameraPreset('glass');
    else if (e.key === '4') selectCameraPreset('alpha');
  });

  syncLightSliders();

  const source = new EventSource('/events');
  function disconnected(text) {
    connected = false; resetMeter();
    if (!renderer && engineMode !== 'pathtrace') return;
    status(text, 'error');
    if (engineMode !== 'pathtrace' && !playback.queue.length) notice(text);
  }
  if (engineMode !== 'pathtrace') notice('等待球台状态');
  source.onmessage = event => {
    let s;
    try {
      s = JSON.parse(event.data);
      if (!Number.isFinite(s.time) || !Array.isArray(s.balls) || !Array.isArray(s.pocketed)) throw Error('无效的球台状态');
    } catch (error) { console.error(error); disconnected('状态数据异常'); return; }
    playback.push(s, !connected);
    if (s.physics_error) {
      if (s.physics_error !== lastPhysicsError) {
        lastPhysicsError = String(s.physics_error);
        status('物理仿真异常已暂停', 'error');
        showToast(`物理仿真异常已暂停（按 R 重开球恢复）：${lastPhysicsError}`, 'warn', 8000);
      }
    } else if (lastPhysicsError) {
      lastPhysicsError = '';
    }
    if (!connected && (renderer || engineMode === 'pathtrace')) {
      if (engineMode === 'pathtrace') {
        if (ptStreamOk) {
          status('真路径追踪运行中', 'live');
          notice('');
        } else if (hadSseConnected && ptAvailable) {
          status('路径追踪流重连中', 'error');
          ptStreamRetryMs = 250;
          connectPtStream();
        }
      } else {
        status('WebGL 2 预览运行中', 'live');
        notice('');
      }
    }
    connected = true; hadSseConnected = true; lastMessage = performance.now();
  };
  source.onerror = () => disconnected(source.readyState === EventSource.CLOSED ? '连接已关闭' : '连接中断，正在重连');

  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault(); renderer = null; resetMeter(); status('绘图中断', 'error'); notice('图形上下文丢失，等待恢复');
  });
  canvas.addEventListener('webglcontextrestored', () => {
    try {
      renderer = createRenderer(gl, g); forceDraw = true; lastFrame = 0;
      status(connected ? '运行中' : '等待连接', connected ? 'live' : 'error');
      notice(playback.queue.length ? '' : '等待球台状态');
    } catch (error) { console.error(error); status('无法绘制', 'error'); notice('未能恢复 WebGL 2，请刷新重试'); }
  });
  document.addEventListener('visibilitychange', () => {
    lastFrame = 0; forceDraw = true; resetMeter();
  });

  function stepCamera(dt) {
    const k = 1 - Math.exp(-8.5 * dt);
    let moved = false;
    for (let i = 0; i < 3; i++) {
      const diff = camTarget.target[i] - camCurrent.target[i];
      if (Math.abs(diff) > 1e-4) { camCurrent.target[i] += diff * k; moved = true; }
      else camCurrent.target[i] = camTarget.target[i];
    }
    const yawDiff = Math.atan2(Math.sin(camTarget.yaw - camCurrent.yaw), Math.cos(camTarget.yaw - camCurrent.yaw));
    if (Math.abs(yawDiff) > 1e-4) { camCurrent.yaw += yawDiff * k; moved = true; }
    else camCurrent.yaw = camTarget.yaw;
    for (const prop of ['pitch', 'distance', 'fov']) {
      const diff = camTarget[prop] - camCurrent[prop];
      if (Math.abs(diff) > 1e-4) { camCurrent[prop] += diff * k; moved = true; }
      else camCurrent[prop] = camTarget[prop];
    }
    return moved;
  }

  function stepOrbitLights(dt) {
    if (!renderState.orbitLight || dt <= 0) return false;
    renderState.orbitPhase += dt * 0.72;
    const p = renderState.orbitPhase;
    renderState.lampPos[0] = 0.82 * Math.sin(p);
    renderState.lampPos[1] = 0.12 + 0.56 * Math.sin(p * 0.5);
    renderState.lampPos[2] = 1.18 + 0.24 * Math.cos(p * 0.7);
    renderState.fillPos[0] = 0.72 + 0.58 * Math.cos(p * 1.15);
    renderState.fillPos[1] = 1.08 + 0.22 * Math.sin(p * 1.15);
    renderState.fillPos[2] = 0.78 + 0.26 * Math.sin(p * 0.85);
    syncLightSliders();
    return true;
  }

  function frame(now) {
    const dt = lastFrame ? Math.min(0.15, (now - lastFrame) / 1000) : 0;
    lastFrame = now;
    const latestSnap = playback.queue.length ? playback.queue[playback.queue.length - 1] : null;
    const isPaused = !!(latestSnap && latestSnap.paused);
    if (connected && !isPaused && now - lastMessage > 5000) disconnected('状态更新中断');
    if (engineMode === 'pathtrace') {
      if (connected && playback.queue.length) {
        const sample = playback.sample(dt);
        updateScore(sample, Math.max(sample.time, playback.cursor));
      }
      requestAnimationFrame(frame);
      return;
    }
    if (renderer) {
      const resized = renderer.resize();
      if (resized) resetMeter();
      const camMoved = stepCamera(dt);
      const lightMoved = stepOrbitLights(dt);
      if (camMoved || lightMoved) renderer.markDirty();
      const dirty = renderer.isDirty();
      if (connected || resized || forceDraw || camMoved || lightMoved || dirty) {
        if (connected && playback.queue.length) {
          const sample = playback.sample(dt);
          updateScore(sample, Math.max(sample.time, playback.cursor));
        }
        const drawn = renderer.draw(playback.data, playback.count || 0, renderState, forceDraw);
        forceDraw = false;
        if (connected) {
          if (!measureSince) { measureSince = now; frames = 0; }
          else if (drawn) frames++;
          if (now - measureSince >= 1000) {
            const fpsText = frames ? `${(frames * 1000 / (now - measureSince)).toFixed(1)} FPS` : '画面静止';
            $('fps').textContent = fpsText;
            $('fps-overlay').textContent = fpsText;
            frames = 0; measureSince = now;
          }
        }
      }
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

start().catch(error => { console.error(error); status('无法绘制', 'error'); notice('球台渲染初始化失败'); });
