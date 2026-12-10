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
const LAMP = [0,-.52,1.37], LAMP_HALF_SIZE = [.79,.30];
const lampSampleX = LAMP_HALF_SIZE[0]/Math.sqrt(3), lampSampleY = LAMP_HALF_SIZE[1]/Math.sqrt(3);

function causticVisibility(data, count, slot, radius) {
  const at = slot*8;
  const x = data[at], y = data[at+1], z = data[at+2];
  const inverseDiameter2 = 1/(4*radius*radius);
  let total = 0;
  // Four quadrature points on the lamp. At each point, project neighboring
  // spheres onto the lens aperture along parallel rays from the emitter.
  for (let sx=-1; sx<=1; sx+=2) {
    for (let sy=-1; sy<=1; sy+=2) {
      const lx = LAMP[0]+sx*lampSampleX-x, ly = LAMP[1]+sy*lampSampleY-y, lz = LAMP[2]-z;
      const inverseDistance = 1/Math.sqrt(lx*lx+ly*ly+lz*lz);
      const nx = lx*inverseDistance, ny = ly*inverseDistance, nz = lz*inverseDistance;
      let visible = 1;
      for (let i=0; i<count; i++) {
        if (i === slot) continue;
        const off = i*8;
        const dx = data[off]-x, dy = data[off+1]-y, dz = data[off+2]-z;
        const front = dx*nx+dy*ny+dz*nz;
        if (front <= 0) continue;
        const q2 = (dx*dx+dy*dy+dz*dz-front*front)*inverseDiameter2;
        if (q2 >= 1) continue;
        // Overlap of equal projected disks, divided by the aperture area.
        const q = Math.sqrt(Math.max(0,q2));
        visible *= 1-2/Math.PI*(Math.acos(q)-q*Math.sqrt(1-q*q));
      }
      total += visible;
    }
  }
  return total*.25;
}

// Geometry is in metres, with the cloth at z = 0. All surfaces participate in depth testing.
const MAT = { floor: 0, cloth: 1, rubber: 2, wood: 3, trim: 4, brass: 5, sight: 6, liner: 7, lip: 8 };

function makeTable(g) {
  const vertices = [];
  function triangle(a, b, c, material) {
    const u = b.map((v, i) => v - a[i]);
    const v = c.map((n, i) => n - a[i]);
    const n = [u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0]];
    const len = Math.hypot(...n);
    if (len < 1e-12) return;
    for (const p of [a, b, c]) vertices.push(...p, n[0]/len, n[1]/len, n[2]/len, material);
  }
  function cap(points, material) {
    for (let i = 2; i < points.length; i++) triangle(points[0], points[i-1], points[i], material);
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
      const cx = (corner === 0 || corner === 3 ? 1 : -1) * (x-radius);
      const cy = (corner < 2 ? 1 : -1) * (y-radius);
      for (let step = 0; step <= 8; step++) {
        const angle = (corner + step / 8) * Math.PI / 2;
        points.push([cx + radius*Math.cos(angle), cy + radius*Math.sin(angle), z]);
      }
    }
    return points;
  }
  const hx = g.length/2, hy = g.width/2, ox = hx + g.rail_width, oy = hy + g.rail_width;
  const points = g.cushions.flat();
  const ix = Math.max(...points.map(p => Math.abs(p[0]))) - .001;
  const iy = Math.max(...points.map(p => Math.abs(p[1]))) - .001;
  const railZ = g.radius * 1.57;
  const outer = (inset, z) => roundedRect(ox-inset, oy-inset, z, .06);
  const inner = (inset, z) => roundedRect(ix+inset, iy+inset, z, .018);
  const floorZ = -Math.max(.25, ...g.pockets.map(p => p.depth + .05));
  cap([[-12,-12,floorZ], [12,-12,floorZ], [12,12,floorZ], [-12,12,floorZ]], MAT.floor);
  cap(outer(.025, 0), MAT.cloth);
  // A bevel and a fine metal stringer follow the entire wooden skirt.
  const railSkirt = [[.039,-.14], [.030,-.135], [.012,-.070], [.010,-.063], [.010,-.060], [.001,-.019], [0,-.010], [0,railZ-.009], [.008,railZ]];
  const finish = [MAT.trim, MAT.wood, MAT.trim, MAT.brass, MAT.wood, MAT.trim, MAT.wood, MAT.wood];
  for (let i = 0; i < finish.length; i++) join(outer(...railSkirt[i]), outer(...railSkirt[i+1]), finish[i]);
  join(outer(.008, railZ), inner(.003, railZ), MAT.wood);
  join(inner(.003, railZ), inner(0, railZ-.004), MAT.wood);
  join(inner(0, railZ-.004), inner(0, .0001), MAT.wood);

  for (const outline of g.cushions) {
    let area = 0;
    for (let i = 0; i < outline.length; i++) {
      const a = outline[i], b = outline[(i+1) % outline.length];
      area += a[0]*b[1] - a[1]*b[0];
    }
    const ccw = area > 0 ? outline : outline.slice().reverse();
    const inward = ccw.map(([x,y], i) => {
      const [bx,by] = ccw[(i+1) % ccw.length];
      const len = Math.hypot(bx-x, by-y);
      return [(y-by)/len, (bx-x)/len];
    });
    const layer = (inset, z) => ccw.map(([x,y], i) => {
      const a = inward[(i+ccw.length-1) % ccw.length], b = inward[i];
      const scale = inset / Math.max(.1, 1 + a[0]*b[0] + a[1]*b[1]);
      return [x + scale*(a[0]+b[0]), y + scale*(a[1]+b[1]), z];
    });
    const foot = layer(.009,.0002), nose = layer(0,g.radius*1.18), shoulder = layer(.002,railZ-.004), top = layer(.006,railZ);
    join(foot, nose, MAT.rubber);
    join(nose, shoulder, MAT.rubber);
    join(shoulder, top, MAT.rubber);
    cap(top, MAT.rubber);
  }

  for (const p of g.pockets) {
    // The shelf is a chord, so the slate edge and the wall under it share two exact endpoints.
    const endAngle = Math.acos(clamp(p.shelf / p.opening, -1, 1));
    function wall(radius, z, angle) {
      const ring = [];
      for (let i = 0; i <= 80; i++) {
        const theta = (2*i/80 - 1)*angle;
        const a = radius*Math.cos(theta), b = radius*Math.sin(theta);
        ring.push([p.x + a*p.dx - b*p.dy, p.y + a*p.dy + b*p.dx, z]);
      }
      return ring;
    }
    const mouth = wall(p.opening, 0, endAngle);
    const seam = wall(p.opening*.96, -.016, endAngle);
    const bottom = wall(p.opening*.72, -p.depth, endAngle);
    join(mouth, seam, MAT.liner);
    join(seam, bottom, MAT.liner);
    cap(bottom, MAT.liner);
    // Only the portion of this upper bore inside a wooden rail is visible.
    join(wall(p.opening, railZ, Math.PI), wall(p.opening, 0, Math.PI), MAT.lip);
  }
  function diamond(x, y, dx, dy) {
    cap([[x+dx,y,railZ+.00015], [x,y+dy,railZ+.00015], [x-dx,y,railZ+.00015], [x,y-dy,railZ+.00015]], MAT.sight);
  }
  for (const sign of [-1, 1]) {
    for (const i of [-3,-2,-1,1,2,3]) diamond(hx*i/4, sign*(iy+oy)/2, .005, .011);
    for (const i of [-1,0,1]) diamond(sign*(ix+ox)/2, hy*i/2, .011, .005);
  }
  return { vertices: new Float32Array(vertices), inner: [ix,iy], outer: [ox,oy] };
}

const header = '#version 300 es\nprecision highp float;\nprecision highp int;\n';
const pocketUniforms = `
uniform vec4 uPockets[6]; // xy, opening radius, shelf projection
uniform vec2 uDirections[6];
float slateCut(vec2 p) {
  float cut = 1.0;
  for (int i = 0; i < 6; i++) {
    vec2 d = p - uPockets[i].xy;
    cut = min(cut, max(length(d)-uPockets[i].z, uPockets[i].w-dot(d,uDirections[i])));
  }
  return cut;
}`;

const glassMaterial = `
bool glassBall(int id) { return id == ${GLASS_CLEAR} || id == ${GLASS_AMBER}; }
float glassIor(int id) { return id == ${GLASS_AMBER} ? 1.47 : 1.52; }
vec3 glassAbsorption(int id) { return id == ${GLASS_AMBER} ? vec3(.18,6,45) : vec3(.35,.12,.28); }
`;
const lightSource = `
const vec3 lamp = vec3(${LAMP.join(',')});
const vec2 lampHalfSize = vec2(${LAMP_HALF_SIZE.join(',')});
`;
const glassFocus = `
uniform vec2 uLensVisibility;
struct Focus { vec2 width; vec3 gain; };
Focus glassFocusAt(vec3 toLamp, float projection, float radius, int id, float strength) {
  float ior = glassIor(id);
  float inverseFocalLength = 2.0*(ior-1.0)/(radius*ior);
  float distance = length(toLamp);
  // Combine the projected aperture and rectangular emitter variances.
  float aperture = .5*(1.0+projection-projection*distance*inverseFocalLength);
  vec2 emitter = projection*lampHalfSize/(sqrt(3.0)*radius);
  vec2 slope = toLamp.xy/toLamp.z;
  vec2 width = sqrt(aperture*aperture*(1.0+slope*slope)+emitter*emitter+.025);
  float reflectance = (ior-1.0)/(ior+1.0);
  float transmission = 1.0-reflectance*reflectance;
  vec3 optical = transmission*transmission*exp(-glassAbsorption(id)*(2.0*radius));
  float incidence = toLamp.z/distance;
  float visible = id == ${GLASS_AMBER} ? uLensVisibility.y : uLensVisibility.x;
  return Focus(width,optical*(.35*strength*visible*incidence/(width.x*width.y)));
}
`;
const focusKernel = `
float focusDensity(float radius2) {
  return exp(-.5*radius2)*(1.0-smoothstep(6.25,9.0,radius2));
}
`;
const contactShadow = `
float shadowOpacity(vec2 contact, vec2 penumbra, float strength) {
  float soft = exp(-1.28*dot(penumbra,penumbra)), tight = exp(-4.0*dot(contact,contact));
  return strength*(.47*soft+.21*tight);
}
`;
const lighting = lightSource + `
const vec3 lampColor = vec3(6.7,6.1,5.3);
const vec3 fill = vec3(-.73,-.46,1.54);
float fifth(float x) { float x2 = x*x; return x2*x2*x; }
float textureBand(float extent) {
  return 1.0-smoothstep(.65,3.1,extent);
}
float footprint(vec3 p) {
  return max(length(dFdx(p)),length(dFdy(p)));
}
// Unit-amplitude wave and the gradient of its height field.
vec4 relief(vec3 p, vec3 frequency, float pixel, float depth) {
  float phase = dot(p,frequency), band = textureBand(length(frequency)*pixel);
  return band*vec4(sin(phase),depth*cos(phase)*frequency);
}
vec3 reliefNormal(vec3 n, vec3 gradient) {
  return normalize(n-gradient+n*dot(n,gradient));
}
vec3 displayColor(vec3 linear) {
  vec3 t = max(linear,vec3(0.0));
  t /= 1.0+t;
  return mix(12.92*t,1.055*pow(t,vec3(1.0/2.4))-.055,step(vec3(.0031308),t));
}
float roundedDistance(vec2 p, vec2 halfSize, float radius) {
  vec2 q = abs(p)-halfSize+radius;
  return min(max(q.x,q.y),0.0) + length(max(q,vec2(0.0))) - radius;
}
float broadLight(vec3 p, vec3 n) {
  vec3 toLamp = lamp-p;
  float distance2 = dot(toLamp,toLamp);
  vec3 key = toLamp*inversesqrt(distance2);
  float direct = max(dot(n,key),0.0)*key.z;
  return .28 + 2.2*direct/distance2 + .16*max(dot(n,normalize(fill-p)),0.0);
}
vec3 feltRadiance(vec3 p, vec3 n, float pixel, vec2 play, bool cushion, bool endRail) {
  vec3 yarn = endRail ? p.yxz : p;
  vec4 warp = relief(yarn,vec3(495.0,188.0,240.0),pixel,.00032);
  vec4 weft = relief(yarn,vec3(171.0,-540.0,260.0),pixel,.00024);
  vec3 slope = warp.yzw+weft.yzw;
  vec3 normal = reliefNormal(n,endRail ? slope.yxz : slope);
  float nap = .035*sin(39.0*p.x+17.0*p.y+.8*sin(12.0*p.y));
  float tone = .94+nap+.16*(.62*warp.x+.38*weft.x);
  vec3 base = (cushion ? vec3(.029,.205,.112) : vec3(.026,.236,.139))*tone;
  float light = broadLight(p,normal);
  if (!cushion) {
    vec2 edge = play-abs(p.xy);
    light *= .73+.27*smoothstep(-.006,.055,min(edge.x,edge.y));
    float spot = 1.0-smoothstep(.0035,.0055,length(p.xy-vec2(.5*play.x,0.0)));
    base = mix(base,vec3(.48,.58,.47),spot*.68);
  }
  return base*light;
}
float panel(vec2 p, vec2 center, vec2 size, float blur) {
  return 1.0-smoothstep(-blur,blur,max(abs(p.x-center.x)-size.x,abs(p.y-center.y)-size.y));
}
vec3 reflectedRoom(vec3 p, vec3 r, float roughness, float pixel) {
  vec3 low = mix(vec3(.032,.105,.065),vec3(.051,.034,.022),smoothstep(-.72,-.15,r.z));
  vec3 room = mix(low,vec3(.21,.24,.23),smoothstep(-.16,.53,r.z));
  float up = max(.10,r.z);
  vec2 ceiling = p.xy+(lamp.z-p.z)*r.xy/up;
  float blur = .018+(1.65*roughness*roughness+pixel)/up;
  float key = panel(ceiling,lamp.xy,lampHalfSize,blur);
  float rim = panel(ceiling,vec2(.62,.56),vec2(.46,.12),blur);
  float peak = 1.0/(1.0+4.5*roughness*roughness);
  return room+lampColor*(key+.32*rim)*peak*smoothstep(.08,.25,r.z);
}
`;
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
uniform vec3 uEye;
out vec4 color;
// Smooth value noise along the board. The returned gradient is in lattice space.
float woodLattice(vec2 p) {
  uvec2 k = uvec2(ivec2(p));
  uint h = k.x*0x9e3779b9u ^ k.y*0x85ebca6bu;
  h = (h^(h>>16u))*0x7feb352du;
  h = (h^(h>>15u))*0x846ca68bu;
  h ^= h>>16u;
  return float(h>>8u)*(2.0/16777216.0)-1.0;
}
vec3 woodBand(vec2 p) {
  vec2 cell = floor(p), f = fract(p);
  vec2 weight = f*f*(3.0-2.0*f), derivative = 6.0*f*(1.0-f);
  float a = woodLattice(cell), b = woodLattice(cell+vec2(1,0));
  float c = woodLattice(cell+vec2(0,1)), d = woodLattice(cell+vec2(1,1));
  float lo = mix(a,b,weight.x), hi = mix(c,d,weight.x);
  return vec3(mix(lo,hi,weight.y),derivative.x*mix(b-a,d-c,weight.y),derivative.y*(hi-lo));
}
void main() {
  vec2 p = world.xy;
  vec3 n = normalize(norm);
  vec3 dx = dFdx(world), dy = dFdy(world);
  float pixel = max(length(dx),length(dy));
  vec3 light = normalize(vec3(-0.45,0.55,1.0));
  float key = max(dot(n,light),0.0);
  float falloff = 1.0 / (1.0 + 0.17*dot(p,p));
  float shade = 0.35 + (0.46+0.42*falloff)*key + 0.10*max(n.z,0.0);
  vec3 base;
  if (mat == ${MAT.floor}) {
    float distance = roundedDistance(p-vec2(.018,-.038), uOuter-vec2(.023), .07);
    float penumbra = smoothstep(-.045,.14,distance);
    base = vec3(.019,.027,.024) * (0.34 + 0.66*penumbra) / (1.0 + .055*dot(p,p));
    shade = 1.0;
  } else if (mat == ${MAT.cloth} || mat == ${MAT.rubber}) {
    if (mat == ${MAT.cloth} && slateCut(p) < 0.0) discard;
    bool endRail = uOuter.x-abs(p.x) < uOuter.y-abs(p.y);
    color = vec4(displayColor(feltRadiance(world,n,pixel,uPlay,mat==${MAT.rubber},
      mat==${MAT.rubber} && endRail)),1.0);
    return;
  } else if (mat == ${MAT.liner} || mat == ${MAT.lip}) {
    if (mat == ${MAT.lip} && (roundedDistance(p,uInner,.018)<-.0001 || roundedDistance(p,uOuter,.06)>.0001)) discard;
    vec4 pebble = relief(world,vec3(495,-670,410),pixel,.00015);
    n = reliefNormal(n,pebble.yzw);
    base = vec3(.039,.027,.021)*(.88+.12*pebble.x)*(.28+.72*smoothstep(-.10,.04,world.z));
    base += vec3(.030,.022,.016)*fifth(1.0-abs(dot(n,uEye)));
    shade = broadLight(world,n);
  } else {
    float bore = 1.0;
    for (int i=0; i<6; i++) bore = min(bore,length(p-uPockets[i].xy)-uPockets[i].z);
    if (bore < 0.0) discard;
    if (mat == ${MAT.wood}) {
      bool endRail = uOuter.x-abs(p.x) < uOuter.y-abs(p.y);
      float along = endRail ? p.y : p.x;
      float across = endRail ? p.x : p.y;
      vec3 warp = woodBand(vec2(3.0*along,14.0*across));
      float crossGrain = across+.42*world.z+.019*warp.x;
      float bend = 1.0+.266*warp.z;
      vec3 crossGradient = vec3(.057*warp.y,bend,.42);
      if (endRail) crossGradient = crossGradient.yxz;
      float alongExtent = endRail ? abs(dx.y)+abs(dy.y) : abs(dx.x)+abs(dy.x);
      float crossExtent = abs(dot(crossGradient,dx))+abs(dot(crossGradient,dy));
      vec2 extent = vec2(alongExtent,crossExtent)*6.2831853;
      float figureBand = textureBand(dot(vec2(6,47),extent));
      float growthBand = textureBand(dot(vec2(16,232),extent));
      float poreBand = textureBand(dot(vec2(73,660),extent));
      float figure = figureBand > 0.0 ? figureBand*woodBand(vec2(6.0*along,47.0*crossGrain)).x : 0.0;
      vec3 growth = growthBand > 0.0 ? growthBand*woodBand(vec2(16.0*along,232.0*crossGrain)) : vec3(0.0);
      vec3 pores = poreBand > 0.0 ? poreBand*woodBand(vec2(73.0*along,660.0*crossGrain)) : vec3(0.0);
      float rings = clamp(.52+.16*figure+.27*growth.x+.09*pores.x,0.0,1.0);
      vec3 alongAxis = endRail ? vec3(0,1,0) : vec3(1,0,0);
      vec3 slope = (.00352*growth.y+.003431*pores.y)*alongAxis+(.05104*growth.z+.03102*pores.z)*crossGradient;
      n = reliefNormal(n,slope);
      base = mix(vec3(.046,.016,.006),vec3(.318,.133,.050),rings);
      base = mix(vec3(.045,.031,.023),base,smoothstep(.021,.024,bore));
      float varnish = .044+.956*fifth(1.0-max(dot(n,uEye),0.0));
      base += varnish*reflectedRoom(world,reflect(-uEye,n),.24+.14*rings,pixel);
      shade = broadLight(world,n);
    } else if (mat == ${MAT.sight}) base = vec3(.81,.77,.59);
    else if (mat == ${MAT.brass}) base = vec3(.49,.32,.13);
    else base = vec3(.034,.025,.019);
  }
  color = vec4(displayColor(base*shade),1.0);
}`;

function makeSphere() {
  const rows = 32, cols = 48;
  const south = 1 + (rows-1)*cols;
  const pos = new Float32Array((south+1)*3);
  const indices = new Uint16Array((rows-1)*cols*6);
  pos[2] = 1;
  pos[south*3+2] = -1;

  const longitude = new Float64Array(cols*2);
  for (let i=0; i<cols; i++) {
    const phi = TAU*i/cols;
    longitude[i*2] = Math.cos(phi);
    longitude[i*2+1] = Math.sin(phi);
  }
  for (let j=1; j<rows; j++) {
    const theta = Math.PI*j/rows;
    const radius = Math.sin(theta), z = Math.cos(theta);
    for (let i=0; i<cols; i++) {
      const at = (1+(j-1)*cols+i)*3;
      pos[at] = radius*longitude[i*2];
      pos[at+1] = radius*longitude[i*2+1];
      pos[at+2] = z;
    }
  }

  // Wrap the longitude seam and use one vertex at each pole.
  let at = 0;
  for (let j=0; j<rows; j++) {
    const upper = 1+(j-1)*cols, lower = upper+cols;
    for (let i=0; i<cols; i++) {
      const next = (i+1)%cols;
      if (j<rows-1) {
        indices[at++] = j===0 ? 0 : upper+i;
        indices[at++] = lower+i;
        indices[at++] = lower+next;
      }
      if (j>0) {
        indices[at++] = upper+i;
        indices[at++] = j===rows-1 ? south : lower+next;
        indices[at++] = upper+next;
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
  norm = unitNormal; world = ball.xyz + norm*uRadius; number = int(ball.w);
  center = ball.xyz; rotation = orientation;
  // Inverse rolling rotation maps the visible normal into the ball's painted frame.
  vec3 q = -orientation.xyz;
  local = norm + 2.0*cross(q,cross(q,norm)+orientation.w*norm);
  gl_Position = uProjection * vec4(world,1.0);
}`;
const ballFrag = header + pocketUniforms + glassMaterial + lighting + glassFocus + focusKernel + contactShadow + `
in vec3 norm, world, local;
flat in vec3 center;
flat in vec4 rotation;
flat in int number;
uniform vec3 uEye;
uniform float uRadius;
uniform float uPocketDepth;
uniform vec2 uPlay, uOuter;
uniform int uBallCount;
// The same two vec4 records per ball as in the instance buffer.
uniform vec4 uBalls[${BALL_COUNT*2}];
uniform sampler2D uNumbers;
out vec4 color;

struct Finish { vec3 base, f0, slope; float roughness; };
Finish ballFinish(int id, vec3 p, float pixel) {
  vec3 base = vec3(0.0), f0 = vec3(.044), slope = vec3(0.0);
  float roughness = .18;
  vec4 grain;
  switch (id) {
    case 0:
      base = mix(vec3(.88,.83,.69),vec3(.48,.046,.041),
        smoothstep(.993-.14*pixel,.994+.14*pixel,max(abs(p.x),max(abs(p.y),abs(p.z)))));
      break;
    case 1:
      grain = relief(p,vec3(29,37,53),pixel,.00019/uRadius);
      base = vec3(.89,.78,.58)*(.91+.08*grain.x);
      roughness = .52+.10*grain.x; slope = grain.yzw;
      break;
    case 2:
      f0 = vec3(.955,.614,.358); roughness = .14;
      break;
    case 3:
      grain = relief(p,vec3(5,24,69),pixel,.000065/uRadius);
      f0 = vec3(.63,.68,.73); roughness = .27+.07*grain.x; slope = grain.yzw;
      break;
    case 4: {
      float phase = 13.0*(p.y+.21*sin(8.0*p.z)+.07*sin(17.0*p.x));
      float vein = 1.0-abs(sin(phase));
      vein *= vein; vein *= vein; vein *= vein;
      vein = mix(.0714,vein,textureBand(68.0*pixel));
      grain = relief(p,vec3(13,47,-24),pixel,.00015/uRadius);
      base = mix(vec3(.64,.53,.78),vec3(.18,.104,.31),vein);
      roughness = .41+.11*grain.x; slope = grain.yzw;
      break;
    }
    case 5: {
      float bend = 2.8*sin(3.76*p.x+1.54*p.z)+1.5*sin(9.17*p.x+3.71*p.y);
      float rings = sin(51.0*p.z+31.0*p.y+bend)*textureBand(80.0*pixel);
      float pores = sin(127.0*p.z+65.0*p.y+2.3*bend)*textureBand(175.0*pixel);
      grain = relief(p,vec3(12,30,76),pixel,.000075/uRadius);
      base = mix(vec3(.085,.027,.008),vec3(.57,.24,.067),.53+.27*rings+.12*pores);
      roughness = .24+.04*grain.x; slope = grain.yzw;
      break;
    }
    case 7: {
      grain = relief(p,vec3(52,24,34),pixel,.00024/uRadius);
      vec4 pebble = relief(p,vec3(-32,51,21),pixel,.00018/uRadius);
      base = vec3(.48,.047,.034)*(.85+.08*grain.x+.07*pebble.x);
      roughness = .74+.07*grain.x; slope = grain.yzw+pebble.yzw;
      break;
    }
    case 8:
      base = vec3(.009,.012,.014); roughness = .15;
      break;
    case 10:
      grain = relief(p,vec3(0,53,3),pixel,.00015/uRadius);
      f0 = vec3(.075,.39,.66); roughness = .24+.08*grain.x; slope = grain.yzw;
      break;
    case 11:
      grain = relief(p,vec3(42,4,54),pixel,.000045/uRadius);
      f0 = vec3(.91,.68,.32); roughness = .31+.05*grain.x; slope = grain.yzw;
      break;
    case 12:
      grain = relief(p,vec3(37,30,-49),pixel,.00013/uRadius);
      base = mix(vec3(.014,.05,.32),vec3(.09,.35,.73),.43+.35*grain.x);
      roughness = .18+.09*grain.x; slope = grain.yzw;
      break;
    case 13: {
      grain = relief(p,vec3(56,31,47),pixel,.00023/uRadius);
      vec4 pebble = relief(p,vec3(-31,35,44),pixel,.00018/uRadius);
      base = vec3(.24,.23,.22)*(.52+.28*grain.x+.13*pebble.x);
      roughness = .78+.11*grain.x; slope = grain.yzw+pebble.yzw;
      break;
    }
    case 14:
      grain = relief(p,vec3(22,41,-16),pixel,.000075/uRadius);
      base = mix(vec3(.12,.40,.20),vec3(.61,.82,.54),.56+.35*grain.x);
      roughness = .25+.07*grain.x; slope = grain.yzw;
      break;
    default:
      grain = relief(p,vec3(0,39,0),pixel,.00021/uRadius);
      f0 = vec3(.80,.82,.86); roughness = .12+.045*grain.x; slope = grain.yzw;
      break;
  }
  return Finish(base,f0,slope,roughness);
}

vec3 opaqueBall(Finish finish, vec3 p, vec3 n, vec3 eye, float pixel) {
  vec3 fresnel = finish.f0+(1.0-finish.f0)*fifth(1.0-max(dot(n,eye),0.0));
  vec3 mirror = reflectedRoom(p,reflect(-eye,n),finish.roughness,pixel);
  return finish.base*broadLight(p,n)*(1.0-fresnel)+mirror*fresnel;
}

// Reduced static geometry for secondary rays: flat slate, cushion faces,
// rail top and a tapered pocket. Primary rays still use the complete mesh.
vec3 throughScene(vec3 origin, vec3 ray, float pixel, int from, vec3 fromCenter, out int glassHit, out vec3 hitPoint) {
  const float farClip = 8.0;
  float closest = farClip;
  int surface = 0;
  vec3 normal = vec3(0,0,1);
  float railZ = 1.57*uRadius;
  if (ray.z < -.001 && origin.z >= railZ) {
    float distance = (railZ-origin.z)/ray.z;
    vec2 p = origin.xy+distance*ray.xy;
    if (roundedDistance(p,uOuter-.008,.06) <= 0.0 && any(greaterThan(abs(p),uPlay))) {
      bool bore = false;
      for (int i=0; i<6; i++) bore = bore || length(p-uPockets[i].xy) < uPockets[i].z;
      if (!bore && distance < closest) { closest = distance; surface = 3; }
    }
  }
  for (int axis=0; axis<2; axis++) {
    if (abs(ray[axis]) < .001 || abs(origin[axis]) > uPlay[axis]) continue;
    float side = sign(ray[axis]);
    float distance = (side*uPlay[axis]-origin[axis])/ray[axis];
    vec3 p = origin+distance*ray;
    if (distance >= 0.0 && distance < closest && abs(p[1-axis]) < uPlay[1-axis] &&
        p.z >= 0.0 && p.z <= railZ && slateCut(p.xy) >= 0.0) {
      closest = distance; surface = 2;
      normal = axis == 0 ? vec3(-side,0,0) : vec3(0,-side,0);
    }
  }
  if (ray.z < -.001) {
    float distance = max(0.0,-origin.z/ray.z);
    vec2 p = origin.xy+distance*ray.xy;
    if (distance < closest && roundedDistance(p,uOuter-.025,.06) <= 0.0) {
      if (origin.z >= 0.0 && slateCut(p) >= 0.0) {
        closest = distance; surface = 1; normal = vec3(0,0,1);
      } else {
        for (int i=0; i<6; i++) {
          vec4 pocket = uPockets[i];
          vec2 delta = p-pocket.xy;
          if (dot(delta,delta) > pocket.z*pocket.z || dot(delta,uDirections[i]) < pocket.w) continue;
          float bottom = max(distance,(-uPocketDepth-origin.z)/ray.z);
          // The liner narrows to 72% of the mouth radius at the bottom.
          float taper = .28*pocket.z/uPocketDepth;
          float width = pocket.z+taper*(origin.z+distance*ray.z);
          float dr = taper*ray.z;
          float a = dot(ray.xy,ray.xy)-dr*dr;
          float b = dot(delta,ray.xy)-width*dr;
          float c = min(0.0,dot(delta,delta)-width*width);
          float root = sqrt(max(0.0,b*b-a*c));
          float wall = b > 0.0 ? -c/max(1e-8,b+root) : (a > 1e-8 ? (root-b)/a : farClip);
          float liner = distance+wall;
          float hit = min(liner,bottom);
          if (hit < closest) {
            closest = hit; surface = 4;
            normal = liner < bottom ? normalize(vec3(-delta-wall*ray.xy,taper*width)) : vec3(0,0,1);
          }
          break;
        }
      }
    }
  }
  int ballIndex = -1;
  for (int i=0; i<uBallCount; i++) {
    vec4 ball = uBalls[2*i];
    int id = int(ball.w);
    if (id == number || id == from) continue;
    vec3 delta = ball.xyz-origin;
    float projected = dot(delta,ray);
    if (projected <= 0.0 || projected >= closest+uRadius) continue;
    vec3 perpendicular = delta-projected*ray;
    float span = uRadius*uRadius-dot(perpendicular,perpendicular);
    if (span < 0.0) continue;
    float distance = projected-sqrt(span);
    if (distance > .0001 && distance < closest) { closest = distance; ballIndex = i; }
  }
  hitPoint = origin+closest*ray;
  glassHit = -1;
  if (ballIndex >= 0) {
    vec4 ball = uBalls[2*ballIndex], q = uBalls[2*ballIndex+1];
    if (glassBall(int(ball.w))) {
      glassHit = ballIndex;
      return vec3(0);
    }
    vec3 n = normalize(hitPoint-ball.xyz), v = -q.xyz;
    vec3 localNormal = n+2.0*cross(v,cross(v,n)+q.w*n);
    float localPixel = pixel/uRadius;
    Finish finish = ballFinish(int(ball.w),localNormal,localPixel);
    vec3 slope = finish.slope+2.0*cross(q.xyz,cross(q.xyz,finish.slope)+q.w*finish.slope);
    return opaqueBall(finish,hitPoint,reliefNormal(n,slope),-ray,localPixel);
  }
  if (surface == 1 || surface == 2) {
    vec3 felt = feltRadiance(hitPoint,normal,pixel,uPlay,surface==2,abs(normal.x)>.5);
    if (surface == 1 && fromCenter.z > 0.0) {
      vec3 toLamp = lamp-fromCenter;
      float projection = fromCenter.z/toLamp.z;
      vec2 contact = (hitPoint.xy-fromCenter.xy)/uRadius;
      vec2 penumbra = contact+projection*toLamp.xy/uRadius;
      float shadow = shadowOpacity(contact,penumbra,.54*smoothstep(-.002,.018,fromCenter.z));
      Focus focus = glassFocusAt(toLamp,projection,uRadius,from,smoothstep(0.0,.018,fromCenter.z));
      vec2 q = penumbra/focus.width;
      vec3 lift = focus.gain*focusDensity(dot(q,q));
      felt = felt*(1.0-shadow+lift)+shadow*vec3(.00093,.00359,.00272);
    }
    return felt;
  }
  if (surface == 3) return vec3(.13,.054,.018)*broadLight(hitPoint,normal);
  if (surface == 4) {
    float depthLight = .28+.72*smoothstep(-.10,.04,hitPoint.z);
    return vec3(.039,.027,.021)*broadLight(hitPoint,normal)*depthLight;
  }
  return reflectedRoom(origin,ray,.28,pixel/uRadius);
}

// Add direct reflection and transmission at the two reciprocal interfaces.
// Trace at most the two glass balls in the scene.
vec3 glassRadiance(float pixel, float pocketLight) {
  vec3 incident = -uEye;
  vec3 offset = (world-center)/uRadius;
  vec3 transverse = offset-uEye*dot(offset,uEye);
  vec3 n = normalize(transverse+sqrt(max(0.0,1.0-dot(transverse,transverse)))*uEye);
  vec3 ballCenter = center, entry = center+uRadius*n;
  vec3 result = vec3(0), throughput = vec3(1);
  int id = number;
  for (int i=0; i<2; i++) {
    float ior = glassIor(id);
    vec3 absorption = glassAbsorption(id);
    vec3 inside = refract(incident,n,1.0/ior);
    float ci = max(-dot(incident,n),0.0), ct = max(-dot(inside,n),0.0);
    float rs = (ci-ior*ct)/(ci+ior*ct), rp = (ior*ci-ct)/(ior*ci+ct);
    float reflectance = .5*(rs*rs+rp*rp);
    result += throughput*reflectance*reflectedRoom(entry,reflect(incident,n),.035,pixel/uRadius)*pocketLight;
    float chord = 2.0*uRadius*ct;
    vec3 exitNormal = normalize(n+2.0*ct*inside);
    incident = refract(inside,-exitNormal,ior);
    if (dot(incident,incident) < .5 || reflectance >= .999) break;
    float transmittance = 1.0-reflectance;
    throughput *= transmittance*transmittance*exp(-absorption*chord);
    pixel *= 1.4+1.0/max(.13,ci);
    int glassHit;
    vec3 behind = throughScene(ballCenter+uRadius*exitNormal,incident,pixel,id,ballCenter,glassHit,entry);
    if (glassHit < 0) return result+throughput*behind;
    vec4 next = uBalls[2*glassHit];
    ballCenter = next.xyz; id = int(next.w);
    n = normalize(entry-ballCenter);
    pocketLight = .17+.83*smoothstep(-.105,.008,entry.z);
  }
  return result;
}

void main() {
  vec3 n = normalize(norm), l = normalize(local);
  float pixel = footprint(world), localPixel = footprint(l);
  float pocketLight = .17+.83*smoothstep(-.105,.008,world.z);
  vec3 radiance;
  if (glassBall(number)) {
    radiance = glassRadiance(pixel,pocketLight);
  } else {
    Finish finish = ballFinish(number,l,localPixel);
    if (number == 8) {
      float edge = max(.003,.5*localPixel);
      float badge = smoothstep(.895-edge,.895+edge,abs(l.z));
      vec2 stamp = clamp(.5+vec2(sign(l.z)*l.x,-l.y)/.89,.005,.995);
      float ink = texture(uNumbers,stamp).a;
      finish.base = mix(finish.base,mix(vec3(.91,.87,.73),vec3(.009,.012,.012),ink),badge);
    }
    vec3 q = rotation.xyz;
    vec3 slope = finish.slope+2.0*cross(q,cross(q,finish.slope)+rotation.w*finish.slope);
    radiance = opaqueBall(finish,world,reliefNormal(n,slope),uEye,localPixel)*pocketLight;
  }
  color = vec4(displayColor(radiance),1.0);
}`;
const shadowVert = header + glassMaterial + lightSource + `
layout(location=0) in vec2 corner;
layout(location=3) in vec4 ball;
uniform mat4 uProjection;
uniform float uRadius;
out vec2 offset, worldXY;
flat out float strength;
flat out vec2 shift;
void main() {
  strength = smoothstep(-.002,.018,ball.z);
  if (strength == 0.0) {
    gl_Position = vec4(2.0,0.0,0.0,1.0);
    return;
  }
  if (glassBall(int(ball.w))) strength *= .54;
  offset = corner*2.4;
  shift = .5*max(ball.z,0.0)*(ball.xy-lamp.xy)/((lamp.z-ball.z)*uRadius);
  worldXY = ball.xy+(offset+shift)*uRadius;
  gl_Position = uProjection * vec4(worldXY,.00022,1.0);
}`;
const shadowFrag = header + pocketUniforms + contactShadow + `
in vec2 offset, worldXY;
flat in float strength;
flat in vec2 shift;
out vec4 color;
void main() {
  if (slateCut(worldXY)<0.0) discard;
  float opacity = shadowOpacity(offset+shift,offset-shift,strength);
  color = vec4(.012,.046,.035,opacity);
}`;
const focusVert = header + glassMaterial + lightSource + glassFocus + `
layout(location=0) in vec2 corner;
layout(location=3) in vec4 ball;
uniform mat4 uProjection;
uniform vec3 uEye;
uniform float uRadius;
out vec2 worldXY, offset;
flat out vec3 gain;
void main() {
  int id = int(ball.w);
  if (!glassBall(id) || ball.z <= 0.0) {
    gl_Position = vec4(2.0,0.0,0.0,1.0);
    return;
  }
  vec3 toLamp = lamp-ball.xyz;
  float projection = ball.z/toLamp.z;
  Focus focus = glassFocusAt(toLamp,projection,uRadius,id,smoothstep(0.0,.018,ball.z));
  offset = corner*3.0;
  worldXY = ball.xy-projection*toLamp.xy+uRadius*focus.width*offset;
  gain = focus.gain;
  // Bias depth along the camera ray so the cloth and the spot share a screen-space mask.
  gl_Position = uProjection * vec4(vec3(worldXY,0)+uEye*(.00022/uEye.z),1);
}`;
const focusFrag = header + pocketUniforms + lighting + focusKernel + `
in vec2 worldXY, offset;
flat in vec3 gain;
uniform vec2 uPlay, uOuter;
out vec4 color;
void main() {
  float pixel = max(length(dFdx(worldXY)),length(dFdy(worldXY)));
  float radius2 = dot(offset,offset);
  if (radius2 >= 9.0 || slateCut(worldXY)<0.0 || roundedDistance(worldXY,uOuter-.025,.06)>0.0) discard;
  vec3 felt = feltRadiance(vec3(worldXY,0),vec3(0,0,1),pixel,uPlay,false,false);
  vec3 lift = displayColor(felt*(1.0+focusDensity(radius2)*gain))-displayColor(felt);
  color = vec4(lift,0.0);
}`;

function compileProgram(gl, vertex, fragment, names) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader,source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program,shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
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
  ctx.fillText('8',64,68);
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D,texture);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,sheet);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
}

function createRenderer(gl, g) {
  const surface = compileProgram(gl,staticVert,staticFrag,['uProjection','uPockets[0]','uDirections[0]','uInner','uOuter','uPlay','uEye']);
  const shadow = compileProgram(gl,shadowVert,shadowFrag,['uProjection','uPockets[0]','uDirections[0]','uRadius']);
  const focus = compileProgram(gl,focusVert,focusFrag,['uProjection','uPockets[0]','uDirections[0]','uRadius',
    'uPlay','uOuter','uEye','uLensVisibility']);
  const sphere = compileProgram(gl,ballVert,ballFrag,['uProjection','uEye','uRadius','uNumbers',
    'uPockets[0]','uDirections[0]','uPlay','uOuter','uPocketDepth','uBallCount','uBalls[0]','uLensVisibility']);
  const table = makeTable(g), balls = makeSphere();
  function vao() {
    const result = gl.createVertexArray(); gl.bindVertexArray(result); return result;
  }
  function buffer(target, data, usage=gl.STATIC_DRAW) {
    const buf = gl.createBuffer(); gl.bindBuffer(target,buf); gl.bufferData(target,data,usage); return buf;
  }
  function attr(index, size, stride, offset, divisor=0) {
    gl.enableVertexAttribArray(index);
    gl.vertexAttribPointer(index,size,gl.FLOAT,false,stride*4,offset*4);
    if (divisor) gl.vertexAttribDivisor(index,divisor);
  }
  const instances = buffer(gl.ARRAY_BUFFER,BALL_COUNT*8*4,gl.DYNAMIC_DRAW);
  const staticVAO = vao();
  buffer(gl.ARRAY_BUFFER,table.vertices); attr(0,3,7,0); attr(1,3,7,3); attr(2,1,7,6);
  const sphereVAO = vao();
  buffer(gl.ARRAY_BUFFER,balls.pos); attr(0,3,3,0);
  buffer(gl.ELEMENT_ARRAY_BUFFER,balls.indices);
  gl.bindBuffer(gl.ARRAY_BUFFER,instances); attr(3,4,8,0,1); attr(4,4,8,4,1);
  const shadowVAO = vao();
  buffer(gl.ARRAY_BUFFER,new Float32Array([-1,-1, 1,-1, -1,1, 1,1])); attr(0,2,2,0);
  // Keep the instance upload target and number texture bound for drawing.
  gl.bindBuffer(gl.ARRAY_BUFFER,instances); attr(3,4,8,0,1);
  eightBadge(gl);
  const pockets = g.pockets.flatMap(p => [p.x,p.y,p.opening,p.shelf]);
  const directions = g.pockets.flatMap(p => [p.dx,p.dy]);
  const passes = [surface,shadow,focus,sphere];
  for (const pass of passes) {
    gl.useProgram(pass.program);
    gl.uniform4fv(pass.uniforms['uPockets[0]'],pockets);
    gl.uniform2fv(pass.uniforms['uDirections[0]'],directions);
    if (pass !== surface) gl.uniform1f(pass.uniforms.uRadius,g.radius);
    if (pass !== shadow) {
      gl.uniform2f(pass.uniforms.uPlay,g.length/2,g.width/2);
      gl.uniform2fv(pass.uniforms.uOuter,table.outer);
    }
  }
  gl.useProgram(surface.program);
  gl.uniform2fv(surface.uniforms.uInner,table.inner);
  gl.useProgram(sphere.program);
  gl.uniform1i(sphere.uniforms.uNumbers,0);
  gl.uniform1f(sphere.uniforms.uPocketDepth,g.pockets[0].depth);
  gl.enable(gl.DEPTH_TEST); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(.10,.13,.12,1);
  const dims = gl.getParameter(gl.MAX_VIEWPORT_DIMS), maxBuffer = gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);
  let oldWidth = 0, oldHeight = 0, oldClientWidth = 0, oldClientHeight = 0;
  const lastDrawn = new Float32Array(BALL_COUNT*8);
  const lensVisibility = new Float32Array(2);
  let lastDrawnCount = -1, projectionChanged = false;
  function resize() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return false;
    const scale = Math.min(devicePixelRatio*Number(quality.value),dims[0]/width,dims[1]/height,maxBuffer/width,maxBuffer/height);
    const w = Math.max(1, Math.round(width*scale)), h = Math.max(1,Math.round(height*scale));
    const bufferChanged = w !== oldWidth || h !== oldHeight;
    if (!bufferChanged && width === oldClientWidth && height === oldClientHeight) return false;
    oldClientWidth = width; oldClientHeight = height;
    if (bufferChanged) {
      oldWidth = w; oldHeight = h; canvas.width = w; canvas.height = h;
      const dw = gl.drawingBufferWidth, dh = gl.drawingBufferHeight;
      gl.viewport(0,0,dw,dh);
      $('resolution').textContent = `${dw} × ${dh}`;
    }
    projectionChanged = true;
    const yaw = (width < height ? -Math.PI/2 : 0) + .026;
    const c=Math.cos(yaw), s=Math.sin(yaw), ct=Math.cos(.34), st=Math.sin(.34);
    const [ox,oy] = table.outer, aspect = width/height;
    const halfY = Math.max((Math.abs(c)*ox+Math.abs(s)*oy)/aspect, ct*(Math.abs(s)*ox+Math.abs(c)*oy)+st*.12)*1.055;
    const halfX = halfY*aspect, eye = [s*st,-c*st,ct];
    const matrix = new Float32Array([
      c/halfX, -s*ct/halfY, -eye[0]/5, 0,
      s/halfX,  c*ct/halfY, -eye[1]/5, 0,
      0,        st/halfY,   -eye[2]/5, 0,
      0,        .025*st/halfY, 0, 1
    ]);
    for (const pass of passes) {
      gl.useProgram(pass.program); gl.uniformMatrix4fv(pass.uniforms.uProjection,false,matrix);
      if (pass !== shadow) gl.uniform3fv(pass.uniforms.uEye,eye);
    }
    return true;
  }
  return {
    resize,
    draw(data,count,force=false) {
      let uploadNeeded = count !== lastDrawnCount;
      for (let i=0; !uploadNeeded && i<count*8; i++) {
        uploadNeeded = !Object.is(data[i],lastDrawn[i]);
      }
      if (!uploadNeeded && !force && !projectionChanged) return false;
      if (uploadNeeded) {
        lastDrawn.set(data);
        lastDrawnCount = count;
        lensVisibility.fill(1);
        for (let i=0; i<count; i++) {
          const at = i*8, id = data[at+3];
          if ((id === GLASS_CLEAR || id === GLASS_AMBER) && data[at+2] > 0) {
            lensVisibility[id === GLASS_AMBER ? 1 : 0] = causticVisibility(data,count,i,g.radius);
          }
        }
      }
      projectionChanged = false;
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(surface.program); gl.bindVertexArray(staticVAO);
      gl.drawArrays(gl.TRIANGLES,0,table.vertices.length/7);
      if (!count) return true;
      if (uploadNeeded) gl.bufferSubData(gl.ARRAY_BUFFER,0,data,0,count*8);
      gl.useProgram(shadow.program); gl.bindVertexArray(shadowVAO);
      gl.enable(gl.BLEND); gl.depthMask(false);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,count);
      // Add the spots after all contact shadows so ball ordering cannot dim them.
      gl.useProgram(focus.program); gl.blendFuncSeparate(gl.ONE,gl.ONE,gl.ZERO,gl.ONE);
      if (uploadNeeded) gl.uniform2fv(focus.uniforms.uLensVisibility,lensVisibility);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,count);
      gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.BLEND); gl.depthMask(true);
      gl.useProgram(sphere.program); gl.bindVertexArray(sphereVAO);
      if (uploadNeeded) {
        gl.uniform1i(sphere.uniforms.uBallCount,count);
        gl.uniform4fv(sphere.uniforms['uBalls[0]'],data,0,count*8);
        gl.uniform2fv(sphere.uniforms.uLensVisibility,lensVisibility);
      }
      gl.drawElementsInstanced(gl.TRIANGLES,balls.indices.length,gl.UNSIGNED_SHORT,0,count);
      return true;
    }
  };
}

// Interpolate two authoritative snapshots by ID. Playback never advances beyond the newest sample.
class Playback {
  constructor(radius) {
    this.radius = radius;
    this.queue = [];
    this.head = 0;
    this.cursor = 0;
    this.period = 1/30;
    this.data = new Float32Array(BALL_COUNT*8);
    this.last = new Float64Array(BALL_COUNT*7);
    this.visible = new Uint8Array(BALL_COUNT);
    this.nextVisible = new Uint8Array(BALL_COUNT);
  }
  push(s, reconnect) {
    const q = this.queue, prev = q[q.length-1];
    let head = this.head;
    const gap = prev ? s.time-prev.time : 0;
    if (!prev || reconnect || prev.racks !== s.racks || gap<0 || gap>.75) {
      q.length = 0; head = 0; this.visible.fill(0); this.cursor = s.time - .10;
    } else if (gap === 0) {
      q.pop();
    } else {
      this.period += .12*(gap-this.period);
    }
    s.byId = new Array(BALL_COUNT);
    for (const b of s.balls) s.byId[b[0]] = b;
    q.push(s);
    while (q.length-head>2 && q[head+1].time<s.time-1) head++;
    // Compact in batches to release consumed snapshots.
    if (head >= 32) {
      q.splice(0,head);
      head = 0;
    }
    this.head = head;
  }
  pack(id,x,y,z,index) {
    const last=this.last, at=id*7;
    const offset=index*8, data=this.data;
    // Slots past the previous count can still contain older instance data.
    if (this.visible[id] && index<this.count && data[offset+3]===id &&
        Object.is(x,last[at]) && Object.is(y,last[at+1]) && Object.is(z,last[at+2])) {
      this.nextVisible[id]=1;
      return;
    }
    let qx, qy, qz, qw;
    if (this.visible[id]) {
      const dx=x-last[at], dy=y-last[at+1], distance=Math.hypot(dx,dy);
      qx=last[at+3]; qy=last[at+4]; qz=last[at+5]; qw=last[at+6];
      if (distance>1e-8 && distance<this.radius*6 && Math.min(last[at+2],z)>=this.radius-.001) {
        const angle = .5*distance/this.radius, k = Math.sin(angle)/distance;
        const ax=-dy*k, ay=dx*k, w=Math.cos(angle);
        const nx=w*qx+ax*qw+ay*qz, ny=w*qy+ay*qw-ax*qz;
        const nz=w*qz+ax*qy-ay*qx, nw=w*qw-ax*qx-ay*qy;
        const inv=1/Math.hypot(nx,ny,nz,nw);
        qx=nx*inv; qy=ny*inv; qz=nz*inv; qw=nw*inv;
      }
    } else {
      // Start with a visible number patch, slightly differently oriented on each ball.
      const angle=.20*Math.sin(id*4.13);
      qx=Math.sin(angle); qy=0; qz=0; qw=Math.cos(angle);
    }
    last[at]=x; last[at+1]=y; last[at+2]=z; last[at+3]=qx; last[at+4]=qy; last[at+5]=qz; last[at+6]=qw;
    data[offset]=x; data[offset+1]=y; data[offset+2]=z; data[offset+3]=id;
    data[offset+4]=qx; data[offset+5]=qy; data[offset+6]=qz; data[offset+7]=qw;
    this.nextVisible[id]=1;
  }
  sample(dt) {
    const q=this.queue, newest=q[q.length-1];
    const delay=clamp(this.period*2.1,.075,.32);
    const error=newest.time-delay-this.cursor;
    if (error>.4) { this.cursor=newest.time-delay; this.visible.fill(0); }
    this.cursor=Math.min(newest.time,this.cursor+dt*clamp(1+error*2,.82,1.3));
    let head = this.head;
    while (head+1<q.length && q[head+1].time<=this.cursor) head++;
    this.head = head;
    const a=q[head], b=q[head+1], t=b ? clamp((this.cursor-a.time)/(b.time-a.time),0,1) : 0;
    const nextById = b?.byId;
    const respotHeight = this.radius-.001;
    this.nextVisible.fill(0);
    let index=0;
    for (const ball of a.balls) {
      const id=ball[0], x=ball[1], y=ball[2], z=ball[3];
      const next=nextById?.[id];
      // A fallen cue ball can return to the cloth between two network samples.
      const respotted = next && z<respotHeight && next[3]>=respotHeight;
      if (next && !respotted) this.pack(id,x+(next[1]-x)*t,y+(next[2]-y)*t,z+(next[3]-z)*t,index++);
      else this.pack(id,x,y,z,index++);
    }
    this.visible.set(this.nextVisible);
    this.count=index;
    return a;
  }
}

let scoreState=null, clockSecond=-1;
function updateScore(s, time) {
  if (scoreState !== s) {
    if (scoreState?.racks !== s.racks) $('rack').textContent=String(s.racks);
    if (scoreState?.shots !== s.shots) $('shots').textContent=String(s.shots);
    if (!scoreState || s.pocketed.length!==scoreState.pocketed.length || s.pocketed.some((id,i)=>id!==scoreState.pocketed[i])) {
      const row=$('pocketed'); row.replaceChildren();
      if (!s.pocketed.length) {
        const empty=document.createElement('span'); empty.className='empty'; empty.textContent='暂无'; row.append(empty);
      }
      for (const id of s.pocketed) {
        const chip=document.createElement('span'), number=document.createElement('b');
        chip.className='ball-chip'+(id>8 ? ' stripe' : ''); chip.style.setProperty('--ball',ballColor(id));
        chip.title=id===0 ? '母球' : `${id} 号球`; number.textContent=id===0 ? '白' : String(id);
        chip.append(number); row.append(chip);
      }
    }
    scoreState=s;
  }
  const sec=Math.floor(Math.max(0,time));
  if (sec!==clockSecond) { $('clock').textContent=`${Math.floor(sec/60)}:${String(sec%60).padStart(2,'0')}`; clockSecond=sec; }
}
function status(text,state) {
  const node=$('status');
  if (node.textContent!==text) { node.textContent=text; node.dataset.state=state; }
}
function notice(text) {
  const node=$('notice'); node.textContent=text; node.hidden=!text;
}

async function start() {
  const gl=canvas.getContext('webgl2',{alpha:false,antialias:true,depth:true,powerPreference:'high-performance'});
  if (!gl) { status('无法绘制','error'); notice('此浏览器未启用 WebGL 2'); return; }
  let g;
  try {
    const response=await fetch('/geometry',{cache:'no-store'});
    if (!response.ok) throw Error(`HTTP ${response.status}`);
    g=await response.json();
  } catch (error) {
    console.error(error); status('连接失败','error'); notice('未能读取球台，请刷新重试'); return;
  }
  let renderer=createRenderer(gl,g);
  const playback=new Playback(g.radius);
  const source=new EventSource('/events');
  let connected=false, lastMessage=0, lastFrame=0, frames=0, measureSince=0, forceDraw=true;
  function resetMeter() { frames=0; measureSince=0; $('fps').textContent='— FPS'; }
  function disconnected(text) {
    connected=false; resetMeter();
    if (!renderer) return;
    status(text,'error');
    if (!playback.queue.length) notice(text);
  }
  notice('等待球台状态');
  source.onmessage=event=>{
    let s;
    try {
      s=JSON.parse(event.data);
      if (!Number.isFinite(s.time) || !Array.isArray(s.balls) || !Array.isArray(s.pocketed)) throw Error('无效的球台状态');
    } catch (error) { console.error(error); disconnected('状态数据异常'); return; }
    playback.push(s,!connected);
    if (!connected && renderer) { status('运行中','live'); notice(''); }
    connected=true; lastMessage=performance.now();
  };
  source.onerror=()=>disconnected(source.readyState===EventSource.CLOSED ? '连接已关闭' : '连接中断，正在重连');
  canvas.addEventListener('webglcontextlost',event=>{
    event.preventDefault(); renderer=null; resetMeter(); status('绘图中断','error'); notice('图形上下文丢失，等待恢复');
  });
  canvas.addEventListener('webglcontextrestored',()=>{
    try {
      renderer=createRenderer(gl,g); forceDraw=true; lastFrame=0;
      status(connected ? '运行中' : '等待连接',connected ? 'live' : 'error');
      notice(playback.queue.length ? '' : '等待球台状态');
    } catch (error) { console.error(error); status('无法绘制','error'); notice('未能恢复 WebGL 2，请刷新重试'); }
  });
  document.addEventListener('visibilitychange',()=>{
    lastFrame=0; forceDraw=true; resetMeter();
  });
  function frame(now) {
    const dt=lastFrame ? Math.min(.15,(now-lastFrame)/1000) : 0;
    lastFrame=now;
    if (connected && now-lastMessage>5000) disconnected('状态更新中断');
    if (renderer) {
      const resized=renderer.resize();
      if (resized) resetMeter();
      if (connected || resized || forceDraw) {
        if (connected && playback.queue.length) {
          const sample=playback.sample(dt);
          updateScore(sample,Math.max(sample.time,playback.cursor));
        }
        const drawn = renderer.draw(playback.data,playback.count || 0,forceDraw);
        forceDraw=false;
        if (connected) {
          if (!measureSince) { measureSince=now; frames=0; }
          else if (drawn) frames++;
          if (now-measureSince>=1000) {
            $('fps').textContent=frames ? `${(frames*1000/(now-measureSince)).toFixed(1)} FPS` : '画面静止';
            frames=0; measureSince=now;
          }
        }
      }
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
start().catch(error=>{ console.error(error); status('无法绘制','error'); notice('球台渲染初始化失败'); });
