// The page's vertices, made inside its own WebGL2 (transform feedback): the nodes' moves (nodes.js) go up as one small texture, positions
// and normals land in the buffers the page's materials already read. Any shader keeps working, and nothing comes back.
//   MOVE  position = rest + the mix of its nodes' moves, then out of what presses, vertex by vertex, + the cup's press
//   TURN  normal: the turn of the one summed over the triangles around, applied to the file's own. Once, after everything else
import { GLBufferAttribute, Matrix4 } from "three";
import { rows } from "./contact.js";
import { MAX } from "./near.js";

const WIDE = 128, PW = 256, AW = 1024; // texels per row: nodes and forces, positions, the lists of nodes and of triangles
const LIMIT = [0.003, 400]; // m a vertex goes out of a collider at most; Pa at which it goes half of it
const HEAD = "#version 300 es\nprecision highp float;precision highp int;precision highp sampler2D;precision highp usampler2D;\n";
const MOVE = `${HEAD}layout(location=0) in vec3 rest;layout(location=1) in uvec2 list;layout(location=3) in vec3 m0;layout(location=4) in vec3 m1;layout(location=5) in vec3 m2;
layout(location=6) in uvec4 joint;layout(location=7) in vec4 weight;layout(location=8) in vec4 dir;layout(location=9) in vec4 away;layout(location=10) in uvec4 by;layout(location=11) in vec4 part;layout(location=12) in vec2 arm;layout(location=13) in vec4 cup;layout(location=14) in vec4 cup1;
uniform sampler2D nodes,bones,forces,mixes;uniform vec4 ball[${4 * MAX}];uniform int balls;uniform vec4 deep;out vec3 P;
vec4 at(sampler2D t,uint i){return texelFetch(t,ivec2(int(i)%${WIDE},int(i)/${WIDE}),0);}
float dist(int j,vec3 p){vec4 a=ball[4*j],b=ball[4*j+1],c=ball[4*j+2];vec3 X=b.xyz,Y=vec3(b.w,c.xy),d=p-a.xyz,q=abs(vec3(dot(d,X),dot(d,Y),dot(d,cross(X,Y))))-vec3(c.zw,ball[4*j+3].x);
  return length(max(q,vec3(0)))+min(max(q.x,max(q.y,q.z)),0.)-a.w;}
float left(float p,float k){float t=800./k;return p<400.?sqrt(2.*t*p/k):p/k+.5*t;} // how deep a pressure p leaves the skin in it (contact.js TOE)
void outside(){
  if(balls==0||arm.y<=0.)return;
  float p=0.;for(int k=0;k<4;k++)if(part[k]!=0.)p+=part[k]*at(forces,by[k]).x;
  if(p<=0.)return;
  vec4 a=vec4(0),b=vec4(0),c=vec4(0);for(int k=0;k<4;k++)if(weight[k]>0.){int j=int(joint[k]);a+=weight[k]*texelFetch(bones,ivec2(0,j),0);b+=weight[k]*texelFetch(bones,ivec2(1,j),0);c+=weight[k]*texelFetch(bones,ivec2(2,j),0);} // at the bones' pose, cup frame
  vec4 h=vec4(P,1);vec3 x=vec3(dot(a,h),dot(b,h),dot(c,h));float t=0.;
  for(int j=0;j<balls;j++){vec4 e=ball[4*j+3];t=max(t,(dir.w-dist(j,x)-left(p,e.z))*(e.w>0.?arm.x:1.));}
  t=min(min(t,${LIMIT[0]}),max(dot(away.xyz,x)+away.w,0.))*arm.y*p/(p+${LIMIT[1].toFixed(1)});
  if(t>0.){vec3 d=t*dir.xyz,u=cross(b.xyz,c.xyz);P+=(u*d.x+cross(c.xyz,a.xyz)*d.y+cross(a.xyz,b.xyz)*d.z)/dot(a.xyz,u);}}
void main(){P=rest;
  if(list.y!=0u){vec3 u=vec3(0);for(uint k=0u;k<list.y;k++){int e=int(list.x+k);vec4 t=texelFetch(mixes,ivec2(e%${AW},e/${AW}),0);u+=t.y*at(nodes,uint(t.x)).xyz+t.w*at(nodes,uint(t.z)).xyz;}P+=vec3(dot(m0,u),dot(m1,u),dot(m2,u));} // two nodes and their weights per texel
  outside();
  P+=(deep.y+cup.w*(deep.x-deep.y))*cup.xyz+(deep.w+cup1.w*(deep.z-deep.w))*cup1.xyz;} // of the bra worn and the one before: mm deep on the left, on the right`;
const TURN = `${HEAD}layout(location=0) in vec3 own;layout(location=1) in vec3 a;layout(location=2) in uvec2 list;
uniform sampler2D pos;uniform usampler2D ring;out vec3 N;
vec3 at(uint v){int i=int(v);return texelFetch(pos,ivec2(i%${PW},i/${PW}),0).xyz;}
void main(){N=own;if(list.y==0u)return;vec3 s=vec3(0),x=vec3(0);
  for(uint k=0u;k<list.y;k++){int e=int(list.x+k);uvec4 t=texelFetch(ring,ivec2(e%${AW},e/${AW}),0);if(k==0u)x=at(t.z);s+=cross(at(t.x)-x,at(t.y)-x);}
  vec3 b=normalize(s+vec3(1e-20)),c=cross(a,b);float d=dot(a,b);N=own*d+cross(c,own)+c*dot(c,own)/(1.+max(d,-.999));}`;

class Live extends GLBufferAttribute { // whoever reads it on the page gets the shape at rest (bounds, a shader's preparation)
  constructor(gl, buffer, rest) { super(buffer, gl.FLOAT, 3, 4, rest.length / 3), (this.array = rest); }
  getX(i) { return this.array[3 * i]; }
  getY(i) { return this.array[3 * i + 1]; }
  getZ(i) { return this.array[3 * i + 2]; }
  getW() { return 0; } // three.js asks for it when a ray meets the mesh
  getComponent(i, c) { return this.array[3 * i + c]; }
}

export class Feedback {
  // parts: [{ geometry, rest, own (positions and normals as they are in the file), joints, weights (4 per vertex; all as skinned() has them), triangles, twin (twins(), or null: vertices split at a
  // seam turn each on their own), idx: the vertices that move; per one of these ids, w (4: the nodes it is a mix of, links()), M (9: contact.js
  // space()), out (pushes(), or null); joints, weights (4 per vertex) }]; bones: [{ bone, inverse }] the joints count in
  constructor(renderer, nodes, contact, parts, bones) {
    const gl = (this.gl = renderer.getContext()), N = nodes.U.length / 3;
    Object.assign(this, { renderer, nodes, contact, bones, press: null, has: [{}, {}], T: new Matrix4(), rows: Math.ceil(N / WIDE), high: Math.ceil((contact?.n ?? 1) / WIDE), own: { Buffer: [], Texture: [], VertexArray: [], TransformFeedback: [], Program: [] } });
    this.reset();
    (this.move = this.program(MOVE, "P")), (this.turn = this.program(TURN, "N"));
    (this.D = new Float32Array(4 * WIDE * this.rows)), (this.F = new Float32Array(WIDE * this.high)), (this.W = new Float32Array(12 * bones.length));
    (this.nodeTex = this.texture(WIDE, this.rows, gl.RGBA32F)), (this.forceTex = this.texture(WIDE, this.high, gl.R32F)), (this.boneTex = this.texture(3, bones.length || 1, gl.RGBA32F));
    this.parts = parts.map(p => this.part(p));
    const at = (p, ...names) => Object.fromEntries(names.map(k => [k, gl.getUniformLocation(p, k)]));
    (this.at = at(this.move, "nodes", "bones", "forces", "mixes", "ball", "balls", "deep")), (this.to = at(this.turn, "pos", "ring"));
    renderer.resetState();
  }

  part({ geometry: g, rest, own, triangles, twin, idx, ids, w, M, out, joints, weights }) {
    const { gl } = this, n = rest.length / 3, high = Math.ceil(n / PW), spread = (T, k, d) => { const x = new T(k * n); if (d) idx.forEach((v, e) => { for (let c = 0; c < k; c++) x[k * v + c] = d[k * e + c]; }); return x; };
    const mix = mixes(this.nodes, n, idx, ids, w), { a, list, ring } = around(triangles, rest, idx, twin), lines = Math.ceil(ring.length / 4 / AW) || 1, all = new Uint32Array(4 * AW * lines);
    all.set(ring);
    const pos = this.buffer(new Float32Array(3 * PW * high), gl.DYNAMIC_COPY), nrm = this.buffer(own, gl.DYNAMIC_COPY); // filled up to whole rows: all of it is copied into the texture
    gl.bindBuffer(gl.ARRAY_BUFFER, pos), gl.bufferSubData(gl.ARRAY_BUFFER, 0, rest);
    const f = (l, b, s = 3, stride = 0, o = 0) => (gl.bindBuffer(gl.ARRAY_BUFFER, b), gl.enableVertexAttribArray(l), gl.vertexAttribPointer(l, s, gl.FLOAT, false, stride, o)), u = (l, b, s, t) => (gl.bindBuffer(gl.ARRAY_BUFFER, b), gl.enableVertexAttribArray(l), gl.vertexAttribIPointer(l, s, t, 0, 0));
    const cup = [0, 1].map(() => this.buffer(new Float32Array(4 * n), gl.DYNAMIC_DRAW)), v1 = this.make("VertexArray"), v2 = this.make("VertexArray"), m = this.buffer(spread(Float32Array, 9, M)), row = this.buffer(spread(Float32Array, 10, out?.row));
    gl.bindVertexArray(v1), f(0, this.buffer(rest)), u(1, this.buffer(mix.list), 2, gl.UNSIGNED_INT);
    for (const k of [0, 1, 2]) f(3 + k, m, 3, 36, 12 * k);
    u(6, this.buffer(joints), 4, gl.UNSIGNED_SHORT), f(7, this.buffer(weights), 4), f(8, row, 4, 40, 0), f(9, row, 4, 40, 16), f(12, row, 2, 40, 32);
    u(10, this.buffer(spread(Uint16Array, 4, out?.by)), 4, gl.UNSIGNED_SHORT), f(11, this.buffer(spread(Float32Array, 4, out?.part)), 4), cup.forEach((b, k) => f(13 + k, b, 4));
    gl.bindVertexArray(v2), f(0, this.buffer(own)), f(1, this.buffer(a)), u(2, this.buffer(list), 2, gl.UNSIGNED_INT), gl.bindVertexArray(null), gl.bindBuffer(gl.ARRAY_BUFFER, null);
    const was = NAMES.map(k => g.attributes[k]);
    g.boundingSphere ?? g.computeBoundingSphere(); // three.js cannot from what follows
    g.setAttribute("position", new Live(gl, pos, rest)), g.setAttribute("normal", new Live(gl, nrm, own));
    return { g, was, n, high, v1, v2, cup, pos, nrm, f1: this.feed(pos), f2: this.feed(nrm), tex: this.texture(PW, high, gl.RGB32F), mix: this.texture(AW, mix.lines, gl.RGBA32F, [gl.RGBA, gl.FLOAT, mix.data]), ring: this.texture(AW, lines, gl.RGBA32UI, [gl.RGBA_INTEGER, gl.UNSIGNED_INT, all]) };
  }

  // The cups' press now (cuppress.js amounts()): a field goes up when the bra changes and while it is being solved -> deep
  pressed(list) {
    const { gl, has } = this, deep = [0, 0, 0, 0], free = [0, 1].filter(k => !list.some(l => l.f === has[k].f));
    for (const { f, deep: [l, r] } of list) {
      let k = has.findIndex(s => s.f === f);
      if (k < 0) k = free.shift();
      if (has[k].f !== f || has[k].parts !== f.parts) {
        has[k] = { f, parts: f.parts };
        this.press.parts.forEach(({ ids, left }, i) => { const D = f.parts[i], F = new Float32Array(4 * this.parts[i].n); ids.forEach((v, e) => { for (let c = 0; c < 3; c++) F[4 * v + c] = D[3 * e + c]; F[4 * v + 3] = left[e]; }), gl.bindBuffer(gl.ARRAY_BUFFER, this.parts[i].cup[k]), gl.bufferSubData(gl.ARRAY_BUFFER, 0, F); });
      }
      (deep[2 * k] += l), (deep[2 * k + 1] += r); // both bras may have one
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    return deep;
  }

  // U: the nodes' moves of this frame (Nodes.shape()); dt: since the last one, for the cups. Without U: the meshes as they are in the file
  write(U, dt = 0) {
    const { gl, at, to, D, F, contact } = this, balls = U && contact?.pressed ? contact.balls : { n: 0 }, put = (unit, tex, w, h, format, data) => (gl.activeTexture(gl.TEXTURE0 + unit), gl.bindTexture(gl.TEXTURE_2D, tex), data !== undefined && gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, format, gl.FLOAT, data));
    const run = (vao, feed, n) => (gl.bindVertexArray(vao), gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, feed), gl.beginTransformFeedback(gl.POINTS), gl.drawArrays(gl.POINTS, 0, n), gl.endTransformFeedback(), gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null));
    if (U) for (let i = 0, o = 0; o < U.length; i += 4, o += 3) (D[i] = U[o]), (D[i + 1] = U[o + 1]), (D[i + 2] = U[o + 2]); else D.fill(0);
    this.reset();
    const deep = U && this.press ? this.pressed(this.press.amounts(dt)) : [0, 0, 0, 0];
    put(0, this.nodeTex, WIDE, this.rows, gl.RGBA, D);
    if (balls.n) rows(this.W, this.bones, contact.toCup, this.T), F.set(contact.force), put(1, this.boneTex, 3, this.bones.length, gl.RGBA, this.W), put(2, this.forceTex, WIDE, this.high, gl.RED, F);
    else put(1, this.boneTex), put(2, this.forceTex);
    gl.enable(gl.RASTERIZER_DISCARD), gl.useProgram(this.move);
    gl.uniform1i(at.nodes, 0), gl.uniform1i(at.bones, 1), gl.uniform1i(at.forces, 2), gl.uniform1i(at.mixes, 3), gl.uniform4fv(at.deep, deep), gl.uniform1i(at.balls, balls.n), balls.n && gl.uniform4fv(at.ball, balls.data);
    for (const p of this.parts) put(3, p.mix), run(p.v1, p.f1, p.n);
    gl.useProgram(this.turn), gl.uniform1i(to.pos, 0), gl.uniform1i(to.ring, 1);
    for (const p of this.parts) {
      put(1, p.ring), gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, p.pos), put(0, p.tex, PW, p.high, gl.RGB, 0), gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
      run(p.v2, p.f2, p.n);
    }
    gl.bindVertexArray(null), gl.disable(gl.RASTERIZER_DISCARD), this.renderer.resetState();
  }

  read(i, k) { const { gl } = this, { n, pos, nrm } = this.parts[i], d = new Float32Array(3 * n); gl.bindBuffer(gl.ARRAY_BUFFER, k ? nrm : pos), gl.getBufferSubData(gl.ARRAY_BUFFER, 0, d), gl.bindBuffer(gl.ARRAY_BUFFER, null); return d; } // positions (0) or normals (1) of a part, for tests: waits for the GPU
  dispose() { // the meshes get their own buffers back
    for (const { g, was } of this.parts) NAMES.forEach((k, e) => g.setAttribute(k, was[e]));
    for (const [k, list] of Object.entries(this.own)) for (const x of list) this.gl[`delete${k}`](x);
    this.renderer.resetState();
  }

  // ---- WebGL, briefly ----
  reset() { const { gl } = this; this.renderer.resetState(), gl.bindBuffer(gl.ARRAY_BUFFER, null), gl.activeTexture(gl.TEXTURE0), gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false), gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false), gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4); }
  make(kind) { const x = this.gl[`create${kind}`](); return this.own[kind].push(x), x; }
  buffer(data, use = this.gl.STATIC_DRAW) { const { gl } = this, b = this.make("Buffer"); return gl.bindBuffer(gl.ARRAY_BUFFER, b), gl.bufferData(gl.ARRAY_BUFFER, data, use), b; }
  feed(b) { const { gl } = this, f = this.make("TransformFeedback"); return gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, f), gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, b), gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null), f; }
  texture(w, h, inner, data) {
    const { gl } = this, t = this.make("Texture");
    gl.bindTexture(gl.TEXTURE_2D, t), gl.texStorage2D(gl.TEXTURE_2D, 1, inner, w, h);
    for (const [k, v] of [["MIN_FILTER", gl.NEAREST], ["MAG_FILTER", gl.NEAREST], ["WRAP_S", gl.CLAMP_TO_EDGE], ["WRAP_T", gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, gl[`TEXTURE_${k}`], v);
    if (data) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, ...data);
    return t;
  }
  program(vertex, out) {
    const { gl } = this, p = this.make("Program");
    for (const [type, code] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, "#version 300 es\nprecision lowp float;void main(){}"]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, code), gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s), gl.deleteShader(s);
    }
    gl.transformFeedbackVaryings(p, [out], gl.SEPARATE_ATTRIBS), gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }
}
const NAMES = ["position", "normal"];

// Per vertex list: where its nodes start in data and how many texels; data: two nodes and their weights each
function mixes(nodes, n, idx, ids, w) {
  const list = new Uint32Array(2 * n), all = [];
  idx.forEach((v, e) => { const m = nodes.mix(ids, w, 4 * e); (list[2 * v] = all.length / 4), (list[2 * v + 1] = Math.ceil(m.length / 2)); for (const x of m) all.push(...x); if (m.length % 2) all.push(0, 0); });
  const lines = Math.ceil(all.length / 4 / AW) || 1, data = new Float32Array(4 * AW * lines);
  return data.set(all), { list, data, lines };
}

// The vertices whose normal turns: the ones that move (idx) and the ring around them. Per vertex a: the summed normal at rest, list: where
// its triangles start in ring and how many; ring: the other two corners and the vertex itself, 4 numbers each
function around(T, P, idx, twin) {
  const n = P.length / 3, moved = new Uint8Array(n), on = new Uint8Array(n), a = new Float32Array(3 * n), list = new Uint32Array(2 * n), of = v => (twin ? twin[v] : v);
  for (const v of idx) moved[v] = 1;
  for (let t = 0; t < T.length; t += 3) if (moved[T[t]] || moved[T[t + 1]] || moved[T[t + 2]]) on[T[t]] = on[T[t + 1]] = on[T[t + 2]] = 1;
  if (twin) { const s = new Uint8Array(n); on.forEach((x, v) => x && (s[twin[v]] = 1)), twin.forEach((w, v) => s[w] && (on[v] = 1)); }
  const count = new Uint32Array(n + 1), sum = new Float64Array(3 * n);
  for (const v of T) if (on[v]) count[of(v) + 1]++;
  for (let v = 0; v < n; v++) count[v + 1] += count[v];
  const next = count.slice(), ring = new Uint32Array(4 * count[n]);
  for (let t = 0; t < T.length; t += 3) {
    const [p, q, r] = [3 * T[t], 3 * T[t + 1], 3 * T[t + 2]], e = [0, 1, 2].map(c => P[q + c] - P[p + c]), f = [0, 1, 2].map(c => P[r + c] - P[p + c]), x = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
    for (let k = 0; k < 3; k++) if (on[T[t + k]]) { const v = of(T[t + k]); ring.set([T[t + ((k + 1) % 3)], T[t + ((k + 2) % 3)], v], 4 * next[v]++); for (let c = 0; c < 3; c++) sum[3 * v + c] += x[c]; }
  }
  for (let v = 0; v < n; v++) if (on[v]) { const w = of(v), l = Math.hypot(sum[3 * w], sum[3 * w + 1], sum[3 * w + 2]) || 1; (list[2 * v] = count[w]), (list[2 * v + 1] = count[w + 1] - count[w]); for (let c = 0; c < 3; c++) a[3 * v + c] = sum[3 * w + c] / l; }
  return { a, list, ring };
}

// What the drawing needs of skinned meshes -> { bones: [{ bone, inverse }]: every bone once per mesh it skins with its own inverse, parts:
// per mesh { geometry, rest, own, joints, weights } }
export function skinned(meshes) {
  const bones = [], ids = new Map(), numbers = (a, k) => (a.array instanceof Float32Array && !a.isInterleavedBufferAttribute ? a.array : Float32Array.from({ length: k * a.count }, (_, i) => a.getComponent((i / k) | 0, i % k)));
  const parts = meshes.map(({ skeleton, bindMatrix, geometry }) => {
    const { position, normal, skinIndex, skinWeight } = geometry.attributes, weights = numbers(skinWeight, 4).slice(), joints = new Uint16Array(weights.length);
    const at = skeleton.bones.map((bone, i) => { const inverse = new Matrix4().multiplyMatrices(skeleton.boneInverses[i], bindMatrix), k = bone.uuid + inverse.elements.map(v => v.toFixed(6)).join(); if (!ids.has(k)) ids.set(k, bones.length), bones.push({ bone, inverse }); return ids.get(k); });
    for (let i = 0; i < weights.length; i += 4) { const all = weights[i] + weights[i + 1] + weights[i + 2] + weights[i + 3] || 1; for (let k = i; k < i + 4; k++) (weights[k] /= all), (joints[k] = at[skinIndex.getComponent(i / 4, k - i)]); }
    return { geometry, rest: numbers(position, 3), own: numbers(normal, 3), joints, weights };
  });
  return { bones, parts };
}

export function twins(P) { // per vertex the first one at its place: they are split at a seam and share one normal's turn
  const first = new Map();
  return Int32Array.from({ length: P.length / 3 }, (_, i) => { const k = `${Math.round(P[3 * i] * 1e5)},${Math.round(P[3 * i + 1] * 1e5)},${Math.round(P[3 * i + 2] * 1e5)}`; if (!first.has(k)) first.set(k, i); return first.get(k); });
}
