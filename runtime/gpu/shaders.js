// The breast on the GPU, WebGPU compute. One module, one entry point per stage; breast.js puts them in order.
//   state     q NQ numbers (HALF per breast, left first), as many as the model's basis. What is shown and what meets the colliders is X = q + off (off: constant, the network's rest)
//   step      bra force at the old state -> linear step held by the bra -> contact -> network
//   contact   on every vertex of one skin layer laid on the drawn surface, cup frame. A point is pushed along its own inward normal D only, by the
//             pressure of its depth in the hardest collider: a continuous function of its place, nothing to choose and nothing to remember.
//             One linear solve per step, J = D^T dx/dq: (S^-1 + J^T k J) d = J^T f, conjugate gradients with S in front
//   vertices  bind space: rest + J X + the local dent (+ the way out of a collider, which needs their bones); the page's own shaders skin them
export const RUN = 16; // vec4 of the bra's forces one thread of bra2 sums
export const SLOT = 256; // floats per step in the step buffer
// a step's slot: D 9, c 3, dg 3, alpha (drawing) | 16 the network's own inputs (105) | 124 the clavicles' turns (18) | 144 the same a step before | 164 how much of bra 0, 1 is worn
export const AT = { alpha: 15, net: 16, turn: 124, before: 144, worn: 164 };
const CG = 4; // steps of the contact's conjugate gradients
// Everything that follows from a model's number of states (the shaders are written for it when the model is opened)
export function sizes(NQ) {
  if (!NQ || NQ % 8) throw new Error(`${NQ} states: a breast needs a multiple of 4`); // they are read four at a time
  const HALF = NQ / 2, ROWS = HALF + 1, TRI = (ROWS * (ROWS + 1)) / 2 - 1, CUR = 4 * NQ;
  return { NQ, HALF, ROWS, TRI, GRAM: 2 * TRI + HALF * HALF, Q0: 0, QM: NQ, W0: 2 * NQ, X0: 3 * NQ, CUR, QSIZE: CUR + 4 }; // the state buffer: q, q-1, w (the step so far) in a row for the network, X
}

// Every long sum reads four numbers at a time (the ...4 names are the same buffers as vec4): the loops mostly wait for memory
export const layouts = (net, NQ) => { // w: a layer's row, filled up to a multiple of 4. held: { A, B, S } per bra, contact: { S, S^-1 }
  const at = {}, take = (() => { let o = 0; return n => { const a = o; o += n; return a; }; })();
  for (const [k, n] of [["held", 6 * NQ * NQ], ["Sc", NQ * NQ], ["Sci", NQ * NQ], ["bra", 8], ["G", 9 * NQ], ["Gc", 3 * NQ], ["Gv", 3 * NQ], ["Q0", NQ], ["off", NQ], ["lo", NQ], ["hi", NQ]]) at[k] = take(n);
  const nets = ["0", "2", "4"].map(k => { const W = net.mlp[`${k}.weight`], r = W.length, c = W[0].length, w = 4 * Math.ceil(c / 4); return { k, r, c, w, W: take(r * w), b: take(r) }; });
  return { at, nets, size: take(0), NQ };
};

export function wgsl({ at, nets, NQ }, { cols, both, lk, bra, inAt, N, np }) { // cols: columns per breast, both: the first ones, points of both breasts; lk: local shape keys per breast; inAt: the keys' share of each point's force (vec4)
  const { HALF, ROWS, TRI, GRAM, Q0, QM, W0, X0, CUR } = sizes(NQ);
  const [d1, d2, d3] = nets, act = { d1: 0, d2: d1.r, d3: d1.r + d2.r, size: d1.r + d2.r + d3.r }, H4 = HALF / 4;
  const layer = (name, l, sum, out, elu) => `
@compute @workgroup_size(64) fn ${name}(@builtin(global_invocation_id) g:vec3u){
  let i=g.x;if(i>=${l.r}u){return;}let o=${l.W / 4}u+i*${l.w / 4}u;var v=C4[${l.b / 4}u+i/4u][i%4u];
  ${sum}
  A[${out}u+i]=${elu ? "select(exp(v)-1.,v,v>=0.)" : "v"};}`;
  const from = (a, l) => `for(var j=0u;j<${l.w / 4}u;j++){v+=dot(C4[o+j],I4[${a / 4}u+j]);}`; // I4: the layer before, in the other one of two buffers
  const four = a => `vec4f(${a}[4u*k],${a}[4u*k+1u],${a}[4u*k+2u],${a}[4u*k+3u])`; // of an array the threads wrote one number each to
  return { act, code: linked(`
struct U{n:u32,balls:u32,push:f32,low:f32,cup:array<vec4f,3>,back:array<vec4f,3>}; // cup: world -> cup frame, back: its directions -> world
struct Pt{y:vec3f,area:f32,away:vec3f,room:f32,joint:vec4u,weight:vec4f,col:vec2i,jd:vec2i,jx:vec2i,give:f32,arm:f32};
struct Vtx{rest:vec3f,joint:vec4u,weight:vec4f,rec:vec2i,key:vec2i,dir:vec3f,under:f32,away:vec3f,room:f32,by:vec4u,part:vec4f,arm:f32,take:f32}; // by, part: the contact's entries around it, their share / area
@group(0)@binding(0) var<uniform> u:U;
@group(0)@binding(1) var<storage,read> C4:array<vec4f>;
@group(0)@binding(2) var<storage,read> T:array<f32>;
@group(0)@binding(2) var<storage,read> T4:array<vec4f>;
@group(0)@binding(3) var<storage,read_write> Q:array<f32>;
@group(0)@binding(3) var<storage,read_write> Q4:array<vec4f>;
@group(0)@binding(4) var<storage,read> Pts:array<Pt>;
@group(0)@binding(5) var<storage,read> K4:array<vec4f>; // of the points: dx/dq, D^T dx/dq, the local keys' in
@group(0)@binding(6) var<storage,read> bone:array<vec4f>; // -> cup frame, for the points
@group(0)@binding(7) var<storage,read> ball:array<vec4f>;
@group(0)@binding(8) var<storage,read_write> P:array<f32>; // the shown force of each point
@group(0)@binding(8) var<storage,read> P4:array<vec4f>;
@group(0)@binding(9) var<storage,read_write> G:array<f32>;
@group(0)@binding(9) var<storage,read> G4:array<vec4f>;
@group(0)@binding(12) var<storage,read_write> H:array<f32>;
@group(0)@binding(12) var<storage,read> H4:array<vec4f>;
@group(0)@binding(13) var<storage,read_write> A:array<f32>;
@group(0)@binding(24) var<storage,read> I4:array<vec4f>;
@group(0)@binding(14) var<storage,read_write> B:array<vec4f>; // vertices, bind space
@group(0)@binding(16) var<storage,read_write> oN:array<vec4f>; // their normals, bind space
@group(0)@binding(17) var<storage,read> adj:array<u32>;
@group(0)@binding(18) var<storage,read> nrm:array<vec4f>;
@group(0)@binding(19) var<storage,read> boneW:array<vec4f>; // -> world, for the vertices
@group(0)@binding(20) var<storage,read> V:array<Vtx>;
@group(0)@binding(21) var<storage,read> V4:array<vec4f>; // of the vertices: J, local keys out
@group(0)@binding(22) var<storage,read_write> amp:array<f32>;
@group(0)@binding(22) var<storage,read> amp4:array<vec4f>;
@group(0)@binding(23) var<storage,read> N4:array<vec4f>; // of the bra's points: model.js braPoints: 5 each | dx/dq | its transpose per breast
@group(0)@binding(26) var<storage,read_write> F:array<f32>;
@group(0)@binding(26) var<storage,read_write> F4:array<vec4f>;
@group(0)@binding(30) var<storage,read_write> chain:atomic<u32>; // see linked()
const N=${N}u;const NQ=${NQ}u;const NR=${NQ / 4}u;const NC=${cols}u;const TOE=800.;
const q0=${Q0}u;const qm=${QM}u;const w0=${W0}u;const X0=${X0}u;const cur=${CUR}u;
fn good(v:f32)->bool{return (bitcast<u32>(v)&0x7fffffffu)<0x7f000000u;} // neither NaN nor huge, by its bits: a compiler may take v==v for true
fn slot()->u32{return min(u32(Q[cur]),7u)*${SLOT}u;}
fn slot4()->u32{return min(u32(Q4[cur/4u].x),7u)*${SLOT / 4}u;}

// ---- network ----
${layer("net1", d1, `let a=slot4()+${AT.net / 4}u;for(var j=0u;j<${(3 * NQ) / 4}u;j++){v+=dot(C4[o+j],Q4[j]);}for(var j=0u;j<${(d1.w - 3 * NQ) / 4}u;j++){v+=dot(C4[o+${(3 * NQ) / 4}u+j],T4[a+j]);}`, act.d1, true)}
${layer("net2", d2, from(act.d1, d2), act.d2, true)}
${layer("net3", d3, from(act.d2, d3), act.d3, false)}

// ---- the bra (bra.js HoldBra) ----
// Every covered point hangs on the chest: hold pushes up what is below its captured height, press pulls down what is above, both with
// their damping against its motion since the step before; and a soft lining presses along the skin's normal n. All of it is
// proportional to the lift, hold and press worn, so changing from one bra to another is one mix of the three numbers
fn relu2(v:f32)->vec2f{let w=${bra.toe};return select(select(vec2f(v-.5*w,1),vec2f(v*v/(2.*w),v/w),v<w),vec2f(0),v<=0.);}
fn turned(at:u32,l:vec3f,r:vec3f)->vec3f{ // the clavicles' part of a point's place, from their turns at at of the slot
  var x=vec3f(0);for(var a=0u;a<3u;a++){for(var b=0u;b<3u;b++){let i=at+3u*a+b;let j=i+9u;x[a]+=l[b]*T4[i/4u][i%4u]+r[b]*T4[j/4u][j%4u];}}return x;}
@compute @workgroup_size(64) fn bra1(@builtin(global_invocation_id) g:vec3u){
  let i=g.x;if(i>=${bra.n}u){return;}let s=4u*slot4();let n=N4[5u*i];let l=N4[5u*i+1u];let r=N4[5u*i+2u];let h=N4[5u*i+3u];let to=vec4i(N4[5u*i+4u]); // n pen | Y left, lining | Y right, u0 | hung area, middle | rows, columns per breast
  var x=turned(s+${AT.turn}u,l.xyz,r.xyz);var m=x-turned(s+${AT.before}u,l.xyz,r.xyz); // its place now, its motion since the step before
  for(var b=0u;b<2u;b++){if(to[b]<0){continue;}let o=u32(to[b]);for(var k=0u;k<${H4}u;k++){let q=Q4[b*${H4}u+k];let d=q-Q4[NR+b*${H4}u+k];
    let u=N4[o+k];let v=N4[o+${H4}u+k];let w=N4[o+${2 * H4}u+k];x+=vec3f(dot(u,q),dot(v,q),dot(w,q));m+=vec3f(dot(u,d),dot(v,d),dot(w,d));}}
  let on=T4[s/4u+${AT.worn / 4}u];let c=on.x*C4[${at.bra / 4}u]+on.y*C4[${at.bra / 4}u+1u]; // N/m3: the lining's stiffness, hold, press
  let u=r.w+x.x;let was=u-m.x;let up=h.x*c.y;let down=h.x*c.z;
  var f=n.xyz*(max(n.w+dot(n.xyz,x),0.)*l.w*c.x)+${bra.grip}*(up*relu2(-was).y+down*relu2(was).y)*m;f.x+=down*relu2(u).x-(up+h.y*c.x)*relu2(-u).x;
  for(var b=0u;b<2u;b++){if(to[b]>=0){let o=b*${bra.w}u+3u*u32(to[2u+b]);F[o]=f.x;F[o+1u]=f.y;F[o+2u]=f.z;}}}
// J^T f a block of 4 x ${4 * RUN} entries at a time: as one sum per state in lin it was the slowest part of the step
@compute @workgroup_size(64) fn bra2(@builtin(global_invocation_id) g:vec3u){
  let row=g.x/${bra.runs}u;let k0=(g.x%${bra.runs}u)*${RUN}u;if(row>=NR){return;}var f=vec4f(0);const W=${bra.w / 4}u;
  let j=${bra.jt}u+4u*row*W+k0;let o=(row/${H4}u)*W+k0;for(var k=0u;k<${RUN}u;k++){let x=F4[o+k];f+=vec4f(dot(N4[j+k],x),dot(N4[j+W+k],x),dot(N4[j+2u*W+k],x),dot(N4[j+3u*W+k],x));}
  F4[2u*W+g.x]=f;}

// ---- state ----
var<workgroup> f_:array<f32,${NQ}>;var<workgroup> g_:array<f32,${NQ}>;var<workgroup> h_:array<f32,${NQ}>;
@compute @workgroup_size(${NQ}) fn lin(@builtin(local_invocation_index) i:u32){ // held: the step with the bra's hold in it already
  let s=slot();let c=i%4u;let d=i/4u;var f=C4[${at.Q0 / 4}u+d][c];let on=vec2f(T[s+${AT.worn}u],T[s+${AT.worn + 1}u]);
  for(var a=0u;a<9u;a++){f+=T[s+a]*C4[${at.G / 4}u+a*NR+d][c];}for(var a=0u;a<3u;a++){f+=T[s+9u+a]*C4[${at.Gc / 4}u+a*NR+d][c]+T[s+12u+a]*C4[${at.Gv / 4}u+a*NR+d][c];}
  let j=${bra.w / 2}u+d*${bra.runs}u;for(var k=0u;k<${bra.runs}u;k++){f-=F4[j+k][c];}
  f_[i]=f;g_[i]=Q[q0+i];h_[i]=Q[qm+i];workgroupBarrier();
  var v=0.;for(var b=0u;b<2u;b++){if(on[b]==0.){continue;}let o=${at.held / 4}u+b*${(3 * NQ * NQ) / 4}u+i*NR;var x=0.;
    for(var k=0u;k<NR;k++){x+=dot(C4[o+k],${four("g_")})+dot(C4[o+${(NQ * NQ) / 4}u+k],${four("h_")})+dot(C4[o+${(2 * NQ * NQ) / 4}u+k],${four("f_")});}v+=on[b]*x;}
  Q[w0+i]=v;Q[X0+i]=v+C4[${at.off / 4}u+d][c];}
@compute @workgroup_size(${NQ}) fn fin(@builtin(local_invocation_index) i:u32){
  let n=Q[w0+i]+A[${act.d3}u+i];let v=select(Q[q0+i],clamp(n,C4[${at.lo / 4}u+i/4u][i%4u],C4[${at.hi / 4}u+i/4u][i%4u]),good(n)); // clamp() would make a limit of a NaN
  Q[qm+i]=Q[q0+i];Q[q0+i]=v;if(i==0u){Q[cur]+=1.;}}
@compute @workgroup_size(${NQ}) fn show(@builtin(local_invocation_index) i:u32){let a=T[slot()+${AT.alpha}u];Q[X0+i]=mix(Q[qm+i],Q[q0+i],a)+C4[${at.off / 4}u+i/4u][i%4u];}

// ---- contact ----
// Signed distance to the rounded box j (4 vec4: centre r | X Y | half core k arm)
fn dist(j:u32,p:vec3f)->f32{
  let a=ball[4u*j];let b=ball[4u*j+1u];let c=ball[4u*j+2u];let X=b.xyz;let Y=vec3f(b.w,c.xy);let d=p-a.xyz;
  let q=abs(vec3f(dot(d,X),dot(d,Y),dot(d,cross(X,Y))))-vec3f(c.zw,ball[4u*j+3u].x);return length(max(q,vec3f(0)))+min(max(q.x,max(q.y,q.z)),0.)-a.w;}
fn law(d:f32,k:f32,c:f32)->vec2f{ // pressure and its slope: soft start up to 800 Pa, in series with the skin's own give c (m per Pa)
  let t=TOE/k;let b=c*k/(2.*t);if(d>=t+b*t*t){let s=k/(1.+c*k);return vec2f((d-.5*t)*s,s);}
  let u=2.*d/(1.+sqrt(1.+4.*b*d));let s=k*u/t;return vec2f(.5*s*u,s/(1.+c*s));}
fn place(p:u32)->vec3f{ // the point on the drawn surface at the pose, moved by the state
  let y=vec4f(Pts[p].y,1);let j=Pts[p].joint;let w=Pts[p].weight;var x=vec3f(0);
  for(var k=0u;k<4u;k++){if(w[k]>0.){let o=3u*j[k];x+=w[k]*vec3f(dot(bone[o],y),dot(bone[o+1u],y),dot(bone[o+2u],y));}}
  for(var s=0u;s<2u;s++){if(Pts[p].jx[s]<0){continue;}let o=u32(Pts[p].jx[s]);for(var i=0u;i<${H4}u;i++){let q=Q4[X0/4u+s*${H4}u+i];x+=vec3f(dot(q,K4[o+i]),dot(q,K4[o+${H4}u+i]),dot(q,K4[o+${2*H4}u+i]));}}return x;}
fn press(p:u32)->vec2f{ // the force on the point along D and its slope, of the collider that presses hardest. No deeper than the dish limit; arm: the thin layer beside the breast takes nothing from the arms
  if(Pts[p].area==0.){return vec2f(0);}let x=place(p);let most=max(dot(Pts[p].away,x)+Pts[p].room,0.);var f=vec2f(0);
  for(var j=0u;j<u.balls;j++){let d=min(-dist(j,x),most);if(d<=0.){continue;}let e=ball[4u*j+3u];let w=select(1.,Pts[p].arm,e.w>0.);let l=w*law(d,e.z,Pts[p].give*w);if(l.x>f.x){f=l;}}
  return Pts[p].area*f;}
@compute @workgroup_size(64) fn contact(@builtin(global_invocation_id) g:vec3u){ // a column of G per point: sqrt(slope) J, and force / sqrt(slope) under it
  let p=g.x;let f=press(p);let on=f.y>1e-12;let y=sqrt(max(f.y,1e-12));let w=select(0.,y,on); // no sqrt(0), no 0/0, not even one that is thrown away
  for(var s=0u;s<2u;s++){if(Pts[p].col[s]<0){continue;}let b=s*${ROWS}u*NC+u32(Pts[p].col[s]);let o=u32(Pts[p].jd[s]);
    for(var i=0u;i<${H4}u;i++){let x=w*K4[o+i];let q=b+4u*i*NC;G[q]=x.x;G[q+NC]=x.y;G[q+2u*NC]=x.z;G[q+3u*NC]=x.w;}G[b+${HALF}u*NC]=select(0.,f.x/y,on);}}
// The matrix and the right side: the sums within a breast, then across (the first ${both} columns: points both breasts carry)
@compute @workgroup_size(64) fn gram(@builtin(global_invocation_id) g:vec3u){
  var e=g.x;if(e>=${GRAM}u){return;}var s=0.;
  if(e>=${2 * TRI}u){e-=${2 * TRI}u;let i=e/${HALF}u;let j=e%${HALF}u;let p=i*NC/4u;let q=(${ROWS}u+j)*NC/4u;for(var k=0u;k<${both / 4}u;k++){s+=dot(G4[p+k],G4[q+k]);}
    s+=C4[${at.Sci / 4}u+i*NR+(${HALF}u+j)/4u][j%4u];H[i*NQ+${HALF}u+j]=s;H[(${HALF}u+j)*NQ+i]=s;return;}
  let b=e/${TRI}u;e-=b*${TRI}u;var i=u32((sqrt(8.*f32(e)+1.)-1.)*.5);if(i*(i+1u)/2u>e){i--;}if((i+1u)*(i+2u)/2u<=e){i++;}let j=e-i*(i+1u)/2u;
  let p=(b*${ROWS}u+i)*NC/4u;let q=(b*${ROWS}u+j)*NC/4u;for(var k=0u;k<NC/4u;k++){s+=dot(G4[p+k],G4[q+k]);}
  let y=b*${HALF}u+j;if(i<${HALF}u){let x=b*${HALF}u+i;s+=C4[${at.Sci / 4}u+x*NR+y/4u][y%4u];H[x*NQ+y]=s;H[y*NQ+x]=s;}
  else{H[NQ*NQ+y]=s;}}
// In one thread with its own vectors: threads that pass numbers on through workgroup memory are one more thing a phone's driver can get wrong
alias Vq=array<vec4f,${NQ / 4}>;
fn give(p:ptr<function,Vq>)->Vq{var o:Vq;for(var t=0u;t<NQ;t++){var s=0.;for(var k=0u;k<NR;k++){s+=dot(C4[${at.Sc / 4}u+t*NR+k],(*p)[k]);}o[t/4u][t%4u]=s;}return o;}
fn resist(p:ptr<function,Vq>)->Vq{var o:Vq;for(var t=0u;t<NQ;t++){var s=0.;for(var k=0u;k<NR;k++){s+=dot(H4[t*NR+k],(*p)[k]);}o[t/4u][t%4u]=s;}return o;}
fn along(a:ptr<function,Vq>,b:ptr<function,Vq>)->f32{var s=0.;for(var k=0u;k<NR;k++){s+=dot((*a)[k],(*b)[k]);}return s;}
@compute @workgroup_size(1) fn solve(@builtin(global_invocation_id) g:vec3u){
  var x:Vq;var r:Vq;for(var k=0u;k<NR;k++){r[k]=H4[${(NQ * NQ) / 4}u+k];}
  var z=give(&r);var p=z;var rz=along(&r,&z);
  for(var it=0u;it<${CG}u;it++){
    var a=resist(&p);let al=rz/max(along(&p,&a),1e-30);
    for(var k=0u;k<NR;k++){x[k]+=al*p[k];r[k]-=al*a[k];}if(it==${CG - 1}u){break;}
    z=give(&r);let n=along(&r,&z);let b=n/max(rz,1e-30);rz=n;for(var k=0u;k<NR;k++){p[k]=z[k]+b*p[k];}}
  for(var t=0u;t<NQ;t++){let v=x[t/4u][t%4u];if(good(v)){Q[w0+t]+=v;}}}

// ---- the local dent: the points' forces at the shown state -> the amounts of the local shape keys ----
const LK=${lk}u;const LQ=${lk / 4}u;
@compute @workgroup_size(64) fn push(@builtin(global_invocation_id) g:vec3u){P[g.x]=press(g.x).x;}
@compute @workgroup_size(64) fn amps(@builtin(global_invocation_id) g:vec3u){
  let e=g.x;if(e>=2u*LK){return;}var a=0.;let s=e/LK*${np / 4}u;let o=${inAt}u+e*${np / 4}u;for(var k=0u;k<${np / 4}u;k++){a+=dot(K4[o+k],P4[s+k]);}amp[e]=a;}

// ---- vertices ----
// The dent is as fine as the response table (about 13 mm). What a drawn vertex is still deeper in a collider than the
// pressure there leaves it (a soft collider gives way), it goes out along its own fixed inward direction, no further than the dish
// limit: a continuous function of its place and the state, as the contact. By its depth, once: following the way out to its end
// (three steps) made the skin jump by 27 mm where a finger gets buried while running. At most u.push (3 mm), and fading in with the
// pressure (half at u.low Pa), so that it neither starts nor ends at once. A vertex under the outermost layer stays that far under
fn left(p:f32,k:f32)->f32{let t=TOE/k;return select(p/k+.5*t,sqrt(2.*t*p/k),p<.5*TOE);} // the depth whose pressure is p: law() backwards
fn felt(v:u32)->f32{var p=0.;for(var k=0u;k<4u;k++){if(V[v].by[k]<N){p+=V[v].part[k]*P[V[v].by[k]];}}return p;}
fn out(v:u32,c:vec3f)->f32{
  let p=felt(v);var t=0.;
  for(var j=0u;j<u.balls;j++){let e=ball[4u*j+3u];t=max(t,(V[v].under-dist(j,c)-left(p,e.z))*select(1.,V[v].arm,e.w>0.));}
  return min(min(t,u.push),max(dot(V[v].away,c)+V[v].room,0.))*V[v].take*p/(p+max(u.low,1e-3));}
fn undo(m:M34,w:vec3f)->vec3f{ // the bind space vector whose bones' matrix gives w
  let a=m.a.xyz;let b=m.b.xyz;let c=m.c.xyz;let x=cross(b,c);return (x*w.x+cross(c,a)*w.y+cross(a,b)*w.z)/dot(a,x);}
@compute @workgroup_size(64) fn skin(@builtin(global_invocation_id) g:vec3u){
  let v=g.x;if(v>=u.n){return;}var p=V[v].rest;
  for(var s=0u;s<2u;s++){
    let r=V[v].rec[s];if(r>=0){let j=u32(r);let x=X0/4u+${H4}u*s;for(var i=0u;i<${H4}u;i++){let q=Q4[x+i];p+=vec3f(dot(q,V4[j+i]),dot(q,V4[j+${H4}u+i]),dot(q,V4[j+${2 * H4}u+i]));}}
    let k=V[v].key[s];if(k>=0&&u.balls>0u){let o=u32(k);for(var j=0u;j<LQ;j++){let a=amp4[s*LQ+j];p+=vec3f(dot(a,V4[o+j]),dot(a,V4[o+LQ+j]),dot(a,V4[o+2u*LQ+j]));}}}
  let m=blend(v);let h=vec4f(p,1);var w=vec3f(dot(m.a,h),dot(m.b,h),dot(m.c,h));
  if(u.balls>0u&&u.push>0.&&V[v].take>0.){let g=vec4f(w,1);let t=out(v,vec3f(dot(u.cup[0],g),dot(u.cup[1],g),dot(u.cup[2],g)));
    if(t>0.){let d=t*V[v].dir;let e=vec3f(dot(u.back[0].xyz,d),dot(u.back[1].xyz,d),dot(u.back[2].xyz,d));w+=e;p+=undo(m,e);}}
  B[v]=vec4f(p,1);}
struct M34{a:vec4f,b:vec4f,c:vec4f};
fn blend(v:u32)->M34{var m:M34;let j=V[v].joint;let w=V[v].weight;for(var k=0u;k<4u;k++){if(w[k]>0.){let o=3u*j[k];m.a+=w[k]*boneW[o];m.b+=w[k]*boneW[o+1u];m.c+=w[k]*boneW[o+2u];}}return m;}
@compute @workgroup_size(64) fn normal(@builtin(global_invocation_id) g:vec3u){ // the turn of the recomputed normal in bind space, applied to the authored one
  let v=g.x;if(v>=u.n){return;}var o=nrm[2u*v+1u].xyz;
  if(adj[v]<adj[v+1u]){let x=B[v].xyz;var s=vec3f(0);for(var k=adj[v];k<adj[v+1u];k+=2u){s+=cross(B[adj[k]].xyz-x,B[adj[k+1u]].xyz-x);}
    let b=normalize(s+vec3f(1e-20));let a=nrm[2u*v].xyz;let c=cross(a,b);let d=dot(a,b);o=o*d+cross(c,o)+c*dot(c,o)/(1.+max(d,-.999));}
  oN[v]=vec4f(o,0);}
`) };
}

// Every stage writes to one and the same buffer, so that each has to wait for the one before because of a write. Where nothing but a read
// comes before a write, drivers of the Adreno 8xx go on without waiting (github.com/google-ai-edge/LiteRT/issues/8065)
const linked = code => code.replace(/@compute @workgroup_size\(\d+\) fn \w+\(@builtin\(\w+\) (\w+):(vec3u|u32)\)\{/g, (head, i, type) => `${head}if(${i}${type === "u32" ? "" : ".x"}==0u){atomicAdd(&chain,1u);}`);
