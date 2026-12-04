import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{O as n,_ as r,j as i,v as a,w as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as s,i as c,r as l}from"./spatial-context-DmS4L1rK.js";import{i as u,n as d,o as f,r as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{u as m}from"./wgsl-common-BKrfDSni.js";import{t as h}from"./cell-row-kernel-DUFYjd_n.js";import{i as g,r as _}from"./s2-hilbert-tables-D0rMRerU.js";import{t as v}from"./cell-construction-snapshot-BWI0c0_F.js";import{a as y}from"./cell-index-wgsl-C6DXnD-j.js";import{r as b,t as x}from"./coastline-shKuV2bs.js";function S(t,n){return e(t,n===void 0||n===`nested`||n===`uniq`,`scheme must be 'nested' or 'uniq'; RING is unsupported; received ${String(n)}`),n===void 0?`nested`:n}var C=`
${_}
${g}
// asin(2/3) in degrees: the latitude where the equatorial belt ends.
const CELL_INDEX_HEALPIX_BELT_LATITUDE: f32 = 41.810314895778596;
${y(`cellIndexHealpixReduceDegrees`)}

fn cellIndexHealpixNestedFromLngLat(longitude: f32, latitude: f32, order: u32) -> vec2u {
  let nside = f32(1u << order);
  let sideMask = (1u << order) - 1u;
  let reduced = cellIndexHealpixReduceDegrees(longitude);
  var wrapped = reduced - 360.0 * floor(reduced / 360.0);
  // Reciprocal division may round a quotient just below an integer upward. Repair the
  // negative residual using its sign bits; do not clamp a point west of the meridian to zero.
  if ((bitcast<u32>(wrapped) & 0x80000000u) != 0u) {
    wrapped = wrapped + 360.0;
  }
  if ((bitcast<u32>(wrapped) & 0x7fffffffu) >= 0x43b40000u) {
    wrapped = wrapped - 360.0;
  }
  // A rounded floor can leave the turn a hair outside [0, 4): clamp, then wrap 4 to 0.
  var tt = clamp(wrapped / 90.0, 0.0, 4.0);
  if (tt >= 4.0) {
    tt = 0.0;
  }
  let clamped = clamp(latitude, -90.0, 90.0);
  var face = 0u;
  var ix = 0u;
  var iy = 0u;
  if (abs(clamped) <= CELL_INDEX_HEALPIX_BELT_LATITUDE) {
    let z = sin(radians(clamped));
    let temp1 = nside * (0.5 + tt);
    let temp2 = nside * z * 0.75;
    // In exact arithmetic both diagonals stay below 5 nside; f32 rounding can reach it.
    let diagonalLimit = (5u << order) - 1u;
    let jp = min(u32(max(temp1 - temp2, 0.0)), diagonalLimit);
    let jm = min(u32(max(temp1 + temp2, 0.0)), diagonalLimit);
    let ifp = jp >> order;
    let ifm = jm >> order;
    if (ifp == ifm) {
      face = ifp | 4u;
    } else if (ifp < ifm) {
      face = ifp;
    } else {
      face = ifm + 8u;
    }
    ix = jm & sideMask;
    iy = sideMask - (jp & sideMask);
  } else {
    var ntt = u32(tt);
    ntt = min(ntt, 3u);
    let tp = tt - f32(ntt);
    let halfColatitude = sin(radians(90.0 - abs(clamped)) * 0.5);
    let tmp = nside * sqrt(6.0 * halfColatitude * halfColatitude);
    let jp = min(u32(tp * tmp), sideMask);
    let jm = min(u32((1.0 - tp) * tmp), sideMask);
    if (clamped >= 0.0) {
      face = ntt;
      ix = sideMask - jm;
      iy = sideMask - jp;
    } else {
      face = ntt + 8u;
      ix = jp;
      iy = jm;
    }
  }
  let path = quadbinGetCompactKey(ix, iy);
  return path | cellShiftLeft(vec2u(0u, face), 2u * order);
}

/** The nested index plus \`4^(order + 1)\`: the UNIQ scheme, never zero and self-describing. */
fn cellIndexHealpixUniq(nested: vec2u, order: u32) -> vec2u {
  let marker = cellShiftLeft(vec2u(0u, 1u), 2u * order + 2u);
  let low = nested.y + marker.y;
  let carry = select(0u, 1u, low < nested.y);
  return vec2u(nested.x + marker.x + carry, low);
}
`,w=4294967295,T=`GPUHealpixPointToCell`,E=class{id;props;spatialContext;estimatedCommandNodeCount;chunkPlan;constructor(e){e=v(e,[`id`,`order`,`scheme`,`spatialContext`,`positions`,`mask`,[`output`,[`cells`,`validity`]]]),this.id=e.id??`healpix-point-to-cell`,this.props=e;let t=this.id;this.spatialContext=s(t,e.spatialContext??l,c),r(t,`order`,e.order,0,29),S(t,e.scheme),this.chunkPlan=p(t,{positions:e.positions,mask:e.mask,outputCells:e.output.cells,validity:e.output.validity}),r(t,`positions row count`,this.chunkPlan.totalLength);for(let e of this.chunkPlan.chunks)e.views.positions&&i(e.views.positions,[`float32x2`],`${t} positions chunk ${e.chunkIndex}`),n(t,`positions chunk components`,e.length*2,w),e.views.mask&&i(e.views.mask,[`uint32`],`${t} mask chunk ${e.chunkIndex}`),n(t,`mask chunk components`,e.length,w),e.views.outputCells&&i(e.views.outputCells,[`uint32x2`],`${t} outputCells chunk ${e.chunkIndex}`),n(t,`outputCells chunk components`,e.length*2,w),e.views.validity&&i(e.views.validity,[`uint32`],`${t} validity chunk ${e.chunkIndex}`),n(t,`validity chunk components`,e.length,w);u(t,e.output),this.estimatedCommandNodeCount=+(this.chunkPlan.chunks.length>0)+this.chunkPlan.nonemptyChunkCount,a(t,this.estimatedCommandNodeCount),o(t,[e.output.cells,e.output.validity],[e.positions,e.mask])}getCommandNodes(e){let{id:r,props:i}=this,{output:a}=i,o=i.scheme===`uniq`;n(r,`storage bindings`,2+Number(!!i.mask)+Object.values(i.output).filter(Boolean).length,e.device.limits.maxStorageBuffersPerShaderStage),f(e,r,this.chunkPlan);for(let n of this.chunkPlan.chunks)t(r,Math.max(n.length,1),256,e.device.limits.maxComputeWorkgroupsPerDimension);let{slots:s,nodes:c}=d(e,{id:`${r}-chunks`,plan:this.chunkPlan}),l=this.chunkPlan.chunks.filter(e=>e.length>0).map(t=>{let n={id:`${r}-keys`,operation:T,variant:`healpix-${o?`uniq`:`nested`}`,bindings:[{name:`chunkParameters`,view:s[t.chunkIndex],type:`u32`,access:`read`},{name:`positions`,view:t.views.positions,type:`f32`,access:`read`},...i.mask?[{name:`rowMask`,view:t.views.mask,type:`u32`,access:`read`}]:[],{name:`cellsOut`,view:t.views.outputCells,type:`u32`,access:`read_write`},...a.validity?[{name:`validityOut`,view:t.views.validity,type:`u32`,access:`read_write`}]:[]],invocationCount:t.length*1,declarations:`const ORDER: u32 = ${i.order}u;
${C}
${m}`,body:`let longitude = positions[positionsOffset + 2u * index];
  let latitude = positions[positionsOffset + 2u * index + 1u];
  var isValid = isFiniteBits(longitude) && isFiniteBits(latitude);
  ${i.mask?`isValid = isValid && rowMask[rowMaskOffset + index] != 0u;`:``}
  var key = vec2u(0u);
  if (isValid) {
    key = cellIndexHealpixNestedFromLngLat(longitude, latitude, ORDER);
    ${o?`key = cellIndexHealpixUniq(key, ORDER);`:``}
  }
  cellsOut[cellsOutOffset + 2u * index] = key.y;
  cellsOut[cellsOutOffset + 2u * index + 1u] = key.x;
  ${a.validity?`validityOut[validityOutOffset + index] = select(0u, 1u, isValid);`:``}`},c={positions:2,rowMask:1,cellsOut:2,validityOut:1};return h(e,{id:`${n.id}-${t.chunkIndex}`,kernelId:T,operation:T,variant:n.variant,length:t.length,parameters:s[t.chunkIndex],bindings:n.bindings.filter(e=>e.name!==`chunkParameters`).map(e=>({...e,components:c[e.name]})),declarations:n.declarations,body:n.body})});return[...c,...l]}},D=[2,2,2,2,3,3,3,3,4,4,4,4],O=[1,3,5,7,0,2,4,6,1,3,5,7];function k(e){let t=0;for(let n=0;n<30;n++)e>>BigInt(2*n)&1n&&(t|=1<<n);return t}function A(e,t,n){let r=D[n]-e-t,i,a;r<1?(i=r,a=1-i*i/3):r>3?(i=4-r,a=i*i/3-1):(i=1,a=(2-r)*2/3);let o=O[n]*i+e-t;return o<0&&(o+=8),o>=8&&(o-=8),[(i<1e-12?NaN:Math.PI/4*(o/i))*180/Math.PI,Math.asin(Math.max(-1,Math.min(1,a)))*180/Math.PI]}function j(e,t){let n=2**t,r=Number(e>>BigInt(2*t)),i=e&(1n<<BigInt(2*t))-1n,a=k(i),o=k(i>>1n),s=(a+.5)/n,c=(o+.5)/n,l=.5/n,u=e=>((e+180)%360+360)%360-180,[d,f]=A(s,c,r),p=[u(d),f];return{center:p,corners:[[-l,-l],[l,-l],[l,l],[-l,l]].map(([e,t])=>{let[n,i]=A(s+e,c+t,r),a=Number.isNaN(n)?p[0]:u(n);for(;a-p[0]>180;)a-=360;for(;a-p[0]<-180;)a+=360;return[a,i]})}}function M(){let e=[];for(let t of b)for(let[n,r]of t)e.push(n,r);return Float32Array.from(e)}function N(e,t=1){let n=e.width*t,r=.96*Math.min(n/360,e.height/180),i=(n-360*r)/2+180*r,a=(e.height-180*r)/2+90*r;return{scale:r,toWorld:(e,t)=>[i+e*r,a+t*r],toLongitudeLatitude:(e,t)=>[(e-i)/r,(t-a)/r],coast:x([r,r],[i,a])}}function P(e,t,n=0n){return Array.from({length:t},(t,r)=>(BigInt(e[r*2+1])<<32n|BigInt(e[r*2]))-n)}function F(e,t,n){let r=e.length,i=new Float32Array(r*8),a=new Float32Array(r*16),o=new Float32Array(r*2),s=new Uint32Array(r*6),c=new Uint32Array(r*2);return e.forEach((e,r)=>{let{corners:l,center:u}=j(e,t);o.set(n.toWorld(u[0],u[1]),r*2);let d=l.map(([e,t])=>n.toWorld(e,t));d.forEach(([e,t],n)=>i.set([e,t],r*8+n*2)),d.forEach(([e,t],n)=>{let[i,o]=d[(n+1)%4];a.set([e,t,i,o],r*16+n*4)}),s.set([0,1,2,0,2,3].map(e=>r*4+e),r*6),c.set([r,r],r*2)}),{count:r,positions:i,centers:o,indices:s,owners:c,triangleCount:r*2,segments:a}}export{j as a,M as i,N as n,E as o,P as r,S as s,F as t};