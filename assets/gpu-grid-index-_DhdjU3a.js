import{f as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-grid-coordinate-DwQPYH7E.js";import{n,t as r}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{n as i,t as a}from"./gpu-scan-DYqXBYCv.js";import{n as o,t as s}from"./gpu-scatter-CGIcbWn7.js";import{d as c,f as l,g as u,u as d,v as f,y as p}from"./construction-snapshot-DoJVhTks.js";import{n as m}from"./graph-vector-view-utils-yrbf6rx_.js";import{i as h,r as g,t as _}from"./gpu-chunk-utils-DgInFgjk.js";var v=256;function y(e,t,n){h(t,[e.positions,...e.sourceIds?[e.sourceIds]:[]],[e.cellOffsets,e.objectIds,e.count,e.overflow]);let r=[],l=g(t,e.cellOffsets,0,e.cellCount),f=d(t,`${e.id}-counts`,l),p=d(t,`${e.id}-cursors`,l),v=m(e.positions),y=v.map((n,r)=>c(t,`${e.id}-ranks-${r}`,`uint32`,n.length)),C=e.sourceIds?void 0:v.map((n,r)=>c(t,`${e.id}-ids-${r}`,`uint32`,n.length)),w=e.firstSourceIndex;for(let[i,a]of v.entries()){if(a.length){let o=y[i],s=C?.[i],c=x(a.length,n);r.push(_(t,{id:`${e.id}-initialize-ranks-${i}`,outputs:{ranks:o,...s?{ids:s}:{}},dispatch:c,source:`
@group(0) @binding(0) var<storage, read_write> ranks: array<u32>;
${s?`@group(0) @binding(1) var<storage, read_write> ids: array<u32>;`:``}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${S(c)}
  if (index >= ${a.length}u) { return; }
  ranks[index] = 0xffffffffu;
  ${s?`ids[index] = ${w}u + index;`:``}
}`}))}w+=a.length}let T=0;for(let[i,a]of f.data.entries()){let o=p.data[i],s=x(a.length,n);r.push(_(t,{id:`${e.id}-initialize-${i}`,outputs:{cellCounts:a,cellCursors:o},dispatch:s,source:`
@group(0) @binding(0) var<storage, read_write> cellCounts: array<u32>;
@group(0) @binding(1) var<storage, read_write> cellCursors: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${S(s)}
  if (index >= ${a.length}u) { return; }
  cellCounts[index] = 0u;
  cellCursors[index] = 0u;
}`}));for(let[o,s]of v.entries()){if(!s.length)continue;let c=x(s.length,n);r.push(_(t,{id:`${e.id}-count-${i}-${o}`,inputs:{positions:s},outputs:{cellCounts:a},dispatch:c,source:b(e,s,c,`@group(0) @binding(1) var<storage, read_write> cellCounts: array<atomic<u32>>;`,`
  if (accepted && cellIndex >= ${T}u && cellIndex - ${T}u < ${a.length}u) {
    atomicAdd(&cellCounts[cellIndex - ${T}u], 1u);
  }`)}))}T+=a.length}r.push(...i(new a({id:`${e.id}-scan`,input:f,output:l}),t,n));let E=f.data[f.data.length-1],D=l.data[l.data.length-1],O=g(t,e.cellOffsets,e.cellCount,1).data[0];r.push(_(t,{id:`${e.id}-finalize`,inputs:{counts:E,offsets:D},outputs:{count:e.count,overflow:e.overflow},dispatch:{x:1,y:1,z:1},workgroupSize:1,source:`
@group(0) @binding(0) var<storage, read> counts: array<u32>;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> count: array<u32>;
@group(0) @binding(3) var<storage, read_write> overflow: array<u32>;
@compute @workgroup_size(1)
fn main() {
  let total = counts[${E.length-1}u] + offsets[${u(D)+D.length-1}u];
  count[${u(e.count)}u] = total;
  overflow[${u(e.overflow)}u] = select(0u, 1u, total > ${e.objectIds.length}u);
}`})),r.push(_(t,{id:`${e.id}-terminal`,inputs:{count:e.count},outputs:{terminal:O},dispatch:{x:1,y:1,z:1},workgroupSize:1,source:`
@group(0) @binding(0) var<storage, read> count: array<u32>;
@group(0) @binding(1) var<storage, read_write> terminal: array<u32>;
@compute @workgroup_size(1)
fn main() {
  terminal[${u(O)}u] = count[${u(e.count)}u];
}`})),T=0;for(let[i,a]of l.data.entries()){let o=p.data[i];for(let[s,c]of v.entries()){if(!c.length||!e.objectIds.length)continue;let l=x(c.length,n);r.push(_(t,{id:`${e.id}-rank-${i}-${s}`,inputs:{positions:c,cellOffsets:a},outputs:{cellCursors:o,ranks:y[s]},dispatch:l,source:b(e,c,l,`
@group(0) @binding(1) var<storage, read> cellOffsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> cellCursors: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> ranks: array<u32>;`,`
  if (accepted && cellIndex >= ${T}u && cellIndex - ${T}u < ${a.length}u) {
    let cell = cellIndex - ${T}u;
    ranks[index] = cellOffsets[${u(a)}u + cell] + atomicAdd(&cellCursors[cell], 1u);
  }`)}))}T+=a.length}let k=0;for(let[i,a]of v.entries())a.length&&e.objectIds.length&&r.push(...o(new s({id:`${e.id}-scatter-${i}`,source:e.sourceIds?g(t,e.sourceIds,k,a.length):C[i],indices:y[i],output:e.objectIds}),t,n)),k+=a.length;return r}function b(e,n,r,i,a){let o=e.gridSize[0],s=e.gridSize[1],c=e.dimension===3?e.gridSize[2]:1,l=e.dimension,d=e.dimension===3?`let z = positions[POSITIONS_OFFSET + index * 3u + 2u];
    let finiteZ = z == z && abs(z) <= 3.402823466e+38;
    let inZ = z >= ${C(e.bounds[2])} && z <= ${C(e.bounds[5])};`:`let finiteZ = true;
    let inZ = true;`,f=e.dimension===3?`let layer = getCoordinate(z, ${C(e.bounds[2])}, ${C(e.bounds[5])}, DEPTH);`:`let layer = 0u;`;return`
const ELEMENT_COUNT: u32 = ${n.length}u;
const POSITIONS_OFFSET: u32 = ${u(n)}u;
const WIDTH: u32 = ${o}u;
const HEIGHT: u32 = ${s}u;
const DEPTH: u32 = ${c}u;
@group(0) @binding(0) var<storage, read> positions: array<f32>;
${i}

${t}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${S(r)}
  var accepted = false;
  var cellIndex = 0u;
  if (index < ELEMENT_COUNT) {
    let x = positions[POSITIONS_OFFSET + index * ${e.dimension}u];
    let y = positions[POSITIONS_OFFSET + index * ${e.dimension}u + 1u];
    ${d}
    let finiteXY = x == x && y == y && abs(x) <= 3.402823466e+38 && abs(y) <= 3.402823466e+38;
    let inX = x >= ${C(e.bounds[0])} && x <= ${C(e.bounds[l])};
    let inY = y >= ${C(e.bounds[1])} && y <= ${C(e.bounds[l+1])};
    if (finiteXY && finiteZ && inX && inY && inZ) {
      accepted = true;
      let column = getCoordinate(x, ${C(e.bounds[0])}, ${C(e.bounds[l])}, WIDTH);
      let row = getCoordinate(y, ${C(e.bounds[1])}, ${C(e.bounds[l+1])}, HEIGHT);
      ${f}
      cellIndex = (layer * HEIGHT + row) * WIDTH + column;
    }
  }
  ${a}
}`}function x(e,t){return r(`GPUGridIndex`,e,v,t)}function S(e){return n(e,v)}function C(e){let t=`${Math.fround(e)}`;return t.includes(`.`)||t.includes(`e`)?t:`${t}.0`}var w=4294967295,T=class{id;positions;sourceIds;firstSourceIndex;gridSize;bounds;cellOffsets;objectIds;count;overflow;dimension;cellCount;updatePolicy=`rebuild`;constructor(e){this.id=e.id??`gpu-grid-index`,this.positions=e.positions,this.sourceIds=e.sourceIds,this.firstSourceIndex=e.firstSourceIndex??0,this.gridSize=e.gridSize,this.bounds=e.bounds,this.cellOffsets=e.cellOffsets,this.objectIds=e.objectIds,this.count=e.count,this.overflow=e.overflow,this.dimension=this.positions.format===`float32x2`?2:3;let t=this.dimension===2?`float32x2`:`float32x3`;for(let e of O(this.positions))p(e,[t],`${this.id} positions`);if(this.gridSize.length!==this.dimension||this.bounds.length!==this.dimension*2)throw Error(`${this.id} positions, gridSize, and bounds must have matching dimensions`);if(this.gridSize.some(e=>!Number.isSafeInteger(e)||e<=0))throw Error(`${this.id} gridSize must contain positive integers`);if(this.cellCount=this.gridSize.reduce((e,t)=>e*t,1),!Number.isSafeInteger(this.cellCount)||this.cellCount>=w)throw Error(`${this.id} cell count must fit in uint32`);if(!this.bounds.every(Number.isFinite)||Array.from({length:this.dimension},(e,t)=>t).some(e=>this.bounds[e]>this.bounds[e+this.dimension]))throw Error(`${this.id} bounds must contain finite ordered minima and maxima`);for(let e of k(this.cellOffsets))f(e,`${this.id} cellOffsets`);for(let e of k(this.objectIds))f(e,`${this.id} objectIds`);if(f(this.count,`${this.id} count`),f(this.overflow,`${this.id} overflow`),this.cellOffsets.length!==this.cellCount+1)throw Error(`${this.id} cellOffsets.length must equal cellCount + 1`);if(this.count.length<1||this.overflow.length<1)throw Error(`${this.id} count and overflow must each contain one uint32 row`);if(this.positions.length>w)throw Error(`${this.id} position count must fit in uint32`);if(!Number.isSafeInteger(this.firstSourceIndex)||this.firstSourceIndex<0||this.firstSourceIndex+this.positions.length>4294967296)throw Error(`${this.id} generated source IDs must fit in uint32`);if(this.sourceIds&&e.firstSourceIndex!==void 0)throw Error(`${this.id} sourceIds and firstSourceIndex are mutually exclusive`);E(this.id,this.positions,this.sourceIds),D(this.id,this.positions,this.sourceIds,this.objectIds)}getCommandNodes(e){let t=[];return t.push(...y(this,e,e.device.limits.maxComputeWorkgroupsPerDimension)),t}};function E(e,t,n){if(n){for(let t of k(n))f(t,`${e} sourceIds`);if(t.length!==n.length)throw Error(`${e} sourceIds.length must equal positions.length`)}}function D(e,t,n,r){for(let n of O(t))if(k(r).some(e=>l(n,e)))throw Error(`${e} positions and objectIds must not overlap`);for(let t of k(n))if(k(r).some(e=>l(t,e)))throw Error(`${e} sourceIds and objectIds must not overlap`)}function O(t){return t instanceof e?t.data:[t]}function k(t){return t?t instanceof e?t.data:[t]:[]}export{T as t};