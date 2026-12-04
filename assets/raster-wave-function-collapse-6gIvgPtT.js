import{D as e,I as t,M as n,N as r,_ as i,j as a,v as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as c,n as l}from"./construction-snapshot-DoJVhTks.js";import{a as u}from"./raster-grid-metadata-DO6MhI3g.js";import{r as d}from"./raster-storage-preflight-7PdhsIKy.js";import{t as f}from"./gpu-reduction-3lRYdrui.js";import{r as p}from"./analysis-validation-error-CvcPbFHS.js";import{c as m,d as h,o as g,s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as v}from"./counter-random-stream-kernels-8i3rYjhA.js";import{t as y}from"./gpu-raster-grid-Czdi1kaA.js";import{n as b}from"./define-run-CmSjKmXo.js";import{M as x,N as S}from"./pointer-overlay-BrluZLp7.js";import{Ec as C}from"./entry-preview-BpX85BBF.js";import{t as w}from"./bands-B1XJ904f.js";import{a as T,i as E}from"./gestures-1xRYRQUE.js";var D=`
const ITERATION_COUNT: u32 = 0u;
const RESTART_COUNT: u32 = 1u;
const RESET_DOMAINS: u32 = 2u;
const OBSERVED_CELL: u32 = 3u;
const OBSERVED_MASK: u32 = 4u;
const COMPLETE: u32 = 5u;
const CONTRADICTION: u32 = 6u;
const ITERATION_LIMIT_REACHED: u32 = 7u;
const MISSING_TILE: u32 = 0xffffffffu;
`,O=`
const CONTRADICTION_KEY: u32 = 0u;
const CHANGED_KEY: u32 = 1u;
const OBSERVATION_KEY_BASE: u32 = 2u;
const CELL_BITS: u32 = 16u;
const CELL_MASK: u32 = 0xffffu;
`,k=`
${v}
fn getObservationWords(cell: u32, iteration: u32) -> vec4<u32> {
  // Use the shared counter-addressed stream with attempt number as scenario. One block has
  // separate words for the cell priority and the tile choice, so their addresses stay in sync.
  return counterRandomWords(CounterRandomKey(
    parameters[parametersOffset], runState[runStateOffset + RESTART_COUNT], cell, iteration, 0u
  ));
}
`;function A(e,t){let n=t?`return initialDomains[initialDomainsOffset + cell] & FULL_DOMAIN;`:`_ = cell; return FULL_DOMAIN;`;return`
const FULL_DOMAIN: u32 = ${2**e-1}u;

fn getInitialDomain(cell: u32) -> u32 {
  ${n}
}
`}function ee(e,t,n,r,i){return`
${D}
${O}
${i?k+A(n,r):``}
const WIDTH: u32 = ${e}u;
const HEIGHT: u32 = ${t}u;

fn getSourceDomain(cell: u32) -> u32 {
  ${i?`
  if (runState[runStateOffset + RESET_DOMAINS] != 0u) {
    return getInitialDomain(cell);
  }
  if (cell == runState[runStateOffset + OBSERVED_CELL]) {
    return runState[runStateOffset + OBSERVED_MASK];
  }
  `:``}
  return sourceDomains[sourceDomainsOffset + cell];
}

fn getRule(tile: u32, direction: u32) -> u32 {
  return parameters[parametersOffset + 1u + 2u * tile + direction];
}

// For an east or south edge, keep each current tile with some allowed neighbor.
fn getForwardSupport(domain: u32, neighbor: u32, direction: u32) -> u32 {
  var supported = 0u;
  var remaining = domain;
  while (remaining != 0u) {
    let tile = firstTrailingBit(remaining);
    let bit = 1u << tile;
    if ((getRule(tile, direction) & neighbor) != 0u) {
      supported |= bit;
    }
    remaining ^= bit;
  }
  return supported;
}

// For the reverse arc of that same edge, union the rows of the neighbor's possible tiles.
fn getReverseSupport(domain: u32, neighbor: u32, direction: u32) -> u32 {
  var supported = 0u;
  var remaining = neighbor;
  while (remaining != 0u) {
    let tile = firstTrailingBit(remaining);
    supported |= getRule(tile, direction);
    remaining ^= 1u << tile;
  }
  return domain & supported;
}
`}function te(e){return`
let original = getSourceDomain(index);
let column = index % WIDTH;
let row = index / WIDTH;
var domain = original;
if (column + 1u < WIDTH) {
  domain = getForwardSupport(domain, getSourceDomain(index + 1u), 0u);
}
if (column != 0u && domain != 0u) {
  domain = getReverseSupport(domain, getSourceDomain(index - 1u), 0u);
}
if (row + 1u < HEIGHT && domain != 0u) {
  domain = getForwardSupport(domain, getSourceDomain(index + WIDTH), 1u);
}
if (row != 0u && domain != 0u) {
  domain = getReverseSupport(domain, getSourceDomain(index - WIDTH), 1u);
}
destinationDomains[destinationDomainsOffset + index] = domain;

var cellKey = MISSING_TILE;
if (domain == 0u) {
  cellKey = CONTRADICTION_KEY;
} else if (domain != original) {
  cellKey = CHANGED_KEY;
}
${e?`
let tileCount = countOneBits(domain);
var priorityWord = MISSING_TILE;
if (cellKey == MISSING_TILE && tileCount > 1u) {
  priorityWord = getObservationWords(index, runState[runStateOffset + ITERATION_COUNT]).x;
  // Entropy ranks first. The high priority word selects the eligible bucket for the next minimum.
  cellKey = OBSERVATION_KEY_BASE + (((tileCount - 2u) << CELL_BITS) | (priorityWord >> CELL_BITS));
}
tieKeys[tieKeysOffset + index] = priorityWord;
`:``}
cellKeys[cellKeysOffset + index] = cellKey;
`}var ne=`
let summary = minimumKey[minimumKeyOffset];
var tieKey = MISSING_TILE;
if (summary >= OBSERVATION_KEY_BASE && summary != MISSING_TILE &&
    cellKeys[cellKeysOffset + index] == summary) {
  tieKey = ((tieKeys[tieKeysOffset + index] & CELL_MASK) << CELL_BITS) | index;
}
tieKeys[tieKeysOffset + index] = tieKey;
`;function re(e,t){return`
${D}
${O}
${e?k+`override MAXIMUM_RESTARTS: u32;`:``}
override HAS_NEXT_ROUND: u32;
override NEXT_ROUND_WORD_OFFSET: u32;

fn armNextRound() {
  ${t}
}
`}function ie(e){return e?`
let iteration = runState[runStateOffset + ITERATION_COUNT];
runState[runStateOffset + ITERATION_COUNT] = iteration + 1u;
runState[runStateOffset + RESET_DOMAINS] = 0u;
runState[runStateOffset + OBSERVED_CELL] = MISSING_TILE;

let summary = minimumKey[minimumKeyOffset];
if (summary == CONTRADICTION_KEY) {
  let canRestart = runState[runStateOffset + RESTART_COUNT] < MAXIMUM_RESTARTS;
  if (canRestart && HAS_NEXT_ROUND != 0u) {
    runState[runStateOffset + RESTART_COUNT] += 1u;
    runState[runStateOffset + RESET_DOMAINS] = 1u;
    armNextRound();
    return;
  }
  runState[runStateOffset + CONTRADICTION] = 1u;
  runState[runStateOffset + ITERATION_LIMIT_REACHED] = u32(canRestart);
} else if (summary == MISSING_TILE) {
  runState[runStateOffset + COMPLETE] = 1u;
} else if (HAS_NEXT_ROUND == 0u) {
  runState[runStateOffset + ITERATION_LIMIT_REACHED] = 1u;
} else {
  if (summary != CHANGED_KEY) {
    // An eligible cell is guaranteed by summary. If the minimum ties the unsigned sentinel,
    // the sole eligible minimum is the final address with all 16 low priority bits set.
    let cell = minimumTieKey[minimumTieKeyOffset] & CELL_MASK;
    var remaining = revisedDomains[revisedDomainsOffset + cell];
    let randomWords = getObservationWords(cell, iteration);
    let ordinal = philoxMulHiLo(randomWords.y, countOneBits(remaining)).x;
    // ordinal is at most 31. Drop that many lower-index members of the domain.
    for (var skipped = 0u; skipped < ordinal; skipped++) {
      remaining &= remaining - 1u;
    }
    runState[runStateOffset + OBSERVED_CELL] = cell;
    runState[runStateOffset + OBSERVED_MASK] = 1u << firstTrailingBit(remaining);
  }
  armNextRound();
}
`:`
runState[runStateOffset + ITERATION_COUNT] += 1u;
let summary = minimumKey[minimumKeyOffset];
if (summary == CONTRADICTION_KEY) {
  runState[runStateOffset + CONTRADICTION] = 1u;
} else if (summary == MISSING_TILE) {
  runState[runStateOffset + COMPLETE] = 1u;
} else if (HAS_NEXT_ROUND == 0u) {
  runState[runStateOffset + ITERATION_LIMIT_REACHED] = 1u;
} else {
  armNextRound();
}
`}var j=256,M=3,N=3;function P(e,t,n){let r=e>j?3:2;return 4+t*(n===`collapse`?3+2*r:2+r)}function F(e,t,n,r,i,a){return new f({id:t,input:n,output:r,operation:`min`}).getCommandNodes(e).map((e,n)=>{p(t,e.type===`compute`,`each GPUReduction level must be one compute node`);let{condition:r,extraResources:o}=i.getGate(a+(n===0?1:2));return{...e,condition:r,resources:[...e.resources??[],...o]}})}function I(e,t){let{id:n,width:r,height:i,tileCount:a,maximumIterations:o,initialDomains:s,parameters:l}=t,u=t.mode===`collapse`,d=u?`GPUWaveFunctionCollapse`:`GPUWaveFunctionCollapsePropagation`,f=r*i,v=m(f),y=[Math.ceil(f/v),Math.ceil(f/j),1];if(o>0){let t=Math.min(e.device.limits.maxComputeWorkgroupSizeX,e.device.limits.maxComputeInvocationsPerWorkgroup);p(n,t>=j,`device compute workgroup size must support ${j} invocations for the reduction (limit ${t})`);let r=Math.max(...y),i=e.device.limits.maxComputeWorkgroupsPerDimension;p(n,i>=r,`device compute workgroups per dimension must be at least ${r} for grid cell count (limit ${i})`)}let b=Math.max(1,Math.ceil(o/2)),x=[[f],[f,j],[1]],S=Array.from({length:b},()=>x).flat(),C=g(e,{id:`${n}-first-dispatch`,operation:d,shapes:S}),w=g(e,{id:`${n}-second-dispatch`,operation:d,shapes:S}),T=y.map((e,t)=>{let n=t*M;return`
firstDispatch[firstDispatchOffset + recordBase + ${n}u] = select(0u, ${o>0?e:0}u, index == 0u);
firstDispatch[firstDispatchOffset + recordBase + ${n+1}u] = 1u;
firstDispatch[firstDispatchOffset + recordBase + ${n+2}u] = 1u;
secondDispatch[secondDispatchOffset + recordBase + ${n}u] = 0u;
secondDispatch[secondDispatchOffset + recordBase + ${n+1}u] = 1u;
secondDispatch[secondDispatchOffset + recordBase + ${n+2}u] = 1u;`}).join(`
`),E=y.map((e,t)=>`dispatch[dispatchOffset + NEXT_ROUND_WORD_OFFSET + ${t*M}u] = ${e}u;`).join(`
  `),k=c(e,`${n}-first-domains`,`uint32`,f),P=c(e,`${n}-second-domains`,`uint32`,f),I=c(e,`${n}-cell-keys`,`uint32`,f),L=c(e,`${n}-minimum-key`,`uint32`,1),R=u?c(e,`${n}-tie-keys`,`uint32`,f):void 0,z=u?c(e,`${n}-minimum-tie-key`,`uint32`,1):void 0,B=c(e,`${n}-run-state`,`uint32`,8),V=s?[h(`initialDomains`,s)]:[],H=h(`runState`,B),U=h(`runState`,B,`read_write`),W=h(`parameters`,l),G=h(`minimumKey`,L),K=R?[h(`tieKeys`,R,`read_write`)]:[],q=[_(e,{id:`${n}-initialize-run`,operation:d,invocationCount:b,bindings:[U,h(`firstDispatch`,C.view,`read_write`),h(`secondDispatch`,w.view,`read_write`)],declarations:D,body:`
let recordBase = index * 9u;
${T}
if (index == 0u) {
  runState[runStateOffset + ITERATION_COUNT] = 0u;
  runState[runStateOffset + RESTART_COUNT] = 0u;
  runState[runStateOffset + RESET_DOMAINS] = 0u;
  runState[runStateOffset + OBSERVED_CELL] = MISSING_TILE;
  runState[runStateOffset + OBSERVED_MASK] = 0u;
  runState[runStateOffset + COMPLETE] = 0u;
  runState[runStateOffset + CONTRADICTION] = 0u;
  runState[runStateOffset + ITERATION_LIMIT_REACHED] = ${Number(o===0)}u;
}
`}),_(e,{id:`${n}-initialize-domains`,operation:d,invocationCount:f,bindings:[...V,h(`firstDomains`,k,`read_write`),h(`secondDomains`,P,`read_write`)],declarations:A(a,!!s),body:`
let domain = getInitialDomain(index);
firstDomains[firstDomainsOffset + index] = domain;
secondDomains[secondDomainsOffset + index] = domain;
`})],J=ee(r,i,a,!!s,u),Y=te(u),X=re(u,E),Z=ie(u);for(let r=0;r<o;r++){let i=r%2==0,[a,s]=i?[k,P]:[P,k],[c,l]=i?[C,w]:[w,C],p=Math.floor(r/2)*N,m=r+1<o;q.push(_(e,{id:`${n}-propagate-${r}`,operation:d,invocationCount:f,...c.getGate(p),bindings:[W,...u?[H,...V]:[],h(`sourceDomains`,a),h(`destinationDomains`,s,`read_write`),h(`cellKeys`,I,`read_write`),...K],declarations:J,body:Y}),...F(e,`${n}-minimum-${r}`,I,L,c,p)),R&&z&&q.push(_(e,{id:`${n}-resolve-tie-${r}`,operation:d,invocationCount:f,...c.getGate(p),bindings:[G,h(`cellKeys`,I),...K],declarations:D+O,body:ne}),...F(e,`${n}-minimum-tie-${r}`,R,z,c,p)),q.push(_(e,{id:`${n}-advance-${r}`,operation:d,invocationCount:1,...c.getGate(p+2),bindings:[U,G,l.binding,...z?[W,h(`minimumTieKey`,z),h(`revisedDomains`,s)]:[]],declarations:X,constants:{HAS_NEXT_ROUND:Number(m),NEXT_ROUND_WORD_OFFSET:m?Math.floor((r+1)/2)*9:0,...t.mode===`collapse`?{MAXIMUM_RESTARTS:t.maximumRestarts}:{}},body:Z}))}let{status:Q}=t.output,$=t.mode===`collapse`?{name:`tiles`,view:t.output.tileIds,value:`select(MISSING_TILE, firstTrailingBit(domain), countOneBits(domain) == 1u)`}:{name:`domains`,view:t.output.domains,value:`domain`};return q.push(_(e,{id:`${n}-publish-${$.name}`,operation:d,invocationCount:f,bindings:[H,h(`firstDomains`,k),h(`secondDomains`,P),h(`resultValues`,$.view,`read_write`)],declarations:D,body:`
var domain = firstDomains[firstDomainsOffset + index];
if ((runState[runStateOffset + ITERATION_COUNT] & 1u) != 0u) {
  domain = secondDomains[secondDomainsOffset + index];
}
resultValues[resultValuesOffset + index] = ${$.value};
`}),_(e,{id:`${n}-publish-status`,operation:d,invocationCount:1,bindings:[H,...Object.entries(Q).map(([e,t])=>h(e,t,`read_write`))],declarations:D,body:`
let finished = runState[runStateOffset + COMPLETE];
complete[completeOffset] = finished;
converged[convergedOffset] = finished;
contradiction[contradictionOffset] = runState[runStateOffset + CONTRADICTION];
iterationCount[iterationCountOffset] = runState[runStateOffset + ITERATION_COUNT];
iterationLimitReached[iterationLimitReachedOffset] = runState[runStateOffset + ITERATION_LIMIT_REACHED];
${u?`restartCount[restartCountOffset] = runState[runStateOffset + RESTART_COUNT];`:``}
`})),q}var L=`wave-function-collapse`,R=65536,z=1024;function B(e){return 1+2*e}function V(e){let{tileCount:t,seed:n=0,east:r,south:a}=e,o=L;i(o,`tileCount`,t,1,32),i(o,`seed`,n,0,4294967295);for(let[e,n]of Object.entries({east:r,south:a}))p(o,n?.length===t,`${e} must contain ${t} masks`);let s=2**t-1,c=new Uint32Array(B(t));c[0]=n;for(let e=0;e<t;e++){let t=r[e],n=a[e];i(o,`east[${e}]`,t,0,s),i(o,`south[${e}]`,n,0,s),c[1+2*e]=t,c[2+2*e]=n}return c}var H=[`complete`,`converged`,`contradiction`,`iterationCount`,`iterationLimitReached`];function U(e,t){let{id:n=t,grid:r,tileCount:a,maximumIterations:o=128,initialDomains:s,parameters:c}=l(e,[`id`,`grid`,`tileCount`,`maximumIterations`,`initialDomains`,`parameters`]);p(n,typeof r==`object`&&!!r,`grid must supply raster metadata`);let d=l(r,[`width`,`height`,`affine`,`pixelInterpretation`]);p(n,Array.isArray(d.affine),`grid affine must be six finite values`);let f=u(n,d);return i(n,`grid cell count`,f,1,R),i(n,`tileCount`,a,1,32),i(n,`maximumIterations`,o,0,z),{id:n,width:d.width,height:d.height,tileCount:a,maximumIterations:o,initialDomains:s,parameters:c}}function W(e,t,r){let i=`output.status must contain only ${r.join(`, `)}`;return p(e,typeof t==`object`&&!!t,i),n(e,t,r,()=>i),l(t,r)}function G(e,n,i,o,c){let{id:l,width:u,height:d,initialDomains:f,parameters:m,tileCount:h}=e,g=`output.${i}`,_={initialDomains:f,parameters:m},v={[g]:o};for(let[e,t]of Object.entries(c))v[`output.status.${e}`]=t;let y={..._,...v};for(let[e,t]of Object.entries(y)){if(e===`initialDomains`&&t===void 0)continue;let i=e===`parameters`?B(h):e===`initialDomains`||e===g?u*d:1;a(t,[`uint32`],{id:l,contributor:n},e),r(l,e,t,i)}s(l,v,_);let b=new Map;for(let[e,n]of Object.entries(v)){let r=t(n),i=b.get(r);p(l,i===void 0,`${e} must use a different buffer from ${i}`),b.set(r,e)}return Object.values(y)}function K(t,n,r){let{id:i,width:a,height:o,maximumIterations:s}=n;e(i,t,r),d(t,i,r,{"each domain plane, per-cell key plane, and largest minimum-reduction level":a*o*Uint32Array.BYTES_PER_ELEMENT,"each indirect dispatch table":Math.max(1,Math.ceil(s/2))*9*Uint32Array.BYTES_PER_ELEMENT})}var q=[...H,`restartCount`],J=class{id;estimatedCommandNodeCount;nodeProps;views;constructor(e){p(L,typeof e==`object`&&!!e,`props must supply the wave function collapse configuration`);let t=U(e,L),{id:n,width:r,height:a,maximumIterations:s}=t,{maximumRestarts:c=0,output:u}=l(e,[`maximumRestarts`,`output`]);i(n,`maximumRestarts`,c,0,32),p(n,typeof u==`object`&&!!u,`output must supply tileIds and status`);let{tileIds:d,status:f}=l(u,[`tileIds`,`status`]),m=W(n,f,q);this.id=n,this.estimatedCommandNodeCount=P(r*a,s,`collapse`),o(n,this.estimatedCommandNodeCount),this.views=G(t,`GPUWaveFunctionCollapse`,`tileIds`,d,m),this.nodeProps={...t,mode:`collapse`,maximumRestarts:c,output:{tileIds:d,status:m}}}getCommandNodes(e){return K(e,this.nodeProps,this.views),I(e,this.nodeProps)}},Y=4,X=15,Z=[2,1,8,4],Q=[10,5,10,5],$=b({parameters:C,rebuildOn:[`maximumIterations`],caption:`Pin a tile to constrain a synthetic checkerboard. Unresolved cells stay muted.`,createInputs({world:e}){let t=y({width:9,height:7,cellSize:[e.width/9,e.height/7],origin:[0,e.height]}),n=Array.from({length:63},(t,n)=>T({columns:9,rows:7},e,n%9,Math.floor(n/9)));return{columns:9,rows:7,grid:t,centers:S(Float32Array.from(n.flat())),pin:Math.floor(n.length/2)}},build(e,t,n){let r=new Uint32Array(t.columns*t.rows),i=e.allocate(`initial-domains`,`uint32`,r.length),a=e.allocate(`rules`,`uint32`,9),o=e.allocate(`tile-ids`,`uint32`,r.length),s=e.allocate(`complete`,`uint32`,1),c=e.allocate(`iteration-count`,`uint32`,1),l=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new J({grid:t.grid,tileCount:Y,initialDomains:i.view,parameters:a.view,maximumIterations:n.maximumIterations,output:{tileIds:o.view,status:{complete:s.view,converged:l(`converged`),contradiction:l(`contradiction`),iterationCount:c.view,iterationLimitReached:l(`iteration-limit-reached`),restartCount:l(`restart-count`)}}})),{outputs:{tileIds:o,complete:s,iterationCount:c},update(e){r.fill(X),r[t.pin]=1,i.write(r),a.write(V({tileCount:Y,seed:e.seed,east:Z,south:Q}))}}},interaction:{kind:`place`,hint:`pin tile 0`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=x(t.centers,e.x,e.y,t.pin),o=a!==t.pin;t.pin=a;let s=a%t.columns,c=Math.floor(a/t.columns),l=i(n.iterationCount)?.[0],u=i(n.complete)?.[0],d=o||l===void 0?``:` · ${l} sweeps${u?``:` (partial)`}`;return{rerun:o,glyphs:[E(t,r,s,c)],readout:`Tile 0 at ${s+1}, ${c+1}${d}`}}},draw:({inputs:e,outputs:t})=>[w(e,t.tileIds,{range:[0,3]})]});export{$ as default};