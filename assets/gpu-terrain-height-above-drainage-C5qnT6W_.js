import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{c as r,i,l as a,r as o,s,t as c}from"./iteration-gate-nodes-BSiTEyn-.js";import{s as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as u,s as d}from"./wgsl-common-BKrfDSni.js";import{a as f,i as p,o as m,r as h,t as g}from"./terrain-flow-tracing-Cf_CPa6a.js";import{a as _}from"./raster-grid-metadata-DO6MhI3g.js";import{r as v}from"./gpu-terrain-flow-C8mRtIt-.js";import{C as y,D as b,N as x,_ as S,j as C,v as w,w as T}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as E,f as D,i as O,r as k}from"./raster-band-utils-CSuUYOxG.js";var A=`GPUTerrainHeightAboveDrainage`;function j(e,c){let{id:f,grid:p,output:m,maximumIterations:g}=c,_=n(m,[`heightAboveDrainage`,`drainageCells`,`status`]),y={..._,status:_.status&&n(_.status,[`converged`,`iterationLimitReached`,`iterationCount`])},b=p.width*p.height,x=t(e,`${f}-current`,`uint32`,b*3),S=t(e,`${f}-next`,`uint32`,b*3),C=r(e,`${f}-average`,A,b),w=`${h(p.width,p.height)}
${d}
${u}
const STATE_WORDS: u32 = 3u;
const WAITING: u32 = 0u;
const RESOLVED: u32 = 1u;
const NO_DRAINAGE: u32 = 2u;
const UNKNOWN: u32 = 3u;
const MULTIPLE: u32 = ${P}u;
const UNRESOLVED: u32 = ${N}u;`,T={name:`elevation`,view:c.elevation,type:`f32`,access:`read`},E={name:`fractions`,view:c.fractions,type:`f32`,access:`read`},D={name:`current`,view:x,type:`u32`,access:`read`},O={name:`next`,view:S,type:`u32`,access:`read_write`},k=[l(e,{id:`${f}-average-init`,operation:A,invocationCount:b,declarations:w,bindings:[T,E,{name:`streams`,view:c.streams,type:`u32`,access:`read`},{...D,access:`read_write`}],body:`let base = currentOffset + index * STATE_WORDS;
var state = WAITING;
var drainage = UNRESOLVED;
var value = getQuietNaN();
let stream = streams[streamsOffset + index];
if (!isFiniteValue(elevation[elevationOffset + index])) {
  state = NO_DRAINAGE; drainage = NO_CELL;
} else if (stream == ${v}u) {
  state = UNKNOWN;
} else if (stream != 0u) {
  state = RESOLVED; drainage = index; value = 0.0;
} else {
  var valid = true;
  var total = 0.0;
  for (var direction = 0u; direction < 8u; direction++) {
    let fraction = fractions[fractionsOffset + index * 8u + direction];
    valid = valid && isFiniteValue(fraction) && fraction >= 0.0;
    if (fraction > 0.0 && getFlowReceiver(index, 1u << direction) == NO_CELL) { valid = false; }
    total += fraction;
  }
  if (!valid || (total != 0.0 && abs(total - 1.0) > 0.00001)) {
    state = UNKNOWN;
  } else if (total == 0.0) {
    state = NO_DRAINAGE; drainage = NO_CELL;
  }
}
current[base] = state;
current[base + 1u] = bitcast<u32>(value);
current[base + 2u] = drainage;`}),s(e,{id:`${f}-average-reset`,operation:A,state:C})];for(let t=0;t<g;t++){let n=`${f}-average-round-${t}`,r=a(C,n);k.push(l(e,{id:n,operation:A,variant:`fractional-hand`,invocationCount:b,declarations:w,...r,bindings:[D,O,T,E,{name:`status`,view:C.status,type:`atomic<u32>`,access:`read_write`}],body:`let base = currentOffset + index * STATE_WORDS;
let nextBase = nextOffset + index * STATE_WORDS;
var state = current[base];
var value = bitcast<f32>(current[base + 1u]);
var drainage = current[base + 2u];
if (state == WAITING) {
  var waiting = false;
  var missing = false;
  var unknown = false;
  var total = 0.0;
  var average = 0.0;
  var firstDrainage = NO_CELL;
  for (var direction = 0u; direction < 8u; direction++) {
    let fraction = fractions[fractionsOffset + index * 8u + direction];
    if (fraction <= 0.0) { continue; }
    let neighbor = getFlowReceiver(index, 1u << direction);
    let neighborBase = currentOffset + neighbor * STATE_WORDS;
    let neighborState = current[neighborBase];
    waiting = waiting || neighborState == WAITING;
    missing = missing || neighborState == NO_DRAINAGE;
    unknown = unknown || neighborState == UNKNOWN;
    if (neighborState != RESOLVED) { continue; }
    let drop = elevation[elevationOffset + index] - elevation[elevationOffset + neighbor];
    average += fraction * (drop + bitcast<f32>(current[neighborBase + 1u]));
    total += fraction;
    let neighborDrainage = current[neighborBase + 2u];
    if (firstDrainage == NO_CELL) { firstDrainage = neighborDrainage; }
    else if (firstDrainage != neighborDrainage) { firstDrainage = MULTIPLE; }
  }
  // Every positive branch must reach a stream, matching TauDEM's contamination check.
  if (waiting) { /* Downstream dependencies must finish before classifying this row. */ }
  else if (missing) { state = NO_DRAINAGE; drainage = NO_CELL; }
  else if (unknown) { state = UNKNOWN; }
  else {
    value = average / total;
    if (isFiniteValue(value)) { state = RESOLVED; drainage = firstDrainage; }
    else { state = NO_DRAINAGE; drainage = NO_CELL; value = getQuietNaN(); }
  }
  // A cycle must consume its budget even when no readiness word changes.
  atomicOr(&status[statusOffset], 1u);
}
next[nextBase] = state;
next[nextBase + 1u] = bitcast<u32>(value);
next[nextBase + 2u] = drainage;`}),l(e,{id:`${f}-average-copy-${t}`,operation:A,variant:`fractional-hand-copy`,invocationCount:b,...a(C,`${n}-copy`),bindings:[{...O,access:`read`},{...D,access:`read_write`}],body:`for (var word = 0u; word < 3u; word++) {
  current[currentOffset + index * 3u + word] = next[nextOffset + index * 3u + word];
}`}),i(e,{id:`${f}-average-gate-${t}`,operation:A,state:C,maximumIterations:g}))}let j=[D];y.heightAboveDrainage&&j.push({name:`height`,view:y.heightAboveDrainage,type:`f32`,access:`read_write`}),y.drainageCells&&j.push({name:`drainage`,view:y.drainageCells,type:`u32`,access:`read_write`}),y.status?.converged&&j.push({name:`converged`,view:y.status.converged,type:`atomic<u32>`,access:`read_write`});let M=l(e,{id:`${f}-average-publish`,operation:A,invocationCount:b,bindings:j,body:`let base = currentOffset + index * 3u;
${y.status?.converged?`if (current[base] == 3u) { atomicStore(&converged[convergedOffset], 0u); }`:``}
${y.heightAboveDrainage?`height[heightOffset + index] = bitcast<f32>(current[base + 1u]);`:``}
${y.drainageCells?`drainage[drainageOffset + index] = current[base + 2u];`:``}`});return(y.status?.converged||y.status?.iterationLimitReached||y.status?.iterationCount)&&k.push(o(e,{id:`${f}-average-finalize`,operation:A,state:C,...y.status})),k.push(M),k}var M=`GPUTerrainHeightAboveDrainage`,N=4294967294,P=4294967293,F=class{id;props;estimatedCommandNodeCount;constructor(t){this.id=t.id??`terrain-height-above-drainage`,this.props=t;let{id:n}=this,{output:r}=t,i=_(n,t.grid),a=t.maximumIterations??(t.flowFractions?128:32);S(n,`maximumIterations`,a,1,c),this.estimatedCommandNodeCount=t.flowFractions?5+3*a:7+a+Math.ceil(a/4),w(n,this.estimatedCommandNodeCount),e(n,!!t.flowDirections!=!!t.flowFractions,`flowDirections and flowFractions require exactly one routing input`),e(n,!t.flowFractions||t.directionEncoding===void 0,`directionEncoding requires flowDirections`),p(n,t.directionEncoding),e(n,!!(r.heightAboveDrainage||r.drainageCells),`output requires at least one output view`),t.flowDirections&&f(n,`flowDirections`,t.flowDirections,`uint32`,i),t.flowFractions&&(e(n,t.flowFractions.format===`float32`,`flowFractions must use float32`),C(t.flowFractions,[`float32`],`${n} flowFractions`),x(n,`flowFractions`,t.flowFractions,i*8)),f(n,`streams`,t.streams,`uint32`,i),r.heightAboveDrainage&&f(n,`output.heightAboveDrainage`,r.heightAboveDrainage,`float32`,i),r.drainageCells&&f(n,`output.drainageCells`,r.drainageCells,`uint32`,i),e(n,t.elevation.storage.kind!==`buffer`||t.elevation.storage.values.length===i,`elevation must contain one value per cell`),m(n,r.status);let o=[r.heightAboveDrainage,r.drainageCells,r.status?.converged,r.status?.iterationLimitReached,r.status?.iterationCount];T(n,o,[...k(t.elevation),t.flowDirections,t.flowFractions,t.streams]),D(n,o,[])}getCommandNodes(e){let{id:n,props:r}=this,{output:i}=r,{width:a,height:o}=r.grid,s=a*o;y(e.device,n,`HAND scratch`,s*(r.flowFractions?12:4),`reduce the grid dimensions`),r.flowFractions&&y(e.device,n,`flowFractions`,s*32,`reduce the grid dimensions`),E(n,e,r.elevation,[]),b(n,e,[r.flowDirections,r.flowFractions,r.streams,i.heightAboveDrainage,i.drainageCells,i.status?.converged,i.status?.iterationLimitReached,i.status?.iterationCount]);let c=[],f;if(i.heightAboveDrainage||r.flowFractions){let t=O(e,n,r.elevation,r.grid,!0);c.push(...t.nodes),f=t.band.storage.values}if(r.flowFractions&&f)return[...c,...j(e,{id:n,grid:r.grid,elevation:f,fractions:r.flowFractions,streams:r.streams,output:i,maximumIterations:r.maximumIterations??128})];let p=r.flowDirections,m=t(e,`${n}-pointer`,`uint32`,s);c.push(...g(e,{id:n,operation:M,width:a,height:o,maximumIterations:r.maximumIterations??32,flowDirections:p,directionEncoding:r.directionEncoding,pointer:m,stops:{kind:`streams`,streams:r.streams},converged:i.status?.converged,iterationLimitReached:i.status?.iterationLimitReached,iterationCount:i.status?.iterationCount}));let _=[{name:`flowDirections`,view:p,type:`u32`,access:`read`},{name:`streams`,view:r.streams,type:`u32`,access:`read`},{name:`pointer`,view:m,type:`u32`,access:`read`}];return i.drainageCells&&_.push({name:`drainageOut`,view:i.drainageCells,type:`u32`,access:`read_write`}),f&&i.heightAboveDrainage&&_.push({name:`elevation`,view:f,type:`f32`,access:`read`},{name:`heightOut`,view:i.heightAboveDrainage,type:`f32`,access:`read_write`}),i.status?.converged&&_.push({name:`converged`,view:i.status.converged,type:`atomic<u32>`,access:`read_write`}),c.push(l(e,{id:`${n}-height`,operation:M,variant:`height-above-drainage`,bindings:_,invocationCount:s,declarations:`${h(a,o,r.directionEncoding)}
${d}
${u}`,body:`let reached = pointer[pointerOffset + index];
  var drainage = NO_CELL;
  let reachedCode = getFlowDirectionCode(flowDirections[flowDirectionsOffset + reached]);
  if (flowDirections[flowDirectionsOffset + index] != NO_CELL &&
      flowDirections[flowDirectionsOffset + reached] != NO_CELL) {
    if (pointer[pointerOffset + reached] != reached) {
      // Pointer jumping stopped early: 'reached' is an intermediate cell, not the first stream.
      drainage = ${N}u;
    } else if (streams[streamsOffset + reached] != 0u) {
      // An unresolved stream word stops the path too: the first stream may be that cell or lie
      // further down, so the drainage cell is unknown rather than wrong.
      drainage = select(reached, ${N}u,
        streams[streamsOffset + reached] == ${v}u);
    } else if (reachedCode == UNRESOLVED_DIRECTION ||
        getFlowDirectionCode(flowDirections[flowDirectionsOffset + index]) == UNRESOLVED_DIRECTION ||
        getFlowReceiver(reached, reachedCode) != NO_CELL) {
      // The direction is unknown, or doubling collapsed a receiver cycle to a self-pointer:
      // a non-stream fixpoint with a real receiver is not a completed terminal path.
      drainage = ${N}u;
    }
  }
  ${i.status?.converged?`if (drainage == ${N}u) { atomicStore(&converged[convergedOffset], 0u); }`:``}
  ${f?`var result = getQuietNaN();
  if (drainage < ${N}u) {
    let cellElevation = elevation[elevationOffset + index];
    let drainageElevation = elevation[elevationOffset + drainage];
    if (isFiniteValue(cellElevation) && isFiniteValue(drainageElevation)) {
      result = cellElevation - drainageElevation;
    }
  }
  heightOut[heightOutOffset + index] = result;`:``}
  ${i.drainageCells?`drainageOut[drainageOutOffset + index] = drainage;`:``}`})),c}};export{F as t};