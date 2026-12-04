import{r as e,t}from"./urban-landscape-recipe-validation-CPDAYeMt.js";import{a as n,p as r,u as i}from"./recipe-utils-DY_eMIKQ.js";import{p as a,r as o}from"./wgsl-common-BKrfDSni.js";import{D as s,N as c,_ as l,j as u,v as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,i as p,t as m}from"./sorted-segment-sums-CXGMYNg_.js";import{a as h,r as g}from"./analysis-validation-error-CvcPbFHS.js";import{d as _}from"./construction-snapshot-DoJVhTks.js";import{t as v}from"./gpu-coo-to-csr-BKYZqoNQ.js";import{t as y}from"./gpu-sort-DJW-ayr2.js";import{t as b}from"./masked-weak-components-ByeQee3s.js";import{o as x}from"./wgsl-kernel-nodes-fscJqtt3.js";var S=`
const STATE_ACTIVE: u32 = 0u;
const STATE_ITERATIONS: u32 = 1u;
const STATE_REACHABLE: u32 = 2u;
const STATE_INVALID: u32 = 3u;
const STATE_RESIDUAL_DOT_PRECONDITIONED: u32 = 4u;
const STATE_ALPHA: u32 = 5u;
const STATE_BETA: u32 = 6u;
const STATE_RESIDUAL_DOT_RESIDUAL: u32 = 7u;
const STATE_BREAKDOWN: u32 = 8u;
const STATE_COMPONENTS: u32 = 9u;
const STATE_CONVERGED: u32 = 10u;
`,C=`
fn readStateFloat(word: u32) -> f32 { return bitcast<f32>(state[stateOffset + word]); }
`,w=`
fn writeStateFloat(word: u32, value: f32) { state[stateOffset + word] = bitcast<u32>(value); }
`;function T(e,t){let{id:r,operation:i,edges:o,conductances:s,vertexCount:c,connectivityIterations:l}=t,u=o.length*2,d=_(e,`${r}-state`,`uint32`,16),p=_(e,`${r}-keys`,`uint32`,u),m=_(e,`${r}-half-edges`,`uint32`,u),g=_(e,`${r}-sorted-keys`,`uint32`,u),x=_(e,`${r}-sorted-half-edges`,`uint32`,u),C=_(e,`${r}-entry-columns`,`uint32`,u),w=_(e,`${r}-entry-conductances`,`float32`,u),T=_(e,`${r}-row-offsets`,`uint32`,c+1),E=_(e,`${r}-csr-columns`,`uint32`,u),D=_(e,`${r}-csr-conductances`,`float32`,u),O=_(e,`${r}-component-neighbors`,`uint32`,u),k=_(e,`${r}-labels`,`uint32`,c),A=_(e,`${r}-components-converged`,`uint32`,1),j=_(e,`${r}-inverse-diagonal`,`float32`,c);return e.add(n(e,{id:`${r}-reset`,operation:i,invocationCount:1,bindings:[{name:`state`,view:d,type:`u32`,access:`read_write`}],body:`for (var word = 0u; word < 16u; word++) { state[stateOffset + word] = 0u; }`})),e.add(n(e,{id:`${r}-expand`,operation:i,invocationCount:u,declarations:`override VERTEX_COUNT: u32;
${a}${S}`,constants:{VERTEX_COUNT:c},bindings:[{name:`edges`,view:o,type:`u32`,access:`read`},{name:`conductances`,view:s,type:`f32`,access:`read`},{name:`keys`,view:p,type:`u32`,access:`read_write`},{name:`halfEdges`,view:m,type:`u32`,access:`read_write`},{name:`state`,view:d,type:`atomic<u32>`,access:`read_write`}],body:`let edge = index >> 1u;
  let side = index & 1u;
  let first = edges[edgesOffset + edge * 2u];
  let second = edges[edgesOffset + edge * 2u + 1u];
  let conductance = conductances[conductancesOffset + edge];
  let valid = first < VERTEX_COUNT && second < VERTEX_COUNT && isFiniteValue(conductance) && conductance >= 0.0;
  if (!valid && side == 0u) { atomicAdd(&state[stateOffset + STATE_INVALID], 1u); }
  // Invalid half-edges sort after every vertex row, beyond rowOffsets[VERTEX_COUNT].
  keys[keysOffset + index] = select(VERTEX_COUNT, select(first, second, side == 1u), valid);
  halfEdges[halfEdgesOffset + index] = index;`})),h(e,new y({id:`${r}-sort`,keys:p,values:m,outputKeys:g,outputValues:x,keyBits:f(c)}).getCommandNodes(e)),e.add(n(e,{id:`${r}-gather`,operation:i,invocationCount:u,declarations:`override VERTEX_COUNT: u32;`,constants:{VERTEX_COUNT:c},bindings:[{name:`sortedKeys`,view:g,type:`u32`,access:`read`},{name:`sortedHalfEdges`,view:x,type:`u32`,access:`read`},{name:`edges`,view:o,type:`u32`,access:`read`},{name:`conductances`,view:s,type:`f32`,access:`read`},{name:`entryColumns`,view:C,type:`u32`,access:`read_write`},{name:`entryConductances`,view:w,type:`f32`,access:`read_write`}],body:`let halfEdge = sortedHalfEdges[sortedHalfEdgesOffset + index];
  let edge = halfEdge >> 1u;
  let side = halfEdge & 1u;
  let first = edges[edgesOffset + edge * 2u];
  let second = edges[edgesOffset + edge * 2u + 1u];
  let conductance = conductances[conductancesOffset + edge];
  // Self edges and barriers contribute nothing; column 0 keeps every read in range.
  let usable = sortedKeys[sortedKeysOffset + index] < VERTEX_COUNT && first != second && conductance > 0.0;
  entryColumns[entryColumnsOffset + index] = select(0u, select(second, first, side == 1u), usable);
  entryConductances[entryConductancesOffset + index] = select(0.0, conductance, usable);`})),h(e,new v({id:`${r}-csr`,rowIndices:g,columnIndices:C,values:w,rows:c,rowOffsets:T,outputColumnIndices:E,outputValues:D}).getCommandNodes(e)),e.add(n(e,{id:`${r}-diagonal`,operation:i,invocationCount:c,declarations:a,bindings:[{name:`rowOffsets`,view:T,type:`u32`,access:`read`},{name:`csrColumns`,view:E,type:`u32`,access:`read`},{name:`csrConductances`,view:D,type:`f32`,access:`read`},{name:`inverseDiagonal`,view:j,type:`f32`,access:`read_write`},{name:`componentNeighbors`,view:O,type:`u32`,access:`read_write`}],body:`let first = rowOffsets[rowOffsetsOffset + index];
  let last = rowOffsets[rowOffsetsOffset + index + 1u];
  var degree = 0.0;
  for (var slot = first; slot < last; slot++) {
    let conductance = csrConductances[csrConductancesOffset + slot];
    degree += conductance;
    componentNeighbors[componentNeighborsOffset + slot] = select(0xffffffffu, csrColumns[csrColumnsOffset + slot], conductance > 0.0);
  }
  let inverse = 1.0 / degree;
  inverseDiagonal[inverseDiagonalOffset + index] = select(0.0, inverse, degree > 0.0 && isFiniteValue(inverse));`})),h(e,b(e,{id:`${r}-components`,operation:i,nodeCount:c,offsets:T,neighbors:O,labels:k,converged:A,iterations:l})),{rowOffsets:T,csrColumns:E,csrConductances:D,inverseDiagonal:j,labels:k,componentsConverged:A,state:d}}function E(e,t){let{id:r,operation:i,system:o,vertexCount:s,source:c,sink:l,maximumIterations:u,tolerance:d}=t,{rowOffsets:f,csrColumns:h,csrConductances:g,inverseDiagonal:v,labels:y,componentsConverged:b}=o,{state:T}=o,E=Math.ceil(s/256),D=_(e,`${r}-solution`,`float32`,s),O=_(e,`${r}-residual`,`float32`,s),k=_(e,`${r}-search`,`float32`,s),A=_(e,`${r}-product`,`float32`,s),j=_(e,`${r}-partials`,`float32`,3*E),M=x(e,{id:`${r}-dispatch`,operation:i,shapes:[[s,256]]}),N=S,P=m,F=p(`sum`),I={PARTIAL_COUNT:E};e.add(n(e,{id:`${r}-initialize`,operation:i,invocationCount:s,declarations:`override SOURCE_VERTEX: u32;`,constants:{SOURCE_VERTEX:c},bindings:[{name:`inverseDiagonal`,view:v,type:`f32`,access:`read`},{name:`solution`,view:D,type:`f32`,access:`read_write`},{name:`residual`,view:O,type:`f32`,access:`read_write`},{name:`search`,view:k,type:`f32`,access:`read_write`}],body:`let injected = select(0.0, 1.0, index == SOURCE_VERTEX);
  solution[solutionOffset + index] = 0.0;
  residual[residualOffset + index] = injected;
  search[searchOffset + index] = injected * inverseDiagonal[inverseDiagonalOffset + index];`})),e.add(n(e,{id:`${r}-start`,operation:i,invocationCount:1,declarations:`override SOURCE_VERTEX: u32;
override SINK_VERTEX: u32;
${N}${w}`,constants:{SOURCE_VERTEX:c,SINK_VERTEX:l},bindings:[{name:`labels`,view:y,type:`u32`,access:`read`},{name:`componentsConverged`,view:b,type:`u32`,access:`read`},{name:`inverseDiagonal`,view:v,type:`f32`,access:`read`},{name:`state`,view:T,type:`u32`,access:`read_write`},M.binding],body:`let invalid = state[stateOffset + STATE_INVALID];
  let componentsKnown = componentsConverged[componentsConvergedOffset] != 0u;
  let sameComponent = labels[labelsOffset + SOURCE_VERTEX] == labels[labelsOffset + SINK_VERTEX];
  var reachable = select(select(2u, 0u, componentsKnown), 1u, sameComponent);
  if (invalid != 0u) { reachable = 0u; }
  // r0 . z0 for r0 = e_source.
  let preconditioned = inverseDiagonal[inverseDiagonalOffset + SOURCE_VERTEX];
  state[stateOffset + STATE_REACHABLE] = reachable;
  state[stateOffset + STATE_COMPONENTS] = u32(componentsKnown);
  state[stateOffset + STATE_ITERATIONS] = 0u;
  writeStateFloat(STATE_RESIDUAL_DOT_PRECONDITIONED, preconditioned);
  writeStateFloat(STATE_RESIDUAL_DOT_RESIDUAL, 1.0);
  if (reachable != 0u && preconditioned > 0.0) {
    state[stateOffset + STATE_ACTIVE] = 1u;
    ${M.armWGSL}
  } else {
    state[stateOffset + STATE_ACTIVE] = 0u;
    ${M.disarmWGSL}
  }`}));let L=(d/2)**2;for(let t=0;t<u;t++){let o=`${r}-curvature-${t}`,c=`${r}-update-${t}`,p=`${r}-search-${t}`,m=e=>{let{condition:t,extraResources:n}=M.getGate(0);return{condition:{...t,id:`${e}-gate`},extraResources:n}};e.add(n(e,{id:o,operation:i,invocationCount:s,workgroupSize:256,guardIndex:!1,...m(o),declarations:`override SINK_VERTEX: u32;
override PARTIAL_COUNT: u32;
${P}`,constants:{SINK_VERTEX:l,...I},bindings:[{name:`rowOffsets`,view:f,type:`u32`,access:`read`},{name:`csrColumns`,view:h,type:`u32`,access:`read`},{name:`csrConductances`,view:g,type:`f32`,access:`read`},{name:`search`,view:k,type:`f32`,access:`read`},{name:`product`,view:A,type:`f32`,access:`read_write`},{name:`partials`,view:j,type:`f32`,access:`read_write`}],body:`var partialSum = 0.0;
  if (index < INVOCATION_COUNT) {
    let first = rowOffsets[rowOffsetsOffset + index];
    let last = rowOffsets[rowOffsetsOffset + index + 1u];
    let center = search[searchOffset + index];
    var flow = 0.0;
    for (var slot = first; slot < last; slot++) {
      let column = csrColumns[csrColumnsOffset + slot];
      flow += csrConductances[csrConductancesOffset + slot] * (center - search[searchOffset + column]);
    }
    // Grounded sink: its row and column leave the system; search[sink] stays 0.
    flow = select(flow, 0.0, index == SINK_VERTEX);
    product[productOffset + index] = flow;
    partialSum = center * flow;
  }
  ${F}
  if (localInvocationIndex == 0u && workgroupIndex < PARTIAL_COUNT) {
    partials[partialsOffset + workgroupIndex] = partialSums[0];
  }`})),e.add(n(e,{id:`${r}-alpha-${t}`,operation:i,invocationCount:256,workgroupSize:256,guardIndex:!1,declarations:`override PARTIAL_COUNT: u32;
${P}${a}${N}${C}${w}`,constants:I,bindings:[{name:`partials`,view:j,type:`f32`,access:`read`},{name:`state`,view:T,type:`u32`,access:`read_write`},M.binding],body:`var partialSum = 0.0;
  for (var partial = localInvocationIndex; partial < PARTIAL_COUNT; partial += 256u) {
    partialSum += partials[partialsOffset + partial];
  }
  ${F}
  if (localInvocationIndex == 0u && state[stateOffset + STATE_ACTIVE] != 0u) {
    let curvature = partialSums[0];
    if (!(curvature > 0.0) || !isFiniteValue(curvature)) {
      state[stateOffset + STATE_ACTIVE] = 0u;
      state[stateOffset + STATE_BREAKDOWN] = 1u;
      ${M.disarmWGSL}
    } else {
      writeStateFloat(STATE_ALPHA, readStateFloat(STATE_RESIDUAL_DOT_PRECONDITIONED) / curvature);
    }
  }`})),e.add(n(e,{id:c,operation:i,invocationCount:s,workgroupSize:256,guardIndex:!1,...m(c),declarations:`override PARTIAL_COUNT: u32;
${P}${N}`,constants:I,bindings:[{name:`search`,view:k,type:`f32`,access:`read`},{name:`product`,view:A,type:`f32`,access:`read`},{name:`inverseDiagonal`,view:v,type:`f32`,access:`read`},{name:`state`,view:T,type:`u32`,access:`read`},{name:`solution`,view:D,type:`f32`,access:`read_write`},{name:`residual`,view:O,type:`f32`,access:`read_write`},{name:`partials`,view:j,type:`f32`,access:`read_write`}],body:`let alpha = bitcast<f32>(state[stateOffset + STATE_ALPHA]);
  var preconditioned = 0.0;
  var squared = 0.0;
  var signedResidual = 0.0;
  if (index < INVOCATION_COUNT) {
    solution[solutionOffset + index] = solution[solutionOffset + index] + alpha * search[searchOffset + index];
    let nextResidual = residual[residualOffset + index] - alpha * product[productOffset + index];
    residual[residualOffset + index] = nextResidual;
    squared = nextResidual * nextResidual;
    signedResidual = nextResidual;
    preconditioned = squared * inverseDiagonal[inverseDiagonalOffset + index];
  }
  var partialSum = preconditioned;
  ${F}
  let preconditionedTotal = partialSums[0];
  // Every lane has read the first total before the second tree rewrites partialSums.
  workgroupBarrier();
  partialSum = squared;
  ${F}
  let squaredTotal = partialSums[0];
  workgroupBarrier();
  // The sink row is not iterated, so its true residual is minus the signed sum of the others.
  partialSum = signedResidual;
  ${F}
  if (localInvocationIndex == 0u && workgroupIndex < PARTIAL_COUNT) {
    partials[partialsOffset + workgroupIndex] = preconditionedTotal;
    partials[partialsOffset + PARTIAL_COUNT + workgroupIndex] = squaredTotal;
    partials[partialsOffset + 2u * PARTIAL_COUNT + workgroupIndex] = partialSums[0];
  }`})),e.add(n(e,{id:`${r}-beta-${t}`,operation:i,invocationCount:256,workgroupSize:256,guardIndex:!1,declarations:`override PARTIAL_COUNT: u32;
override MAXIMUM_ITERATIONS: u32;
override STOP_RESIDUAL_SQUARED: f32;
override TOLERANCE: f32;
${P}${a}${N}${C}${w}`,constants:{...I,MAXIMUM_ITERATIONS:u,STOP_RESIDUAL_SQUARED:L,TOLERANCE:d},bindings:[{name:`partials`,view:j,type:`f32`,access:`read`},{name:`state`,view:T,type:`u32`,access:`read_write`},M.binding],body:`var partialSum = 0.0;
  for (var partial = localInvocationIndex; partial < PARTIAL_COUNT; partial += 256u) {
    partialSum += partials[partialsOffset + partial];
  }
  ${F}
  let preconditionedTotal = partialSums[0];
  workgroupBarrier();
  partialSum = 0.0;
  for (var partial = localInvocationIndex; partial < PARTIAL_COUNT; partial += 256u) {
    partialSum += partials[partialsOffset + PARTIAL_COUNT + partial];
  }
  ${F}
  let squaredTotal = partialSums[0];
  workgroupBarrier();
  partialSum = 0.0;
  for (var partial = localInvocationIndex; partial < PARTIAL_COUNT; partial += 256u) {
    partialSum += partials[partialsOffset + 2u * PARTIAL_COUNT + partial];
  }
  ${F}
  if (localInvocationIndex == 0u && state[stateOffset + STATE_ACTIVE] != 0u) {
    let residualSum = partialSums[0];
    let iterations = state[stateOffset + STATE_ITERATIONS] + 1u;
    let beta = preconditionedTotal / readStateFloat(STATE_RESIDUAL_DOT_PRECONDITIONED);
    state[stateOffset + STATE_ITERATIONS] = iterations;
    writeStateFloat(STATE_BETA, beta);
    writeStateFloat(STATE_RESIDUAL_DOT_PRECONDITIONED, preconditionedTotal);
    writeStateFloat(STATE_RESIDUAL_DOT_RESIDUAL, squaredTotal);
    let converged = squaredTotal <= STOP_RESIDUAL_SQUARED && abs(residualSum) <= TOLERANCE / 2.0;
    // An exactly zero residual divides 0 by 0 but has converged, so it is not a breakdown.
    let failed = !converged && !isFiniteValue(beta);
    if (converged || iterations >= MAXIMUM_ITERATIONS || failed) {
      state[stateOffset + STATE_ACTIVE] = 0u;
      state[stateOffset + STATE_BREAKDOWN] = u32(failed);
      ${M.disarmWGSL}
    }
  }`})),e.add(n(e,{id:p,operation:i,invocationCount:s,workgroupSize:256,...m(p),declarations:N,bindings:[{name:`residual`,view:O,type:`f32`,access:`read`},{name:`inverseDiagonal`,view:v,type:`f32`,access:`read`},{name:`state`,view:T,type:`u32`,access:`read`},{name:`search`,view:k,type:`f32`,access:`read_write`}],body:`let beta = bitcast<f32>(state[stateOffset + STATE_BETA]);
  search[searchOffset + index] = residual[residualOffset + index] * inverseDiagonal[inverseDiagonalOffset + index] + beta * search[searchOffset + index];`}))}return{solution:D,partials:j,partialCount:E}}var D=1048576,O=2097152,k=D,A=O,j=4096,M=1024,N=j,P=M,F=`addSparseResistanceConnectivityRecipe`,I=5,L=2;function R(e,t){return 64+I*e+L*t}function z(f,h){let _=h.id??`sparse-resistance-connectivity`;u(h.edges,[`uint32x2`],_+` edges`),u(h.conductances,[`float32`],_+` conductances`);let{edges:v,conductances:y,vertexCount:b,source:x,sink:C}=h,w=v.length,D=h.maximumIterations??1024,O=h.tolerance??1e-4,j=h.connectivityIterations??128;if(!Number.isSafeInteger(b)||b<2||b>k)throw Error(`${_} vertexCount must be an integer in [2, ${k}]`);if(w<1||w>A)throw Error(`${_} edges must have between 1 and ${A} rows`);l(_,`source`,x,0,b-1),l(_,`sink`,C,0,b-1),g(_,x!==C,`source and sink must be different vertices`),c(_,`conductances`,y,w),l(_,`maximumIterations`,D,1,N),l(_,`connectivityIterations`,j,1,P),g(_,Number.isFinite(O)&&O>0,`tolerance must be a positive finite number`);let M=R(D,j);d(_,M);let I=e(_,{output:h.output},[`potentials`,`currents`,`vertexCurrents`,`diagnostics`,`status`]);s(_,f,[h.edges,h.conductances]),t(f,[[`${_}-potentials`,`float32`,b,I?.potentials],[`${_}-currents`,`float32`,w,I?.currents],[`${_}-vertex-currents`,`float32`,b,I?.vertexCurrents],[`${_}-status`,`uint32x4`,1,I?.status],[`${_}-diagnostics`,`float32x4`,1,I?.diagnostics]]);let L=i(f,`${_}-potentials`,`float32`,b,I?.potentials),z=i(f,`${_}-currents`,`float32`,w,I?.currents),B=i(f,`${_}-vertex-currents`,`float32`,b,I?.vertexCurrents),V=i(f,`${_}-status`,`uint32x4`,1,I?.status),H=i(f,`${_}-diagnostics`,`float32x4`,1,I?.diagnostics);r(f,_,[v,y],[L,z,B,H,V]);let U=T(f,{id:_,operation:F,edges:v,conductances:y,vertexCount:b,connectivityIterations:j}),{solution:W,partials:G,partialCount:K}=E(f,{id:_,operation:F,system:U,vertexCount:b,source:x,sink:C,maximumIterations:D,tolerance:O}),{rowOffsets:q,csrColumns:J,csrConductances:Y,labels:ee,state:X}=U,Z=S,Q=p(`sum`),$=p(`max`);return f.add(n(f,{id:`${_}-true-residual`,operation:F,invocationCount:b,workgroupSize:256,guardIndex:!1,declarations:`override SOURCE_VERTEX: u32;
override SINK_VERTEX: u32;
override PARTIAL_COUNT: u32;
${m}${a}`,constants:{SOURCE_VERTEX:x,SINK_VERTEX:C,PARTIAL_COUNT:K},bindings:[{name:`rowOffsets`,view:q,type:`u32`,access:`read`},{name:`csrColumns`,view:J,type:`u32`,access:`read`},{name:`csrConductances`,view:Y,type:`f32`,access:`read`},{name:`solution`,view:W,type:`f32`,access:`read`},{name:`partials`,view:G,type:`f32`,access:`read_write`}],body:`var residualMaximum = 0.0;
  var energy = 0.0;
  if (index < INVOCATION_COUNT) {
    let first = rowOffsets[rowOffsetsOffset + index];
    let last = rowOffsets[rowOffsetsOffset + index + 1u];
    let center = solution[solutionOffset + index];
    var flow = 0.0;
    for (var slot = first; slot < last; slot++) {
      let difference = center - solution[solutionOffset + csrColumns[csrColumnsOffset + slot]];
      let current = csrConductances[csrConductancesOffset + slot] * difference;
      flow += current;
      // Every edge is visited from both ends.
      energy += 0.5 * current * difference;
    }
    let expected = select(0.0, 1.0, index == SOURCE_VERTEX) - select(0.0, 1.0, index == SINK_VERTEX);
    let balance = abs(flow - expected);
    // Every vertex counts, including floating ones: their exact residual is 0 unless they hold the source.
    residualMaximum = select(3.0e38, balance, isFiniteValue(balance));
  }
  var partialSum = residualMaximum;
  ${$}
  let maximumTotal = partialSums[0];
  workgroupBarrier();
  partialSum = energy;
  ${Q}
  if (localInvocationIndex == 0u && workgroupIndex < PARTIAL_COUNT) {
    partials[partialsOffset + workgroupIndex] = maximumTotal;
    partials[partialsOffset + PARTIAL_COUNT + workgroupIndex] = partialSums[0];
  }`})),f.add(n(f,{id:`${_}-finish`,operation:F,invocationCount:256,workgroupSize:256,guardIndex:!1,declarations:`override PARTIAL_COUNT: u32;
override SOURCE_VERTEX: u32;
override TOLERANCE: f32;
override VERTEX_COUNT: u32;
${m}${a}${o}${Z}`,constants:{PARTIAL_COUNT:K,SOURCE_VERTEX:x,TOLERANCE:O,VERTEX_COUNT:b},bindings:[{name:`partials`,view:G,type:`f32`,access:`read`},{name:`solution`,view:W,type:`f32`,access:`read`},{name:`state`,view:X,type:`u32`,access:`read_write`},{name:`status`,view:V,type:`u32`,access:`read_write`},{name:`diagnostics`,view:H,type:`f32`,access:`read_write`}],body:`var partialSum = 0.0;
  for (var partial = localInvocationIndex; partial < PARTIAL_COUNT; partial += 256u) {
    partialSum = max(partialSum, partials[partialsOffset + partial]);
  }
  ${$}
  let maximumResidual = partialSums[0];
  workgroupBarrier();
  partialSum = 0.0;
  for (var partial = localInvocationIndex; partial < PARTIAL_COUNT; partial += 256u) {
    partialSum += partials[partialsOffset + PARTIAL_COUNT + partial];
  }
  ${Q}
  if (localInvocationIndex == 0u) {
    let energyTotal = partialSums[0];
    let reachable = state[stateOffset + STATE_REACHABLE];
    let invalid = state[stateOffset + STATE_INVALID];
    let solved = invalid == 0u && reachable != 0u;
    let resistance = solution[solutionOffset + SOURCE_VERTEX];
    // A maximum residual below 1 / n bounds the summed residual below 1, which proves the source
    // reaches the sink even when the component labels are undetermined (reachable == 2).
    let certified = reachable == 1u || maximumResidual * f32(VERTEX_COUNT) < 1.0;
    let converged = solved && certified && maximumResidual <= TOLERANCE && isFiniteValue(resistance) && isFiniteValue(energyTotal);
    state[stateOffset + STATE_CONVERGED] = u32(converged);
    status[statusOffset + 0u] = u32(converged);
    status[statusOffset + 1u] = state[stateOffset + STATE_ITERATIONS];
    status[statusOffset + 2u] = reachable;
    status[statusOffset + 3u] = invalid;
    let missing = getNaN();
    diagnostics[diagnosticsOffset + 0u] = select(missing, resistance, converged);
    diagnostics[diagnosticsOffset + 1u] = select(missing, maximumResidual, solved);
    diagnostics[diagnosticsOffset + 2u] = select(missing, energyTotal, solved);
    diagnostics[diagnosticsOffset + 3u] = sqrt(bitcast<f32>(state[stateOffset + STATE_RESIDUAL_DOT_RESIDUAL]));
  }`})),f.add(n(f,{id:`${_}-vertex-outputs`,operation:F,invocationCount:b,declarations:`override SINK_VERTEX: u32;
${o}${Z}`,constants:{SINK_VERTEX:C},bindings:[{name:`rowOffsets`,view:q,type:`u32`,access:`read`},{name:`csrColumns`,view:J,type:`u32`,access:`read`},{name:`csrConductances`,view:Y,type:`f32`,access:`read`},{name:`solution`,view:W,type:`f32`,access:`read`},{name:`labels`,view:ee,type:`u32`,access:`read`},{name:`state`,view:X,type:`u32`,access:`read`},{name:`potentials`,view:L,type:`f32`,access:`read_write`},{name:`vertexCurrents`,view:B,type:`f32`,access:`read_write`}],body:`let first = rowOffsets[rowOffsetsOffset + index];
  let last = rowOffsets[rowOffsetsOffset + index + 1u];
  let center = solution[solutionOffset + index];
  var inflow = 0.0;
  var outflow = 0.0;
  for (var slot = first; slot < last; slot++) {
    let current = csrConductances[csrConductancesOffset + slot] * (center - solution[solutionOffset + csrColumns[csrColumnsOffset + slot]]);
    outflow += max(current, 0.0);
    inflow += max(-current, 0.0);
  }
  let componentsKnown = state[stateOffset + STATE_COMPONENTS] != 0u;
  let connected = !componentsKnown || labels[labelsOffset + index] == labels[labelsOffset + SINK_VERTEX];
  let solved = state[stateOffset + STATE_REACHABLE] != 0u && state[stateOffset + STATE_INVALID] == 0u;
  let converged = state[stateOffset + STATE_CONVERGED] != 0u;
  potentials[potentialsOffset + index] = select(getNaN(), center, solved && connected);
  vertexCurrents[vertexCurrentsOffset + index] = select(getNaN(), max(inflow, outflow), converged && connected);`})),f.add(n(f,{id:`${_}-edge-currents`,operation:F,invocationCount:w,declarations:`${o}
fn readEdges(row: u32) -> vec2<u32> {
  return vec2<u32>(edges[edgesOffset + row * 2u + 0u], edges[edgesOffset + row * 2u + 1u]);
}
fn readStatus(row: u32) -> vec4<u32> {
  return vec4<u32>(
    status[statusOffset + row * 4u + 0u],
    status[statusOffset + row * 4u + 1u],
    status[statusOffset + row * 4u + 2u],
    status[statusOffset + row * 4u + 3u]
  );
}
`,bindings:[{name:`edges`,view:v,type:`u32`,access:`read`},{name:`conductances`,view:y,type:`f32`,access:`read`},{name:`potentials`,view:L,type:`f32`,access:`read`},{name:`status`,view:V,type:`u32`,access:`read`},{name:`output`,view:z,type:`f32`,access:`read_write`}],body:`var current = getNaN();
  let endpoints = readEdges(index);
  if (readStatus(0u).x != 0u) {
    let conductance = conductances[conductancesOffset + index];
    current = 0.0;
    if (conductance > 0.0) {
      current = conductance * (potentials[potentialsOffset + endpoints.x] - potentials[potentialsOffset + endpoints.y]);
    }
  }
  output[outputOffset + index] = current;`})),{outputs:{potentials:L,currents:z,vertexCurrents:B,diagnostics:H},status:V,estimatedCommandNodeCount:M,provenance:{edges:v,conductances:y,source:x,sink:C,injection:1,tolerance:O,maximumIterations:D,connectivityIterations:j,solver:`grounded-jacobi-conjugate-gradient`}}}export{z as a,D as i,O as n,R as o,j as r,M as t};