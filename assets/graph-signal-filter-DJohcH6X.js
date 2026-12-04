import{a as e,c as t,l as n,n as r,r as i,t as a}from"./graph-signal-filter-parameters-Bg-0SNV9.js";import{d as o,n as s}from"./construction-snapshot-DoJVhTks.js";import{a as c,i as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as u,D as d,M as f,N as p,O as m,_ as h,j as g,v as ee,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as v}from"./gpu-adaptive-spmv-CxIjffgn.js";import{t as y}from"./gpu-reduction-3lRYdrui.js";import{n as b,r as x}from"./analysis-validation-error-CvcPbFHS.js";import{d as S,o as C,s as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as T,p as E,r as D}from"./wgsl-common-BKrfDSni.js";import{n as O,t as k}from"./graph-signal-csr-wgsl-DuE5v3VR.js";import{n as A}from"./define-run-CmSjKmXo.js";import{M as j,N as M}from"./pointer-overlay-BrluZLp7.js";import{cd as N}from"./entry-preview-BpX85BBF.js";var P=`
const USABLE: u32 = 0u;
const INPUT_INCOMPLETE: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const CONVERGED: u32 = 3u;
const LAMBDA_BITS: u32 = 4u;
const NUMERICAL_FAILURE: u32 = 5u;
// More than the rounding allowance of 256 positive terms, normalization, and division.
const BOUND_PADDING: f32 = 1.0009765625;
`,F=`
${E}
${O}
const MAXIMUM_SIGNAL_MAGNITUDE: f32 = ${r}.0;
`,te=`
${F}
${k}
const MAXIMUM_RECIPROCAL_COMPARISONS: u32 =
  ${1+Math.ceil(Math.log2(256))}u;

fn hasReciprocal(row: u32, neighbor: u32, weight: f32) -> bool {
  var first = offsets[offsetsOffset + neighbor];
  var last = offsets[offsetsOffset + neighbor + 1u];
  if (!isCSRSpanInRange(first, last)) {
    return false;
  }
  let end = last;
  // A lower-bound search over at most 256 entries needs at most nine comparisons.
  for (var comparison = 0u; comparison < MAXIMUM_RECIPROCAL_COMPARISONS && first < last; comparison++) {
    let middle = first + (last - first) / 2u;
    if (neighbors[neighborsOffset + middle] < row) {
      first = middle + 1u;
    } else {
      last = middle;
    }
  }
  if (first == end) { return false; }
  return neighbors[neighborsOffset + first] == row &&
    bitcast<u32>(weights[weightsOffset + first]) == bitcast<u32>(weight);
}
`;function ne(e,t,n){return`
  let value = signal[signalOffset + index];
  let first = offsets[offsetsOffset + index];
  let last = offsets[offsetsOffset + index + 1u];
  var valid = isFiniteValue(value) && abs(value) <= MAXIMUM_SIGNAL_MAGNITUDE &&
    isCSRRowAdmitted(index, first, last);
  ${t?`var degree = 0.0; var offDiagonalDegree = 0.0;`:``}
  ${e?`
  if (valid) {
    var previousNeighbor = 0u;
    for (var slot = 0u; slot < MAXIMUM_ROW_LENGTH && slot < last - first; slot++) {
      let edge = first + slot;
      let neighbor = neighbors[neighborsOffset + edge];
      let weight = weights[weightsOffset + edge];
      if (!isCSREdgeAdmitted(slot, neighbor, previousNeighbor, weight) ||
          !hasReciprocal(index, neighbor, weight)) {
        valid = false;
        break;
      }
      previousNeighbor = neighbor;
      ${t?`degree += weight; if (neighbor != index) { offDiagonalDegree += weight; }`:``}
    }
  }`:``}
  ${t?`var diagonal = 0.0;
  if (offDiagonalDegree > 0.0) { diagonal = offDiagonalDegree / degree; }
  rowData[rowDataOffset + 2u * index] = diagonal;
  rowData[rowDataOffset + 2u * index + 1u] = degree;`:``}
  invalidRows[invalidRowsOffset + index] = u32(!valid);
  ${n?`activeRows[activeRowsOffset + index] = u32(offDiagonalDegree > 0.0);`:``}
`}var re=`
  if (control[controlOffset + USABLE] == 0u) { return; }
  let first = offsets[offsetsOffset + index];
  let last = offsets[offsetsOffset + index + 1u];
  let degree = rowData[rowDataOffset + 2u * index + 1u];
  for (var slot = 0u; slot < MAXIMUM_ROW_LENGTH && slot < last - first; slot++) {
    let edge = first + slot;
    let neighbor = neighbors[neighborsOffset + edge];
    var normalized = 0.0;
    if (neighbor != index) {
      let weight = weights[weightsOffset + edge];
      let neighborDegree = rowData[rowDataOffset + 2u * neighbor + 1u];
      normalized = sqrt(weight / degree) * sqrt(weight / neighborDegree);
    }
    normalizedWeights[normalizedWeightsOffset + edge] = normalized;
  }
`;function ie(e){let n=e.map(({kind:e})=>`${t.indexOf(e)}u`).join(`, `);return`
const FILTER_COUNT: u32 = ${e.length}u;
const FILTER_KINDS = array<u32, FILTER_COUNT>(${n});
const HEAT: u32 = 0u;
const BAND_PASS: u32 = 1u;
`}function ae(t){let n=t.map(({kind:e},t)=>{let n=`parameters[parametersOffset + ${1+2*t}u]`;return e===`bandPass`?`{
    let scale = ${n};
    let longScale = parameters[parametersOffset + ${2+2*t}u];
    if (!validScale(scale) || !validScale(longScale) || longScale <= scale) { return false; }
  }`:`if (!validScale(${n})) { return false; }`});return`
${T}
const MINIMUM_SCALE: f32 = ${e};
const MAXIMUM_SCALE: f32 = 16.0;

fn validScale(scale: f32) -> bool {
  return isFiniteFloat(scale) && scale >= MINIMUM_SCALE && scale <= MAXIMUM_SCALE;
}

fn validParameters() -> bool {
  let tolerance = parameters[parametersOffset];
  if (!isFiniteFloat(tolerance) || tolerance < 0.0 || tolerance > 2.0) { return false; }
  ${n.join(`
  `)}
  return true;
}
`}var oe=`
  let previous = powerVector[powerVectorOffset + index];
  let diagonal = rowData[rowDataOffset + 2u * index];
  let product = diagonal * previous + sparseProduct[sparseProductOffset + index];
  quotients[quotientsOffset + index] = product / previous;
  // Rescale by the last certified bound to preserve magnitude even on a low-spectrum graph.
  // The identity shift and positive floor keep every divisor positive, including isolates.
  let upper = bitcast<f32>(control[controlOffset + LAMBDA_BITS]);
  nextVector[nextVectorOffset + index] = max(
    (previous + product) / (1.0 + upper), 0.0000152587890625
  );
`,se=`
override POLYNOMIAL_DEGREE: u32;
const QUADRATURE_COUNT: u32 = 256u;

fn oneMinusExpNegative(argument: f32) -> f32 {
  if (argument < 0.01) {
    return argument * (1.0 - argument * (0.5 - argument / 6.0));
  }
  return 1.0 - exp(-argument);
}

fn transferForPositiveOrders(kind: u32, scale: f32, longScale: f32, lambda: f32) -> f32 {
  // The constant heat response is added when the bands are initialized.
  if (kind == HEAT) { return -oneMinusExpNegative(scale * lambda); }
  if (kind == BAND_PASS) {
    let difference = (longScale - scale) * lambda;
    return exp(-scale * lambda) * oneMinusExpNegative(difference);
  }
  let argument = scale * lambda;
  if (argument <= 1.0) { return argument; }
  if (argument >= 2.0) { return 2.0 / argument; }
  let fraction = argument - 1.0;
  // Hermite interpolation: endpoint values (1, 1) and slopes (1, -1/2).
  return 1.0 + fraction * (1.0 - fraction) * (1.0 - 0.5 * fraction);
}

fn quadratureCosine(phase: u32) -> f32 {
  // Phase units are pi / (2 * QUADRATURE_COUNT). Fold to [0, pi/2] before converting.
  let period = 4u * QUADRATURE_COUNT;
  let wrapped = phase % period;
  let reflected = min(wrapped, period - wrapped);
  let angleIndex = min(reflected, 2u * QUADRATURE_COUNT - reflected);
  let angle = f32(angleIndex) * (3.141592653589793 / f32(2u * QUADRATURE_COUNT));
  let cosine = clamp(cos(angle), 0.0, 1.0);
  return select(cosine, -cosine, reflected > QUADRATURE_COUNT);
}
`,ce=`
  let band = index / POLYNOMIAL_DEGREE;
  let term = index % POLYNOMIAL_DEGREE + 1u;
  let kind = FILTER_KINDS[band];
  let scale = parameters[parametersOffset + 1u + 2u * band];
  let longScale = parameters[parametersOffset + 2u + 2u * band];
  let upper = bitcast<f32>(control[controlOffset + LAMBDA_BITS]);
  var sum = 0.0;
  for (var sampleIndex = 0u; sampleIndex < QUADRATURE_COUNT; sampleIndex++) {
    let samplePhase = 2u * sampleIndex + 1u;
    let lambda = (0.5 * upper) * (1.0 + quadratureCosine(samplePhase));
    sum += transferForPositiveOrders(kind, scale, longScale, lambda) *
      quadratureCosine(term * samplePhase);
  }
  coefficients[coefficientsOffset + index] = sum * (2.0 / f32(QUADRATURE_COUNT));
`,I=`
  let current = currentBasis[currentBasisOffset + index];
  let diagonal = rowData[rowDataOffset + 2u * index];
  let laplacian = diagonal * current - sparseProduct[sparseProductOffset + index];
  let upper = bitcast<f32>(control[controlOffset + LAMBDA_BITS]);
  let scaled = (2.0 / upper) * laplacian;
`;function le(e){return`
  ${I}
  nextBasis[nextBasisOffset + index] = scaled;
  ${e?`firstResponse[firstResponseOffset + index] = scaled;`:``}
`}var ue=`
  ${I}
  // U_k = (T_k(H - I) - (-1)^k I)f, where H = 2L / upper.
  // U_0 = 0, U_1 = Hf, and U_k = 2((H - I)U_(k-1) + (-1)^(k-1) U_1) - U_(k-2).
  let endpointSign = select(-1.0, 1.0, (TERM & 1u) != 0u);
  let shifted = scaled - current;
  var previous = 0.0;
  if (TERM > 2u) { previous = nextBasis[nextBasisOffset + index]; }
  nextBasis[nextBasisOffset + index] =
    2.0 * (shifted + endpointSign * firstResponse[firstResponseOffset + index]) - previous;
`,de=`
  let vertex = index % VERTEX_COUNT;
  let band = index / VERTEX_COUNT;
  let coefficient = coefficients[coefficientsOffset + band * POLYNOMIAL_DEGREE + TERM - 1u];
  filtered[filteredOffset + index] += coefficient * basis[basisOffset + vertex];
`,fe=`
${D}
${T}
${P}
`,L=`GPUGraphSignalFilter`,R=4096,pe=16,z=256;function B(e){let t=[],n=e;do t.push([n,z]),n=Math.ceil(n/z);while(n>1);return t.push([2,2]),t}function me(e,t,n,r){let i=B(e).length,a=Math.ceil(e/R),o=n>0,s=r>0,c=5+i;if(t===0||!o&&!s)return c;let l=o?1+n*(a+i+2):0,u=s?3+r*(a+2):0;return c+1+l+u}function V(e,t,n,r){let{topology:i,signal:a,parameters:s,filters:c,polynomialDegree:l,maximumIterations:u,output:d}=n,{offsets:f,neighbors:p,weights:m}=i,{filtered:h,validity:g,lambdaUpperBound:ee,status:_}=d,b=p.length,T=b>0,E=T&&u>0,O=T&&l>0,k=r*c.length,A=ie(c),j=E||O?o(e,`${t}-row-data`,`float32x2`,r):void 0,M=o(e,`${t}-invalid-rows`,`uint32`,r),N=E?o(e,`${t}-active-rows`,`uint32`,r):void 0,I=o(e,`${t}-control`,`uint32`,6),z=T?[S(`neighbors`,p),S(`weights`,m)]:[],V=i.status?.complete,U=[w(e,{id:`${t}-validate-vertices`,operation:L,invocationCount:r,bindings:[S(`signal`,a),S(`offsets`,f),...z,...j?[S(`rowData`,j,`read_write`)]:[],S(`invalidRows`,M,`read_write`),...N?[S(`activeRows`,N,`read_write`)]:[]],declarations:T?te:F,constants:{VERTEX_COUNT:r,EDGE_COUNT:b},body:ne(T,!!j,!!N)}),...new y({id:`${t}-reduce-invalid-vertices`,input:M,output:_.invalidCount,operation:`sum`}).getCommandNodes(e)],W=j?[`first`,`second`].map(n=>o(e,`${t}-${n}-vector`,`float32`,r)):void 0,G=W?o(e,`${t}-sparse-product`,`float32`,r):void 0,K=W?o(e,`${t}-normalized-weights`,`float32`,b):void 0,q=b<=pe*r?`scalar-row`:`workgroup-row`,J=W&&G&&K?W.map((e,n)=>new v({id:`${t}-multiply-${n}`,rowOffsets:f,columnIndices:p,values:K,vector:e,output:G,columns:r,strategy:q})):[],Y=J.map(t=>t.getCommandNodes(e)),X=J.map((n,i)=>{let a=n.explain(e),o=Y[i];return x(t,a.strategy===q&&o.length===Math.ceil(r/R),`packed CSR multiply must emit one command per 4096-vertex block`),o.map(n=>{let r=n.workload?.maximumWorkgroupCount??0;return x(t,n.type===`compute`&&!n.condition&&!n.dependsOn?.length&&n.workload?.commandCount===1&&r>=1&&r<=e.device.limits.maxComputeWorkgroupsPerDimension,`packed CSR multiply must use one ungated one-dimensional dispatch per block`),[r*a.workgroupSize,a.workgroupSize]})}),Z=X[0]??[];x(t,X.every(e=>e.length===Z.length&&e.every(([e,t],n)=>e===Z[n][0]&&t===Z[n][1])),`packed CSR multiply must use matching dispatch layouts for both recurrence buffers`);let Q=E?B(r):[],$=W?C(e,{id:`${t}-dispatch`,operation:L,shapes:[[r],[k],...Z,...Q,...O?[[c.length*l]]:[]]}):void 0,he=2+Z.length,ge=he+Q.length;if(U.push(w(e,{id:`${t}-initialize`,operation:L,invocationCount:1,bindings:[S(`invalidCount`,_.invalidCount),S(`parameters`,s),S(`control`,I,`read_write`),...V?[S(`certificate`,V)]:[],...$?[$.binding]:[]],declarations:`${P}${ae(c)}`,body:`
  let inputIncomplete = ${V?`certificate[certificateOffset] != 1u`:`false`};
  let usable = !inputIncomplete && invalidCount[invalidCountOffset] == 0u && validParameters();
  let runPower = usable && ${E};
  control[controlOffset + USABLE] = u32(usable);
  control[controlOffset + INPUT_INCOMPLETE] = u32(inputIncomplete);
  control[controlOffset + ITERATION_COUNT] = 0u;
  control[controlOffset + CONVERGED] = u32(usable && ${!T});
  control[controlOffset + LAMBDA_BITS] = bitcast<u32>(${T?`2.0 * BOUND_PADDING`:`0.0f`});
  control[controlOffset + NUMERICAL_FAILURE] = 0u;
  ${$?`if (runPower) { ${$.armWGSL} } else { ${$.disarmWGSL} }`:``}
`})),K&&j&&U.push(w(e,{id:`${t}-normalize-weights`,operation:L,invocationCount:r,bindings:[S(`control`,I),S(`rowData`,j),S(`offsets`,f),...z,S(`normalizedWeights`,K,`read_write`)],declarations:`${P}
const MAXIMUM_ROW_LENGTH: u32 = 256u;`,body:re})),E&&W&&G&&j&&N&&$){let n=o(e,`${t}-quotients`,`float32`,r),i=o(e,`${t}-quotient-extent`,`float32`,2),a=new y({id:`${t}-reduce-quotient-extent`,input:n,mask:N,output:i,operation:`extent`}).getCommandNodes(e);x(t,a.length===Q.length&&a.every(e=>e.type===`compute`&&!e.condition&&!e.dependsOn?.length),`power quotient reduction must match the packed 256-row hierarchy and scalar finalizer`);let c=Math.ceil(u/2),l=[`even`,`odd`].map(n=>C(e,{id:`${t}-${n}-power-update`,operation:L,shapes:Array.from({length:c},()=>[2,2])}));U.push(w(e,{id:`${t}-seed-power`,operation:L,invocationCount:Math.max(r,c),bindings:[S(`control`,I),S(`powerVector`,W[0],`read_write`),S(`evenUpdates`,l[0].view,`read_write`),S(`oddUpdates`,l[1].view,`read_write`)],declarations:`${P}
override VERTEX_COUNT: u32;
override UPDATE_SLOT_COUNT: u32;`,constants:{VERTEX_COUNT:r,UPDATE_SLOT_COUNT:c},body:`
  if (index < VERTEX_COUNT) {
    powerVector[powerVectorOffset + index] = 1.0;
  }
  if (index < UPDATE_SLOT_COUNT) {
    let evenSlot = evenUpdatesOffset + 3u * index;
    let oddSlot = oddUpdatesOffset + 3u * index;
    evenUpdates[evenSlot] = u32(index == 0u && control[controlOffset + USABLE] != 0u);
    evenUpdates[evenSlot + 1u] = 1u;
    evenUpdates[evenSlot + 2u] = 1u;
    oddUpdates[oddSlot] = 0u;
    oddUpdates[oddSlot + 1u] = 1u;
    oddUpdates[oddSlot + 2u] = 1u;
  }
`}));for(let o=0;o<u;o++){let c=o%2,d=`${t}-power-${o}`,f=l[c].getGate(Math.floor(o/2)),p=o+1<u?l[1-c].view:void 0;U.push(...H(Y[c],d,2,$),w(e,{id:`${d}-quotients`,operation:L,invocationCount:r,bindings:[S(`powerVector`,W[c]),S(`nextVector`,W[1-c],`read_write`),S(`rowData`,j),S(`sparseProduct`,G),S(`quotients`,n,`read_write`),S(`control`,I)],declarations:P,body:oe,...$.getGate(0)}),...H(a,d,he,$),w(e,{id:`${d}-update-bound`,operation:L,invocationCount:1,bindings:[S(`extent`,i),S(`parameters`,s),S(`control`,I,`read_write`),$.binding,...p?[S(`nextUpdates`,p,`read_write`)]:[]],declarations:`${P}
${p?`override NEXT_UPDATE_WORD: u32;`:``}`,constants:p?{NEXT_UPDATE_WORD:3*Math.floor((o+1)/2)}:void 0,body:`
  let lower = extent[extentOffset];
  let upper = extent[extentOffset + 1u];
  let previous = bitcast<f32>(control[controlOffset + LAMBDA_BITS]);
  control[controlOffset + LAMBDA_BITS] = bitcast<u32>(min(previous, upper * BOUND_PADDING));
  control[controlOffset + ITERATION_COUNT] += 1u;
  if (upper - lower <= parameters[parametersOffset]) {
    control[controlOffset + CONVERGED] = 1u;
    ${$.disarmWGSL}
    return;
  }
  ${p?`nextUpdates[nextUpdatesOffset + NEXT_UPDATE_WORD] = 1u;`:``}
`,...f}))}}if(U.push(w(e,{id:`${t}-initialize-bands`,operation:L,invocationCount:k,bindings:[S(`signal`,a),S(`filtered`,h,`read_write`),S(`control`,I)],declarations:`${P}${A}${D}
override VERTEX_COUNT: u32;`,constants:{VERTEX_COUNT:r},body:`
  let band = index / VERTEX_COUNT;
  let vertex = index % VERTEX_COUNT;
  let usable = control[controlOffset + USABLE] != 0u;
  let initial = select(0.0, signal[signalOffset + vertex], FILTER_KINDS[band] == HEAT);
  filtered[filteredOffset + index] = select(getNaN(), initial, usable);
`})),O&&W&&G&&j&&$){let n=o(e,`${t}-coefficients`,`float32`,c.length*l),i=l>1?o(e,`${t}-first-response`,`float32`,r):void 0;U.push(w(e,{id:`${t}-start-polynomial`,operation:L,invocationCount:1,bindings:[S(`control`,I),$.binding],declarations:P,body:`
  let usable = control[controlOffset + USABLE] != 0u;
  if (usable && control[controlOffset + LAMBDA_BITS] != 0u) {
    ${$.armWGSL}
  } else {
    ${$.disarmWGSL}
  }
`}),w(e,{id:`${t}-coefficients`,operation:L,invocationCount:n.length,bindings:[S(`parameters`,s),S(`control`,I),S(`coefficients`,n,`read_write`)],declarations:`${P}${A}${se}`,constants:{POLYNOMIAL_DEGREE:l},body:ce,...$.getGate(ge)}),w(e,{id:`${t}-seed-polynomial`,operation:L,invocationCount:r,bindings:[S(`signal`,a),S(`basis`,W[0],`read_write`)],body:`basis[basisOffset + index] = signal[signalOffset + index];`,...$.getGate(0)}));for(let a=1;a<=l;a++){let o=(a-1)%2,s=`${t}-chebyshev-${a}`,c=W[1-o],u=a===1;U.push(...H(Y[o],s,2,$),w(e,{id:`${s}-basis`,operation:L,invocationCount:r,bindings:[S(`control`,I),S(`rowData`,j),S(`sparseProduct`,G),S(`currentBasis`,W[o]),S(`nextBasis`,c,`read_write`),...i?[S(`firstResponse`,i,u?`read_write`:`read`)]:[]],declarations:`${P}${u?``:`override TERM: u32;`}`,constants:u?void 0:{TERM:a},body:u?le(!!i):ue,...$.getGate(0)}),w(e,{id:`${s}-accumulate`,operation:L,invocationCount:k,bindings:[S(`coefficients`,n),S(`basis`,c),S(`filtered`,h,`read_write`)],declarations:`override TERM: u32; override VERTEX_COUNT: u32; override POLYNOMIAL_DEGREE: u32;`,constants:{TERM:a,VERTEX_COUNT:r,POLYNOMIAL_DEGREE:l},body:de,...$.getGate(1)}))}}return U.push(w(e,{id:`${t}-finalize-bands`,operation:L,invocationCount:k,bindings:[S(`filtered`,h,`read_write`),S(`validity`,g,`read_write`),S(`control`,I,`atomic`)],declarations:fe,body:`
  let usable = atomicLoad(&control[controlOffset + USABLE]) != 0u;
  let finite = isFiniteFloat(filtered[filteredOffset + index]);
  if (!finite) {
    filtered[filteredOffset + index] = getNaN();
    if (usable) { atomicOr(&control[controlOffset + NUMERICAL_FAILURE], 1u); }
  }
  validity[validityOffset + index] = u32(usable && finite);
`}),w(e,{id:`${t}-publish-status`,operation:L,invocationCount:1,bindings:[S(`control`,I),S(`lambdaUpperBound`,ee,`read_write`),S(`iterationCount`,_.iterationCount,`read_write`),S(`converged`,_.converged,`read_write`),S(`iterationLimitReached`,_.iterationLimitReached,`read_write`),S(`complete`,_.complete,`read_write`),S(`approximation`,_.approximation,`read_write`),S(`inputIncomplete`,_.inputIncomplete,`read_write`)],declarations:`${P}${D}`,body:`
  let usable = control[controlOffset + USABLE] != 0u;
  let didConverge = control[controlOffset + CONVERGED] != 0u;
  let bound = bitcast<f32>(control[controlOffset + LAMBDA_BITS]);
  lambdaUpperBound[lambdaUpperBoundOffset] = select(getNaN(), bound, usable);
  iterationCount[iterationCountOffset] = control[controlOffset + ITERATION_COUNT];
  converged[convergedOffset] = u32(didConverge);
  iterationLimitReached[iterationLimitReachedOffset] = u32(usable && !didConverge);
  complete[completeOffset] = u32(usable && control[controlOffset + NUMERICAL_FAILURE] == 0u);
  approximation[approximationOffset] = u32(usable && bound > 0.0);
  inputIncomplete[inputIncompleteOffset] = control[controlOffset + INPUT_INCOMPLETE];
`})),x(t,U.length<=me(r,b,u,l),`packed CSR filter must fit its construction command node estimate`),U}function H(e,t,n,r){return e.map((e,i)=>{x(t,e.type===`compute`,`indirect dispatch requires a compute node`);let{condition:a,extraResources:o}=r.getGate(n+i);return{...e,id:`${t}-${e.id}`,condition:a,resources:[...e.resources??[],...o]}})}var U=[`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`complete`,`approximation`,`inputIncomplete`],W=class{id;vertexCount;estimatedCommandNodeCount;plan;constructor(e){let n=s(e,[`id`,`topology`,`signal`,`filters`,`parameters`,`polynomialDegree`,`maximumIterations`,`output`]),r=n.id??`graph-signal-filter`,o=n.polynomialDegree??48,c=n.maximumIterations??16;h(r,`polynomialDegree`,o,0,128,`GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_POLYNOMIAL_DEGREE`),h(r,`maximumIterations`,c,0,64,`GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ITERATIONS`),x(r,n.topology!=null,`topology must supply packed CSR views`);let u=s(n.topology,[`offsets`,`neighbors`,`weights`,`status`]),d=u.status;d!==void 0&&(x(r,typeof d==`object`&&!!d,`topology.status must supply complete`),f(r,d,[`complete`],e=>`topology.status.${String(e)} is unsupported; supply only complete`));let p={...u,status:d?s(d,[`complete`]):void 0},{signal:g,parameters:v}=n;G(r,`topology.offsets`,p.offsets,`uint32`);let y=p.offsets.length-1;h(r,`topology vertex count`,y,1,i,`GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_VERTEX_COUNT`),G(r,`topology.neighbors`,p.neighbors,`uint32`);let S=p.neighbors.length;m(r,`topology.neighbors length`,S,a,`GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_EDGE_COUNT`),G(r,`topology.weights`,p.weights,`float32`,S),p.status&&G(r,`topology.status.complete`,p.status.complete,`uint32`,1),G(r,`signal`,g,`float32`,y);let C=n.filters;x(r,Array.isArray(C),`filters must be an array`);let w=C.length;h(r,`filters.length`,w,1,8,`GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_FILTER_COUNT`);let T=new Set,E=[];for(let e=0;e<w;e++){let n=C[e];x(r,typeof n==`object`&&!!n,`filters[${e}] must supply name and kind`);let i=s(n,[`name`,`kind`]);x(r,typeof i.name==`string`&&i.name.trim().length>0&&!T.has(i.name),`filters[${e}].name must be a unique nonempty string`),T.add(i.name),b(r,`filters[${e}].kind`,i.kind,t),E.push(i)}G(r,`parameters`,v,`float32`,1+2*w),x(r,n.output!=null,`output must be supplied`);let D=s(n.output,[`filtered`,`validity`,`lambdaUpperBound`,`status`]);x(r,D.status!=null&&typeof D.status==`object`,`output.status must be supplied`),f(r,D.status,U,e=>`output.status.${String(e)} is unsupported`);let O=s(D.status,U),k={...D,status:O};for(let e of U)G(r,`output.status.${e}`,O[e],`uint32`,1);G(r,`output.filtered`,k.filtered,`float32`,y*w),G(r,`output.validity`,k.validity,`uint32`,y*w),G(r,`output.lambdaUpperBound`,k.lambdaUpperBound,`float32`,1);let{inputs:A,outputs:j}=K(p,g,v,k);l(r,j,{strictAlignedBindings:!0}),_(r,j,A),this.estimatedCommandNodeCount=me(y,S,c,o),ee(r,this.estimatedCommandNodeCount),this.id=r,this.vertexCount=y,this.plan={topology:p,signal:g,parameters:v,filters:E,polynomialDegree:o,maximumIterations:c,output:k}}getCommandNodes(e){let{topology:t,signal:n,parameters:r,output:i,filters:a,polynomialDegree:o,maximumIterations:s}=this.plan,{inputs:l,outputs:f}=K(t,n,r,i);d(this.id,e,[...Object.values(l),...Object.values(f)]),c(e,this.id,{...l,"topology.neighbors":t.neighbors.length?t.neighbors:void 0,"topology.weights":t.weights.length?t.weights:void 0,...f});let p=t.weights.length>0&&(s>0||o>0);for(let[n,r]of[[`invalid row scratch`,4*this.vertexCount],[`row data scratch`,p?8*this.vertexCount:0],[`normalized weights scratch`,p?4*t.weights.length:0],[`first basis response scratch`,p&&o>1?4*this.vertexCount:0],[`coefficients scratch`,p?4*o*a.length:0]])r!==0&&(u(e.device,this.id,n,r,`reduce the graph or filter bank`),m(this.id,`${n} byteLength`,r,e.device.limits.maxBufferSize));return V(e,this.id,this.plan,this.vertexCount)}};function G(e,t,n,r,i){g(n,[r],{id:e,contributor:e},t),i!==void 0&&p(e,t,n,i)}function K(e,t,n,r){return{inputs:{"topology.offsets":e.offsets,"topology.neighbors":e.neighbors,"topology.weights":e.weights,"topology.status.complete":e.status?.complete,signal:t,parameters:n},outputs:{"output.filtered":r.filtered,"output.validity":r.validity,"output.lambdaUpperBound":r.lambdaUpperBound,...Object.fromEntries(U.map(e=>[`output.status.${e}`,r.status[e]]))}}}var q=10,J=60,Y=q/2,X=3,Z=33,Q=[-.045,.045],$=A({parameters:N,caption:`Warm and cool colors show the signed band-pass response to a unit pulse.`,createInputs({world:e}){let t=new Float32Array(120),n=new Uint32Array(61),r=[],i=[],a=[];for(let o=0;o<J;o++){let s=o%q,c=Math.floor(o/q),l=s+Number(s>=Y);t[2*o]=e.width*(.1+.8*l/q),t[2*o+1]=.22+.6*c/5;let u=(e,t)=>{r.push(e),i.push(t),e>o&&a.push(o,e)};c>0&&u(o-q,3),s>0&&(s!==Y||c===X)&&u(o-1,2),s<9&&(s!==4||c===X)&&u(o+1,2),c<5&&u(o+q,3),n[o+1]=r.length}return{positions:t,offsets:n,neighbors:Uint32Array.from(r),weights:Float32Array.from(i),edges:Uint32Array.from(a),index:M(t),source:Z,signal:new Float32Array(J)}},build(e,t){let r=e.upload(`positions`,`float32x2`,t.positions),i=e.upload(`edges`,`uint32x2`,t.edges),a=e.allocate(`signal`,`float32`,J),o=e.allocate(`parameters`,`float32`,3),s=e.allocate(`filtered`,`float32`,J);return e.graph.add(new W({topology:{offsets:e.upload(`offsets`,`uint32`,t.offsets).view,neighbors:e.upload(`neighbors`,`uint32`,t.neighbors).view,weights:e.upload(`weights`,`float32`,t.weights).view,status:{complete:e.upload(`topology-complete`,`uint32`,Uint32Array.of(1)).view}},signal:a.view,filters:[{name:`pulse response`,kind:`bandPass`}],parameters:o.view,polynomialDegree:16,maximumIterations:1,output:{filtered:s.view,validity:e.allocate(`validity`,`uint32`,J).view,lambdaUpperBound:e.allocate(`lambda-upper-bound`,`float32`,1).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view,inputIncomplete:e.allocate(`input-incomplete`,`uint32`,1).view}}})),{outputs:{positions:r,edges:i,filtered:s},update({scale:e,longScale:r}){t.signal.fill(0),t.signal[t.source]=1,a.write(t.signal),o.write(n([{kind:`bandPass`,scale:e,longScale:r}]))}}},interaction:{kind:`place`,hint:`move the pulse`,rest:({inputs:e,toUnit:t})=>t([e.positions[66],e.positions[67]]),resolve(e,{inputs:t,values:n}){let r=j(t.index,e.x,e.y,t.source),i=r!==t.source;return t.source=r,{rerun:i,glyphs:[{shape:`crosshair`,at:[t.positions[2*r],t.positions[2*r+1]]}],readout:`signal at vertex ${r+1} · scales ${n.scale.toFixed(2)} / ${n.longScale.toFixed(2)}`}}},draw:({outputs:e})=>[{layer:`segments`,context:!0,nodes:e.positions,edges:e.edges,radius:2},{layer:`segments`,nodes:e.positions,edges:e.edges,values:e.filtered,radius:5,ramp:`diverging`,range:Q},{layer:`dots`,positions:e.positions,values:e.filtered,radius:11,ramp:`diverging`,range:Q}]});export{$ as default};