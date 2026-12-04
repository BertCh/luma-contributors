import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./interpolation-view-validation-C5WhSIZb.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{b as o,s}from"./spatial-context-DmS4L1rK.js";import{C as c,N as l,O as u,_ as d,f,j as p,v as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as g}from"./wgsl-common-BKrfDSni.js";import{o as _,s as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as y}from"./raster-grid-metadata-DO6MhI3g.js";import{c as b,i as x,s as S,t as C}from"./regression-row-tiles-DVPh92kO.js";function w(e,t=new Float32Array(6)){let n=`getGPUSinkhornDivergenceParameterValues`;if(t.length<6)throw Error(`${n} target must hold 6 elements`);let r=[[`cellWidth`,e.cellWidth],[`cellHeight`,e.cellHeight],[`epsilon`,e.epsilon],[`tolerance`,e.tolerance??1e-4],[`epsilonStart`,e.epsilonStart??e.epsilon],[`scalingFactor`,e.scalingFactor??1]];for(let[e,t]of r)if(!(Math.fround(t)>0)||!Number.isFinite(Math.fround(t)))throw Error(`${n} ${e} must be positive and finite`);if(!(Math.fround(r[4][1])>=Math.fround(e.epsilon)))throw Error(`${n} epsilonStart must be at least epsilon`);if(!(Math.fround(r[5][1])<=1))throw Error(`${n} scalingFactor must be in (0, 1]`);return t.set(r.map(([,e])=>e)),t}var T={epsilon:0,done:1,iterationCount:2,converged:3,iterationLimitReached:4,marginalError:5,sourceSelfError:6,targetSelfError:7,valid:8},E=-1e30,D=`fn scaleSinkhornMass(mass: f32, maximum: f32) -> f32 {
  let maximumExponent = (bitcast<u32>(maximum) >> 23u) & 255u;
  let inverseExponent = max(254u - maximumExponent, 1u);
  return mass * bitcast<f32>(inverseExponent << 23u);
}`,O=`const MASKED: f32 = ${E};
const MASKED_LIMIT: f32 = ${E/2};
fn accumulateLogSum(value: f32, maximum: ptr<function, f32>, sum: ptr<function, f32>) {
  if (value <= MASKED_LIMIT) {
    return;
  }
  if (value > *maximum) {
    *sum = *sum * exp(*maximum - value) + 1.0;
    *maximum = value;
  } else {
    *sum += exp(value - *maximum);
  }
}`,k=`GPUSinkhornDivergence`,A=1e3,j=2048,M=10,N=7,P=[`converged`,`iterationLimitReached`,`iterationCount`,`invalidCount`,`approximation`],F=[`sourceLogMass`,`targetLogMass`,`sourcePotential`,`targetPotential`,`epsilon`];function I(t,n,r){return e(t,n===void 0||typeof n==`object`&&!!n,`output.crossPlan must provide five ${r}`),n===void 0?void 0:i(n,F)}function L(e,t,n=`views`){let r=i(t,[`divergence`,`components`,`marginalError`,`status`]);return Object.freeze({...r,status:a(e,r.status??{},P,`output.status`,n)})}function R(e){let t=i(e,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);return{...t,affine:[...t.affine],...t.levelZeroOrigin&&{levelZeroOrigin:[...t.levelZeroOrigin]}}}function z(e,t){return o(e,t,{...s,measure:`area`})}function B(e,t){let n=y(e,t);return u(e,`grid.width and grid.height`,Math.max(t.width,t.height),j),u(e,`cells`,n,C),n}var V=class{id;output;props;spatialContext;maximumIterations;transportRadius;isExactBlur;estimatedCommandNodeCount;constructor(r){let a=i(r,[`id`,`spatialContext`,`grid`,`source`,`target`,`parameters`,`maximumIterations`,`transportRadius`,`output`]),o=I(a.id??`sinkhorn-divergence`,a.output.crossPlan,`packed float32 destinations`);r={...a,grid:R(a.grid),output:Object.freeze({...L(a.id??`sinkhorn-divergence`,a.output),...o!==void 0&&{crossPlan:o}})},this.id=r.id??`sinkhorn-divergence`,this.props=r,this.output=r.output;let{id:s}=this;this.spatialContext=z(s,r.spatialContext);let c=B(s,r.grid),{width:u,height:f}=r.grid;this.maximumIterations=r.maximumIterations??100,d(s,`maximumIterations`,this.maximumIterations,1,A);let h=Math.max(u,f)-1;this.transportRadius=r.transportRadius??Math.max(h,1),d(s,`transportRadius`,this.transportRadius,0,j),this.isExactBlur=this.transportRadius>=h,p(r.source,[`float32`],`${s} source`),p(r.target,[`float32`],`${s} target`),p(r.parameters,[`float32`],`${s} parameters`),e(s,r.source.length===c&&r.target.length===c,`source and target must hold grid.width * grid.height rows`),e(s,r.parameters.length>=6,`parameters must hold 6 float32 values`);let{output:g}=r;p(g.divergence,[`float32`],`${s} output.divergence`),e(s,g.divergence.length===1,`output.divergence must contain exactly one row`),g.components&&(p(g.components,[`float32`],`${s} output.components`),e(s,g.components.length===3,`output.components must contain exactly three rows`)),g.marginalError&&(p(g.marginalError,[`float32`],`${s} output.marginalError`),e(s,g.marginalError.length===1,`output.marginalError must contain exactly one row`));let{crossPlan:_}=g;if(_)for(let e of F){let t=`output.crossPlan.${e}`,n=_[e];p(n,[`float32`],{id:s,contributor:k},t),l(s,t,n,e===`epsilon`?1:c)}for(let[t,n]of Object.entries(g.status??{}))n&&(p(n,[`uint32`],`${s} output.status.${t}`),e(s,n.length===1,`output.status.${t} must contain exactly one row`));let v=this.getOutputViews();n(s,this.getOutputBindings(),[{write:{divergence:g.divergence,components:g.components,marginalError:g.marginalError,epsilon:_?.epsilon}},{write:g.status??{}},..._?[{write:{sourceLogMass:_.sourceLogMass,targetLogMass:_.targetLogMass,sourcePotential:_.sourcePotential,targetPotential:_.targetPotential}}]:[]]),t(s,v,[r.source,r.target,r.parameters]),this.estimatedCommandNodeCount=M+N*this.maximumIterations+Number(_!==void 0),m(s,this.estimatedCommandNodeCount)}getOutputViews(){return Object.values(this.getOutputBindings()).filter(e=>e!==void 0)}getOutputBindings(){let{output:e}=this.props;return{"output.divergence":e.divergence,"output.components":e.components,"output.marginalError":e.marginalError,...Object.fromEntries(F.map(t=>[`output.crossPlan.${t}`,e.crossPlan?.[t]])),...Object.fromEntries(Object.entries(e.status??{}).map(([e,t])=>[`output.status.${e}`,t]))}}getParameterValues(t,n){let r=w(t);return e(this.id,!(r[4]>r[2]&&r[5]===1),`scalingFactor must encode below 1 when epsilonStart exceeds epsilon; received ${t.scalingFactor??1}; write scalingFactor below 1 or epsilonStart equal to epsilon`),n?(e(this.id,n.length>=r.length,`target must hold ${r.length} elements; received ${n.length}`),n.set(r),n):r}getCommandNodes(e){let{id:t,props:n,maximumIterations:i,transportRadius:a}=this,{width:o,height:s}=n.grid,l=o*s;h(e,t,{source:n.source,target:n.target,parameters:n.parameters,...this.getOutputBindings()}),u(t,`cells`,l,f(e.device,16));let d=x(l),[p,m]=S(d,3),y=[[3*l],[3*l],p,m,[l],[l]];for(let[n,r]of Object.entries({state:9,massMaxima:2,masses:4,logSource:l,logTarget:l,potentials:4*l,blurred:3*l,errors:3*l,finalSums:5,massPartials:d.tileCount*4,maximumPartials:d.tileCount*2,errorPartials:d.tileCount*3,finalPartials:d.tileCount*5,iterationDispatch:y.length*3}))c(e.device,t,n,r*Float32Array.BYTES_PER_ELEMENT,`reduce the grid size`);let C={...n.output.status};for(let n of P)C[n]??=r(e,`${t}-status-${n}`,`uint32`,1);let w={...n.output,status:C,marginalError:n.output.marginalError??r(e,`${t}-marginal-error`,`float32`,1)};this.output=w;let E=T,A=(n,i)=>r(e,`${t}-${n}`,`float32`,Math.max(i,1)),j=A(`state`,9),M=A(`mass-maxima`,2),N=A(`masses`,4),F=A(`log-source`,l),I=A(`log-target`,l),L=A(`potentials`,4*l),R=A(`blurred`,3*l),z=A(`errors`,3*l),B=A(`final-sums`,5),V=_(e,{id:`${t}-iteration-dispatch`,operation:k,shapes:y}),H=Object.entries(E).map(([e,t])=>`const S_${e.replace(/[A-Z]/g,e=>`_${e}`).toUpperCase()}: u32 = ${t}u;`).join(`
`),U=`const WIDTH: u32 = ${o}u;
const HEIGHT: u32 = ${s}u;
const N: u32 = ${l}u;
const RADIUS: u32 = ${a}u;`,W=`fn getNaN() -> f32 { var bits = 0x7fc00000u; return bitcast<f32>(bits); }`,G=(e,t)=>({name:e,view:t,type:`f32`,access:`read`}),K=(e,t)=>({name:e,view:t,type:`f32`,access:`read_write`}),q=[];q.push(...b(e,{id:`${t}-mass-maxima`,operation:k,variant:`mass-maxima`,rowCount:l,layout:d,sumCount:0,maximumCount:2,bindings:[G(`sourceMasses`,n.source),G(`targetMasses`,n.target)],declarations:`${g}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  let sourceMass = sourceMasses[sourceMassesOffset + row];
  if (isFiniteValue(sourceMass) && sourceMass > 0.0) { (*terms)[0] = max((*terms)[0], sourceMass); }
  let targetMass = targetMasses[targetMassesOffset + row];
  if (isFiniteValue(targetMass) && targetMass > 0.0) { (*terms)[1] = max((*terms)[1], targetMass); }
}`,partial:A(`maximum-partials`,d.tileCount*2),output:M})),q.push(...b(e,{id:`${t}-masses`,operation:k,variant:`masses`,rowCount:l,layout:d,sumCount:4,bindings:[G(`sourceMasses`,n.source),G(`targetMasses`,n.target),G(`massMaxima`,M)],declarations:`${g}
${D}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  let sourceMass = sourceMasses[sourceMassesOffset + row];
  let sourceMaximum = massMaxima[massMaximaOffset];
  if (isFiniteValue(sourceMass) && sourceMass >= 0.0) {
    (*terms)[0] += scaleSinkhornMass(sourceMass, sourceMaximum);
  } else { (*terms)[2] += 1.0; }
  let targetMass = targetMasses[targetMassesOffset + row];
  let targetMaximum = massMaxima[massMaximaOffset + 1u];
  if (isFiniteValue(targetMass) && targetMass >= 0.0) {
    (*terms)[1] += scaleSinkhornMass(targetMass, targetMaximum);
  } else { (*terms)[3] += 1.0; }
}`,partial:A(`mass-partials`,d.tileCount*4),output:N})),q.push(v(e,{id:`${t}-log-masses`,operation:k,variant:`log-masses`,bindings:[G(`sourceMasses`,n.source),G(`targetMasses`,n.target),G(`masses`,N),G(`massMaxima`,M),K(`logSource`,F),K(`logTarget`,I),K(`potentials`,L)],invocationCount:l,declarations:`${g}
${O}
${D}
const N: u32 = ${l}u;`,body:`let sourceMass = sourceMasses[sourceMassesOffset + index];
  let targetMass = targetMasses[targetMassesOffset + index];
  let sourceTotal = masses[massesOffset];
  let targetTotal = masses[massesOffset + 1u];
  let sourceMaximum = massMaxima[massMaximaOffset];
  let targetMaximum = massMaxima[massMaximaOffset + 1u];
  let sourceValid = isFiniteValue(sourceMass) && sourceMass > 0.0 && sourceTotal > 0.0;
  let targetValid = isFiniteValue(targetMass) && targetMass > 0.0 && targetTotal > 0.0;
  logSource[logSourceOffset + index] = select(MASKED, log(scaleSinkhornMass(sourceMass, sourceMaximum) / sourceTotal), sourceValid);
  logTarget[logTargetOffset + index] = select(MASKED, log(scaleSinkhornMass(targetMass, targetMaximum) / targetTotal), targetValid);
  potentials[potentialsOffset + index] = 0.0;
  potentials[potentialsOffset + N + index] = 0.0;
  potentials[potentialsOffset + 2u * N + index] = 0.0;
  potentials[potentialsOffset + 3u * N + index] = 0.0;`})),q.push(v(e,{id:`${t}-initialize`,operation:k,variant:`initialize`,invocationCount:1,bindings:[G(`params`,n.parameters),G(`masses`,N),K(`state`,j),V.binding],declarations:`${H}\n${g}\n${W}`,body:`let cellWidth = params[paramsOffset];
  let cellHeight = params[paramsOffset + 1u];
  let epsilon = params[paramsOffset + 2u];
  let tolerance = params[paramsOffset + 3u];
  let epsilonStart = params[paramsOffset + 4u];
  let scalingFactor = params[paramsOffset + 5u];
  let valid = masses[massesOffset] > 0.0 && masses[massesOffset + 1u] > 0.0 &&
    cellWidth > 0.0 && cellHeight > 0.0 && epsilon > 0.0 && tolerance > 0.0 &&
    epsilonStart >= epsilon && scalingFactor > 0.0 && scalingFactor <= 1.0 &&
    isFiniteValue(cellWidth) && isFiniteValue(cellHeight) && isFiniteValue(epsilon) &&
    isFiniteValue(tolerance) && isFiniteValue(epsilonStart);
  state[stateOffset + S_EPSILON] = select(1.0, max(epsilon, epsilonStart), valid);
  state[stateOffset + S_DONE] = select(1.0, 0.0, valid);
  state[stateOffset + S_VALID] = select(0.0, 1.0, valid);
  state[stateOffset + S_ITERATION_COUNT] = 0.0;
  state[stateOffset + S_CONVERGED] = 0.0;
  state[stateOffset + S_ITERATION_LIMIT_REACHED] = 0.0;
  state[stateOffset + S_MARGINAL_ERROR] = select(getNaN(), 0.0, valid);
  state[stateOffset + S_SOURCE_SELF_ERROR] = select(getNaN(), 0.0, valid);
  state[stateOffset + S_TARGET_SELF_ERROR] = select(getNaN(), 0.0, valid);
  ${V.disarmWGSL}
  if (valid) {
    ${V.armWGSL}
  }`}));let J=`${U}\n${H}\n${O}`,Y=e=>{let t=e===1?3:1;return{bindings:[G(`potentials`,L),G(`logSource`,F),G(`logTarget`,I),G(`state`,j),G(`params`,n.parameters),K(`blurred`,R)],invocationCount:t*l,body:`let job = index / N;
  let cell = index % N;
  let column = cell % WIDTH;
  let row = cell / WIDTH;
  let epsilon = state[stateOffset + S_EPSILON];
  let cellWidth = params[paramsOffset];
  ${e===1?`let inputBlock = select(select(0u, 2u, job == 1u), 3u, job == 2u);
  let useTarget = job == 2u;`:`let inputBlock = 1u;
  let useTarget = true;`}
  var maximum = MASKED;
  var sum = 0.0;
  let first = column - min(column, RADIUS);
  let last = min(column + RADIUS, WIDTH - 1u);
  for (var other = first; other <= last; other++) {
    let at = row * WIDTH + other;
    let weight = select(logSource[logSourceOffset + at], logTarget[logTargetOffset + at], useTarget);
    if (weight > MASKED_LIMIT) {
      let distance = (f32(other) - f32(column)) * cellWidth;
      accumulateLogSum(potentials[potentialsOffset + inputBlock * N + at] / epsilon + weight - distance * distance / epsilon, &maximum, &sum);
    }
  }
  blurred[blurredOffset + index] = select(MASKED, maximum + log(sum), sum > 0.0);`}},X=e=>{let t=e===1?3:1;return{bindings:[G(`blurred`,R),K(`potentials`,L),...e===1?[G(`logSource`,F),G(`logTarget`,I)]:[],G(`state`,j),G(`params`,n.parameters),...e===1?[K(`errors`,z)]:[]],invocationCount:t*l,body:`let job = index / N;
  let cell = index % N;
  let column = cell % WIDTH;
  let row = cell / WIDTH;
  let epsilon = state[stateOffset + S_EPSILON];
  let cellHeight = params[paramsOffset + 1u];
  var maximum = MASKED;
  var sum = 0.0;
  let first = row - min(row, RADIUS);
  let last = min(row + RADIUS, HEIGHT - 1u);
  for (var other = first; other <= last; other++) {
    let distance = (f32(other) - f32(row)) * cellHeight;
    accumulateLogSum(blurred[blurredOffset + job * N + other * WIDTH + column] - distance * distance / epsilon, &maximum, &sum);
  }
  let updated = select(UNREACHABLE, -epsilon * (maximum + log(sum)), sum > 0.0);
  ${e===1?`let outputBlock = select(select(1u, 2u, job == 1u), 3u, job == 2u);
  let slot = potentialsOffset + outputBlock * N + cell;
  let previous = potentials[slot];
  // Each residual is mass * |exp((old - T(old)) / epsilon) - 1|. The symmetric
  // self plans have equal row and column residuals, measured before damping.
  let massLog = select(logTarget[logTargetOffset + cell], logSource[logSourceOffset + cell], job == 1u);
  let mass = select(0.0, exp(massLog), massLog > MASKED_LIMIT);
  // An empty blur delivers no mass, even if both potentials carry UNREACHABLE.
  var residual = mass;
  if (sum > 0.0 && massLog > MASKED_LIMIT) {
    let delta = (previous - updated) / epsilon;
    if (delta > 1.0) {
      // Combine with the log mass before exponentiating: a tiny mass can offset a
      // large delta. Capping delta alone would undercount the marginal residual.
      residual = abs(exp(massLog + delta) - mass);
    } else {
      residual = mass * abs(exp(delta) - 1.0);
    }
  }
  errors[errorsOffset + job * N + cell] = residual;
  if (job == 0u) {
    potentials[slot] = updated;
  } else {
    potentials[slot] = 0.5 * (previous + updated);
  }`:`potentials[potentialsOffset + cell] = updated;`}`}},Z=(n,r,i,a)=>v(e,{id:`${t}-${n}`,operation:k,variant:r,bindings:i.bindings,invocationCount:i.invocationCount,declarations:`${J}\nconst UNREACHABLE: f32 = 1.0e30;`,body:i.body,...V.getGate(a)}),Q=A(`iteration-0-error-partials`,d.tileCount*3);for(let r=0;r<i;r++){let a=`iteration-${r}`;q.push(Z(`${a}-blur-columns-first`,`blur-x-batch`,Y(1),0),Z(`${a}-blur-rows-first`,`blur-y-batch`,X(1),1),...b(e,{id:`${t}-${a}-marginal-error`,operation:k,variant:`marginal-error`,rowCount:l,layout:d,sumCount:3,bindings:[G(`errors`,z)],declarations:`const N: u32 = ${l}u;
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  (*terms)[0] += errors[errorsOffset + row];
  (*terms)[1] += errors[errorsOffset + N + row];
  (*terms)[2] += errors[errorsOffset + 2u * N + row];
}`,partial:Q,output:j,outputSlot:E.marginalError,tileGate:V.getGate(2),mergeGate:V.getGate(3)}),v(e,{id:`${t}-${a}-update`,operation:k,variant:`update`,invocationCount:1,bindings:[G(`params`,n.parameters),K(`state`,j),V.binding],declarations:`${H}
const MAXIMUM_ITERATIONS: f32 = ${i}.0;`,body:`if (state[stateOffset + S_DONE] != 0.0) {
    return;
  }
  let iterations = state[stateOffset + S_ITERATION_COUNT] + 1.0;
  state[stateOffset + S_ITERATION_COUNT] = iterations;
  let finalEpsilon = params[paramsOffset + 2u];
  let tolerance = params[paramsOffset + 3u];
  // The error only counts once the regularization has reached its final value.
  let atFinalEpsilon = state[stateOffset + S_EPSILON] == finalEpsilon;
  let converged = atFinalEpsilon && state[stateOffset + S_MARGINAL_ERROR] <= tolerance &&
    state[stateOffset + S_SOURCE_SELF_ERROR] <= tolerance && state[stateOffset + S_TARGET_SELF_ERROR] <= tolerance;
  state[stateOffset + S_EPSILON] = max(finalEpsilon, params[paramsOffset + 4u] * pow(params[paramsOffset + 5u], iterations));
  if (converged) {
    state[stateOffset + S_DONE] = 1.0;
    state[stateOffset + S_CONVERGED] = 1.0;
    ${V.disarmWGSL}
  } else if (iterations >= MAXIMUM_ITERATIONS) {
    // The second half of this last iteration still runs: the gate stays armed.
    state[stateOffset + S_DONE] = 1.0;
    state[stateOffset + S_ITERATION_LIMIT_REACHED] = 1.0;
  }`}),Z(`${a}-blur-columns-second`,`blur-x-single`,Y(2),4),Z(`${a}-blur-rows-second`,`blur-y-single`,X(2),5))}if(q.push(...b(e,{id:`${t}-final-sums`,operation:k,variant:`final-sums`,rowCount:l,layout:d,sumCount:5,bindings:[G(`potentials`,L),G(`logSource`,F),G(`logTarget`,I)],declarations:`${O}
const N: u32 = ${l}u;
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  let sourceLog = logSource[logSourceOffset + row];
  if (sourceLog > MASKED_LIMIT) {
    let mass = exp(sourceLog);
    let cross = potentials[potentialsOffset + row];
    let own = potentials[potentialsOffset + 2u * N + row];
    (*terms)[0] += mass * cross;
    (*terms)[2] += mass * own;
    (*terms)[4] += mass * (cross - own);
  }
  let targetLog = logTarget[logTargetOffset + row];
  if (targetLog > MASKED_LIMIT) {
    let mass = exp(targetLog);
    let cross = potentials[potentialsOffset + N + row];
    let own = potentials[potentialsOffset + 3u * N + row];
    (*terms)[1] += mass * cross;
    (*terms)[3] += mass * own;
    (*terms)[4] += mass * (cross - own);
  }
}`,partial:A(`final-partials`,d.tileCount*5),output:B})),q.push(v(e,{id:`${t}-publish-values`,operation:k,variant:`publish-values`,invocationCount:1,bindings:[G(`state`,j),G(`finalSums`,B),K(`divergence`,w.divergence),...w.components?[K(`components`,w.components)]:[],...w.marginalError?[K(`marginalError`,w.marginalError)]:[],...w.crossPlan?[K(`planEpsilon`,w.crossPlan.epsilon)]:[]],declarations:`${H}\n${W}`,body:`let valid = state[stateOffset + S_VALID] != 0.0;
  let invalidValue = getNaN();
  divergence[divergenceOffset] = select(invalidValue, finalSums[finalSumsOffset + 4u], valid);
  ${w.components?`components[componentsOffset] = select(invalidValue, finalSums[finalSumsOffset] + finalSums[finalSumsOffset + 1u], valid);
  components[componentsOffset + 1u] = select(invalidValue, 2.0 * finalSums[finalSumsOffset + 2u], valid);
  components[componentsOffset + 2u] = select(invalidValue, 2.0 * finalSums[finalSumsOffset + 3u], valid);`:``}
  ${w.marginalError?`marginalError[marginalErrorOffset] = select(invalidValue, state[stateOffset + S_MARGINAL_ERROR], valid);`:``}
  ${w.crossPlan?`planEpsilon[planEpsilonOffset] = select(invalidValue, state[stateOffset + S_EPSILON], valid);`:``}`})),w.crossPlan){let{crossPlan:n}=w;q.push(v(e,{id:`${t}-publish-cross-plan`,operation:k,variant:`publish-cross-plan`,invocationCount:l,bindings:[G(`state`,j),G(`logSource`,F),G(`logTarget`,I),G(`potentials`,L),K(`sourceLogMass`,n.sourceLogMass),K(`targetLogMass`,n.targetLogMass),K(`sourcePotential`,n.sourcePotential),K(`targetPotential`,n.targetPotential)],declarations:`${H}\n${W}\nconst CELL_COUNT: u32 = ${l}u;`,body:`let valid = state[stateOffset + S_VALID] != 0.0;
  let missing = getNaN();
  sourceLogMass[sourceLogMassOffset + index] = select(missing, logSource[logSourceOffset + index], valid);
  targetLogMass[targetLogMassOffset + index] = select(missing, logTarget[logTargetOffset + index], valid);
  sourcePotential[sourcePotentialOffset + index] = select(missing, potentials[potentialsOffset + index], valid);
  targetPotential[targetPotentialOffset + index] = select(missing, potentials[potentialsOffset + CELL_COUNT + index], valid);`}))}let $=[[`converged`,C.converged],[`iterationLimitReached`,C.iterationLimitReached],[`iterationCount`,C.iterationCount],[`invalidCount`,C.invalidCount],[`approximation`,C.approximation]].filter(([,e])=>e!==void 0);return $.length>0&&q.push(v(e,{id:`${t}-publish-status`,operation:k,variant:`publish-status`,invocationCount:1,bindings:[G(`state`,j),G(`masses`,N),...$.map(([e,t])=>({name:e,view:t,type:`u32`,access:`read_write`}))],declarations:H,body:`${C.converged?`converged[convergedOffset] = u32(state[stateOffset + S_CONVERGED]);`:``}
  ${C.iterationLimitReached?`iterationLimitReached[iterationLimitReachedOffset] = u32(state[stateOffset + S_ITERATION_LIMIT_REACHED]);`:``}
  ${C.iterationCount?`iterationCount[iterationCountOffset] = u32(state[stateOffset + S_ITERATION_COUNT]);`:``}
  ${C.invalidCount?`invalidCount[invalidCountOffset] = u32(masses[massesOffset + 2u] + masses[massesOffset + 3u]);`:``}
  ${C.approximation?`approximation[approximationOffset] = ${this.isExactBlur?`0u`:`1u`};`:``}`})),q}};export{E as n,w as r,V as t};