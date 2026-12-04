import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,N as n,O as r,P as i,_ as a,j as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as u,t as d}from"./permutation-random-DeOcgHca.js";import{t as f}from"./philox-random-CF1QEW4n.js";import{t as p}from"./validate-writable-import-handles-G4nkyxoD.js";import{d as m,n as h,r as g}from"./construction-snapshot-DoJVhTks.js";import{a as _,i as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as y}from"./gpu-reduction-3lRYdrui.js";import{d as b,s as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as S,r as C}from"./wgsl-common-BKrfDSni.js";import{t as w}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{n as T}from"./define-run-CmSjKmXo.js";import{M as E,N as D,z as ee}from"./pointer-overlay-BrluZLp7.js";import{n as te,o as ne}from"./text-fVlFSh6m.js";import{Gm as re}from"./entry-preview-BpX85BBF.js";var O=`GPUSensitivityIndices`,k=262144,A=16777216,j=262144,ie=33554432,M=1.959963984540054,N=f.fittingMinibatchOrder.id,ae=65536,oe=65538;function P(e){let[t,n]=e;return a(O,`seed[0]`,t,0,4294967295),a(O,`seed[1]`,n,0,4294967295),Uint32Array.of(t,n)}function F(e,t,r,i,a){n(e,t,r,a),o(r,[i],`${e} ${t}`)}function I(e){let t=[Math.ceil(e/64)];for(;t[t.length-1]>1;)t.push(Math.ceil(t[t.length-1]/64));return t}var se=2**-52,L=2**-126,R=`
struct SensitivitySummary {
  count: f32,
  mean: f32,
  moment: f32,
  invalid: f32,
  firstSum: f32,
  totalSum: f32,
  secondMean: f32,
  secondMoment: f32,
}

fn invalidSummary() -> SensitivitySummary {
  var summary = SensitivitySummary();
  summary.invalid = 1.0;
  return summary;
}
`;function ce(e){return`
${e?w:``}

// Pairwise central moments avoid subtracting two large raw sums of squares.
fn mergeSummaries(left: SensitivitySummary, right: SensitivitySummary) -> SensitivitySummary {
  let count = left.count + right.count;
  let rightFraction = right.count / max(count, 1.0);
  let leftWeight = left.count * rightFraction;
  let difference = right.mean - left.mean;
  let secondDifference = right.secondMean - left.secondMean;
  // Empty tiles (or invalid leaves) contribute no central moment or mean.
  var mean = left.mean;
  var secondMean = left.secondMean;
  var correction = 0.0;
  var secondCorrection = 0.0;
  if (left.count == 0.0) {
    mean = right.mean;
    secondMean = right.secondMean;
  } else if (right.count > 0.0) {
    mean += difference * rightFraction;
    secondMean += secondDifference * rightFraction;
    correction = difference * (difference * leftWeight);
    ${e?``:`secondCorrection = secondDifference * (secondDifference * leftWeight);`}
  }
  let totalSum = left.totalSum + right.totalSum;
  ${e?`secondCorrection = getAdditionRoundingError(left.totalSum, right.totalSum, totalSum);`:``}
  return SensitivitySummary(
    count, mean, left.moment + right.moment + correction, max(left.invalid, right.invalid),
    left.firstSum + right.firstSum, totalSum,
    secondMean, left.secondMoment + right.secondMoment + secondCorrection
  );
}
`}var z=`
fn readSummary(summaryIndex: u32) -> SensitivitySummary {
  let offset = inputSummariesOffset + summaryIndex * 8u;
  return SensitivitySummary(
    inputSummaries[offset], inputSummaries[offset + 1u],
    inputSummaries[offset + 2u], inputSummaries[offset + 3u],
    inputSummaries[offset + 4u], inputSummaries[offset + 5u],
    inputSummaries[offset + 6u], inputSummaries[offset + 7u]
  );
}
`,le=`
var<workgroup> summaries: array<SensitivitySummary, 64>;

fn writeSummary(summaryIndex: u32, summary: SensitivitySummary) {
  let offset = outputSummariesOffset + summaryIndex * 8u;
  outputSummaries[offset] = summary.count;
  outputSummaries[offset + 1u] = summary.mean;
  outputSummaries[offset + 2u] = summary.moment;
  outputSummaries[offset + 3u] = summary.invalid;
  outputSummaries[offset + 4u] = summary.firstSum;
  outputSummaries[offset + 5u] = summary.totalSum;
  outputSummaries[offset + 6u] = summary.secondMean;
  outputSummaries[offset + 7u] = summary.secondMoment;
}
`,ue=`
  if (workgroupIndex >= SERIES_COUNT * TILE_COUNT) { return; }
  let series = workgroupIndex / TILE_COUNT;
  let row = (workgroupIndex % TILE_COUNT) * 64u + localInvocationIndex;
  var summary = SensitivitySummary();
  if (row < ROW_COUNT) {
    summary = getContribution(series, row);
  }
  summaries[localInvocationIndex] = summary;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (localInvocationIndex < stride) {
      summaries[localInvocationIndex] =
        mergeSummaries(summaries[localInvocationIndex], summaries[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    writeSummary(workgroupIndex, summaries[0]);
  }
`,de=`
${S}
fn getContribution(column: u32, row: u32) -> SensitivitySummary {
  let anchor = modelOutputs[modelOutputsOffset + column];
  let value = modelOutputs[modelOutputsOffset + row * COLUMN_COUNT + column];
  if (!isFiniteValue(value) || !isFiniteValue(anchor)) { return invalidSummary(); }
  let difference = value - anchor;
  return SensitivitySummary(1.0, difference, 0.0, 0.0, difference / f32(ROW_COUNT), 0.0, 0.0, 0.0);
}
`,B=`
${d}
override BASE_SAMPLE_COUNT: u32;
`,V=`
  let draw = index % BASE_SAMPLE_COUNT;
  let replicate = index / BASE_SAMPLE_COUNT;
  let seed = vec2u(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  var stream = createPhiloxStream(
    seed, draw, ${oe}u + replicate, ${N}u
  );
  draws[drawsOffset + index] = nextPhiloxBelow(&stream, BASE_SAMPLE_COUNT);
`;function fe(e){return`
${S}
override PARAMETER_COUNT: u32;
override RESULT_COUNT: u32;

fn getContribution(series: u32, row: u32) -> SensitivitySummary {
  let result = series % RESULT_COUNT;
  let parameter = result / COLUMN_COUNT;
  let column = result % COLUMN_COUNT;
  let centerOffset = centersOffset + column * 8u;
  let center = centers[centerOffset + 4u];
  if (centers[centerOffset + 3u] != 0.0 || !isFiniteValue(center)) { return invalidSummary(); }
  var sampleRow = row;
  var originRow = 0u;
  ${e?`
  let replicate = series / RESULT_COUNT;
  if (replicate != 0u) {
    let drawOffset = drawsOffset + (replicate - 1u) * ROW_COUNT;
    sampleRow = draws[drawOffset + row];
    originRow = draws[drawOffset];
  }
  `:``}
  let stride = PARAMETER_COUNT + 2u;
  let base = modelOutputsOffset + sampleRow * stride * COLUMN_COUNT + column;
  let anchor = modelOutputs[modelOutputsOffset + column];
  let first = modelOutputs[base];
  let hybrid = modelOutputs[base + (parameter + 1u) * COLUMN_COUNT];
  let second = modelOutputs[base + (stride - 1u) * COLUMN_COUNT];
  // Keep the denominator independent of the hybrids' magnitude. Only the first-order
  // numerator uses the full-design center.
  let origin = modelOutputs[modelOutputsOffset + originRow * stride * COLUMN_COUNT + column];
  let centeredSecond = (second - anchor) - center;
  let pairDifference = second - first;
  let firstDifference = hybrid - first;
  // Record whether the pooled samples differ so a true zero can be distinguished from underflow.
  let hasVariation = f32(first != origin || second != origin);
  return SensitivitySummary(
    2.0, 0.5 * (first - origin) + 0.5 * (second - origin),
    (0.5 * pairDifference) * pairDifference, 0.0,
    centeredSecond * firstDifference, (0.5 * firstDifference) * firstDifference,
    0.0, hasVariation
  );
}
`}var H=`
${S}
${R}
${z}
`,pe=`
  let summary = readSummary(index);
  let column = index % COLUMN_COUNT;
  let centerOffset = centersOffset + column * 8u;
  let fullVariance = centers[centerOffset + 2u] / centers[centerOffset];
  let pooledVariance = summary.moment / summary.count;
  let momentsUsable = summary.invalid == 0.0 && isFiniteValue(fullVariance) &&
    fullVariance >= ${L} && isFiniteValue(pooledVariance) &&
    (summary.secondMoment == 0.0 || pooledVariance >= ${L});
  var firstOrder = 0.0;
  var totalOrder = 0.0;
  // Normalizing every response divides the pooled variance by the full-column variance.
  if (momentsUsable && pooledVariance / fullVariance > ${se}) {
    firstOrder = 2.0 * (summary.firstSum / summary.moment);
    totalOrder = 2.0 * (summary.totalSum / summary.moment);
  }
  let valid = momentsUsable &&
    isFiniteValue(firstOrder) && isFiniteValue(totalOrder);
  let offset = estimatesOffset + index * 4u;
  estimates[offset] = select(0.0, firstOrder, valid);
  estimates[offset + 1u] = select(0.0, totalOrder, valid);
  estimates[offset + 2u] = f32(valid);
  estimates[offset + 3u] = 0.0;
`,me=`
override RESULT_COUNT: u32;
fn getContribution(series: u32, row: u32) -> SensitivitySummary {
  let offset = estimatesOffset + ((row + 1u) * RESULT_COUNT + series) * 4u;
  if (estimates[offset + 2u] == 0.0) { return invalidSummary(); }
  return SensitivitySummary(1.0, estimates[offset], 0.0, 0.0, 0.0, 0.0, estimates[offset + 1u], 0.0);
}
`,he=`
override PARAMETER_COUNT: u32;
`,ge=`
  // At most 64 parameters. Distinct positions in [1, PARAMETER_COUNT] form a permutation.
  var seenPositions = vec2u(0u);
  for (var parameter = 0u; parameter < PARAMETER_COUNT; parameter += 1u) {
    let step = steps[stepsOffset + index * PARAMETER_COUNT + parameter];
    if (step == 0 || step < -i32(PARAMETER_COUNT) || step > i32(PARAMETER_COUNT)) {
      trajectoryValidity[trajectoryValidityOffset + index] = 0u;
      return;
    }
    let position = u32(abs(step)) - 1u;
    let word = position / 32u;
    let bit = 1u << (position % 32u);
    if ((seenPositions[word] & bit) != 0u) {
      trajectoryValidity[trajectoryValidityOffset + index] = 0u;
      return;
    }
    seenPositions[word] |= bit;
  }
  trajectoryValidity[trajectoryValidityOffset + index] = 1u;
`,_e=`
${S}
${C}
override PARAMETER_COUNT: u32;
override COLUMN_COUNT: u32;
fn getEffect(parameter: u32, column: u32, row: u32, delta: f32) -> f32 {
  let step = steps[stepsOffset + row * PARAMETER_COUNT + parameter];
  let after = row * (PARAMETER_COUNT + 1u) + u32(abs(step));
  let afterOutput = modelOutputs[modelOutputsOffset + after * COLUMN_COUNT + column];
  let beforeOutput = modelOutputs[modelOutputsOffset + (after - 1u) * COLUMN_COUNT + column];
  if (!isFiniteValue(afterOutput) || !isFiniteValue(beforeOutput)) { return getNaN(); }
  return select(beforeOutput - afterOutput, afterOutput - beforeOutput, step > 0) / delta;
}

fn getContribution(series: u32, row: u32) -> SensitivitySummary {
  let parameter = series / COLUMN_COUNT;
  let column = series % COLUMN_COUNT;
  let delta = parameters[parametersOffset];
  if (trajectoryValidity[trajectoryValidityOffset + row] == 0u ||
      trajectoryValidity[trajectoryValidityOffset] == 0u ||
      !isFiniteValue(delta) || delta <= 0.0 || delta > 1.0) { return invalidSummary(); }
  let effect = getEffect(parameter, column, row, delta);
  let origin = getEffect(parameter, column, 0u, delta);
  if (!isFiniteValue(effect) || !isFiniteValue(origin)) { return invalidSummary(); }
  // Center the moments on a fixed effect. Keep the raw signed effect in the compensated sum.
  return SensitivitySummary(
    1.0, effect - origin, 0.0, 0.0, select(0.0, origin, row == 0u), effect,
    abs(effect) - abs(origin), 0.0
  );
}
`;function U(e,t,n,r){let{name:i,rowCount:a,seriesCount:o,bindings:s,declarations:c,constants:l,compensateSignedSum:u}=r,d=I(a),f;for(let[r,p]of d.entries()){let h=`${n}-${i}-${r}`,g=m(e,`${h}-summaries`,`float32`,p*o*8);t.push(x(e,{id:h,operation:O,bindings:[...f?[b(`inputSummaries`,f)]:s,b(`outputSummaries`,g,`read_write`)],invocationCount:p*o*64,workgroupSize:64,guardIndex:!1,constants:{ROW_COUNT:r===0?a:d[r-1],SERIES_COUNT:o,TILE_COUNT:p,...r===0?l:{}},declarations:`
override ROW_COUNT: u32;
override SERIES_COUNT: u32;
override TILE_COUNT: u32;
${R}
${ce(u===!0)}
${le}
${f?`
${z}
fn getContribution(series: u32, row: u32) -> SensitivitySummary {
  return readSummary(series * ROW_COUNT + row);
}
`:c}
`,body:ue})),f=g}return f}function ve(e,t,n,r,i){let{parameterCount:a,columnCount:o,baseSampleCount:s,resampleCount:c,modelOutputs:l,parameters:u,output:d}=r,f=b(`modelOutputs`,l),p=U(e,t,n,{name:`center`,rowCount:s*(a+2),seriesCount:o,bindings:[f],constants:{COLUMN_COUNT:o},declarations:`override COLUMN_COUNT: u32;\n${de}`}),h=s*c,g=h>0?m(e,`${n}-draws`,`uint32`,h):void 0;g&&t.push(x(e,{id:`${n}-bootstrap-draws`,operation:O,bindings:[b(`parameters`,u),b(`draws`,g,`read_write`)],invocationCount:h,constants:{BASE_SAMPLE_COUNT:s},declarations:B,body:V}));let _=i*(c+1),v=U(e,t,n,{name:`sobol`,rowCount:s,seriesCount:_,bindings:[f,b(`centers`,p),...g?[b(`draws`,g)]:[]],constants:{COLUMN_COUNT:o,PARAMETER_COUNT:a,RESULT_COUNT:i},declarations:`override COLUMN_COUNT: u32;\n${fe(!!g)}`}),y=m(e,`${n}-estimates`,`float32`,_*4);t.push(x(e,{id:`${n}-sobol-estimates`,operation:O,bindings:[b(`inputSummaries`,v),b(`centers`,p),b(`estimates`,y,`read_write`)],invocationCount:_,constants:{COLUMN_COUNT:o},declarations:`override COLUMN_COUNT: u32;\n${H}`,body:pe}));let S=g?U(e,t,n,{name:`confidence`,rowCount:c,seriesCount:i,bindings:[b(`estimates`,y)],constants:{RESULT_COUNT:i},declarations:me}):void 0;return t.push(x(e,{id:`${n}-publish-sobol`,operation:O,bindings:[b(`estimates`,y),...S?[b(`inputSummaries`,S)]:[],b(`firstOrder`,d.firstOrder,`read_write`),b(`totalOrder`,d.totalOrder,`read_write`),b(`firstConfidence`,d.firstOrderConfidence,`read_write`),b(`totalConfidence`,d.totalOrderConfidence,`read_write`),b(`validity`,d.validity,`read_write`),b(`confidenceValidity`,d.confidenceValidity,`read_write`)],invocationCount:i,declarations:`${C}\n${S?H:``}`,body:`
  let offset = estimatesOffset + index * 4u;
  let valid = estimates[offset + 2u] != 0.0;
  firstOrder[firstOrderOffset + index] = select(getNaN(), estimates[offset], valid);
  totalOrder[totalOrderOffset + index] = select(getNaN(), estimates[offset + 1u], valid);
  validity[validityOffset + index] = u32(valid);
  ${S?`
  let summary = readSummary(index);
  let divisor = max(summary.count - 1.0, 1.0);
  let firstHalfWidth = ${M} * sqrt(summary.moment / divisor);
  let totalHalfWidth = ${M} * sqrt(summary.secondMoment / divisor);
  let confidenceValid = valid && summary.invalid == 0.0 &&
    isFiniteValue(firstHalfWidth) && isFiniteValue(totalHalfWidth);
  firstConfidence[firstConfidenceOffset + index] = select(getNaN(), firstHalfWidth, confidenceValid);
  totalConfidence[totalConfidenceOffset + index] = select(getNaN(), totalHalfWidth, confidenceValid);
  confidenceValidity[confidenceValidityOffset + index] = u32(confidenceValid);
  `:`
  firstConfidence[firstConfidenceOffset + index] = getNaN();
  totalConfidence[totalConfidenceOffset + index] = getNaN();
  confidenceValidity[confidenceValidityOffset + index] = 0u;
  `}
`})),S?d.confidenceValidity:d.validity}function ye(e,t,n){let{parameterCount:r,columnCount:i,modelOutputs:a,parameters:o,output:s}=n,c=r*i,l=[],u;if(n.method===`sobol`)u=ve(e,l,t,n,c);else{let{output:s,steps:d,trajectoryCount:f}=n,p=m(e,`${t}-trajectory-validity`,`uint32`,f);l.push(x(e,{id:`${t}-check-morris-steps`,operation:O,bindings:[b(`steps`,d),b(`trajectoryValidity`,p,`read_write`)],invocationCount:f,constants:{PARAMETER_COUNT:r},declarations:he,body:ge}));let h=U(e,l,t,{name:`morris`,rowCount:f,seriesCount:c,bindings:[b(`modelOutputs`,a),b(`steps`,d),b(`trajectoryValidity`,p),b(`parameters`,o)],constants:{PARAMETER_COUNT:r,COLUMN_COUNT:i},declarations:_e,compensateSignedSum:!0});l.push(x(e,{id:`${t}-publish-morris`,operation:O,bindings:[b(`inputSummaries`,h),b(`mu`,s.mu,`read_write`),b(`muStar`,s.muStar,`read_write`),b(`sigma`,s.sigma,`read_write`),b(`validity`,s.validity,`read_write`)],invocationCount:c,declarations:`${C}\n${H}`,body:`
  let summary = readSummary(index);
  // Morris uses the otherwise unused second moment for the signed sum's rounding correction.
  let signedSum = summary.totalSum + summary.secondMoment;
  let signedMean = select(summary.firstSum + summary.mean, signedSum / summary.count, isFiniteValue(signedSum));
  let absoluteMean = abs(summary.firstSum) + summary.secondMean;
  let standardDeviation = sqrt(summary.moment / max(summary.count - 1.0, 1.0));
  let valid = summary.invalid == 0.0 && isFiniteValue(signedMean) &&
    isFiniteValue(absoluteMean) && isFiniteValue(standardDeviation);
  mu[muOffset + index] = select(getNaN(), signedMean, valid);
  muStar[muStarOffset + index] = select(getNaN(), absoluteMean, valid);
  sigma[sigmaOffset + index] = select(getNaN(), standardDeviation, valid);
  validity[validityOffset + index] = u32(valid);
`})),u=s.validity}return l.push(...new y({id:`${t}-complete`,input:u,output:s.status.complete,operation:`min`}).getCommandNodes(e)),l}var be=[`id`,`parameterCount`,`columnCount`,`modelOutputs`],W=[`firstOrder`,`totalOrder`,`firstOrderConfidence`,`totalOrderConfidence`,`confidenceValidity`,`validity`,`status`],G=[`mu`,`muStar`,`sigma`,`validity`,`status`],xe=4,K=256;function q(e){let{parameterCount:t,columnCount:n}=e,r=t*n;if(e.method===`morris`)return[[e.trajectoryCount,r]];let{baseSampleCount:i,resampleCount:a}=e,o=[[i*(t+2),n],[i,r*(a+1)]];return a&&o.push([a,r]),o}var Se=class{id;estimatedCommandNodeCount;props;views;constructor(t){let n=h(t,be),o=n.id??`GPUSensitivityIndices`;this.id=o;let l=t.method,{parameterCount:u,columnCount:d,modelOutputs:f}=n;e(o,l===`sobol`||l===`morris`,`method must be sobol or morris`),a(o,`parameterCount`,u,1,64),a(o,`columnCount`,d,1,j);let m=u*d;r(o,`parameterCount * columnCount`,m,j);let _;if(l===`sobol`){let{baseSampleCount:r,resampleCount:i,output:s,parameters:c}=h(t,[`baseSampleCount`,`resampleCount`,`parameters`,`output`]);a(o,`baseSampleCount`,r,2,k),a(o,`resampleCount`,i,0,256),e(o,i!==1,`resampleCount must be zero or at least two`),_=r*(u+2),e(o,s!=null,`output must contain Sobol destinations`);let{status:l,...d}=h(s,W);e(o,l!=null,`output.status must contain complete`);let f=g(o,l,[`complete`]);this.props=Object.freeze({...n,method:`sobol`,baseSampleCount:r,resampleCount:i,parameters:c,output:Object.freeze({...d,status:f})}),F(o,`parameters`,c,`uint32`,2)}else{let{trajectoryCount:r,output:i,parameters:s,steps:c}=h(t,[`trajectoryCount`,`parameters`,`steps`,`output`]);a(o,`trajectoryCount`,r,2,k),_=r*(u+1),e(o,i!=null,`output must contain Morris destinations`);let{status:l,...d}=h(i,G);e(o,l!=null,`output.status must contain complete`);let f=g(o,l,[`complete`]);this.props=Object.freeze({...n,method:`morris`,trajectoryCount:r,parameters:s,steps:c,output:Object.freeze({...d,status:f})}),F(o,`parameters`,s,`float32`,1),F(o,`steps`,c,`sint32`,r*u)}let{output:y,parameters:b}=this.props,x=q(this.props);r(o,`sampleCount * columnCount`,_*d,A),r(o,`reduction contribution count`,x.reduce((e,[t,n])=>e+t*n,0),ie),F(o,`modelOutputs`,f,`float32`,_*d);let{status:S,...C}=y,w=Object.fromEntries(Object.entries(C).map(([e,t])=>{let n=e===`validity`||e===`confidenceValidity`?`uint32`:`float32`;return F(o,`output.${e}`,t,n,m),[`output.${e}`,t]})),T=this.props.method===`sobol`?W:G;for(let t of T)t!==`status`&&e(o,w[`output.${t}`]!=null,`output.${t} must be a view`);F(o,`output.status.complete`,S.complete,`uint32`,1),w[`output.status.complete`]=S.complete;let E=this.props.method===`morris`?{modelOutputs:f,parameters:b,steps:this.props.steps}:{modelOutputs:f,parameters:b};v(o,w),c(o,w,E),p(o,w,E),i(o,{"output.status.complete":S.complete},this.props.method===`sobol`&&this.props.resampleCount>0?{"output.confidenceValidity":this.props.output.confidenceValidity}:{"output.validity":y.validity}),this.views=Object.freeze({...E,...w});let D=this.props.method===`sobol`&&this.props.resampleCount>0;this.estimatedCommandNodeCount=x.reduce((e,[t])=>e+I(t).length,0)+2+ +!!D+xe,s(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,props:i}=this;_(e,n,this.views);let{limits:a}=e.device,o=i.method===`sobol`&&i.resampleCount>0;r(n,`storage bindings`,i.method===`sobol`?o?8:7:5,a.maxStorageBuffersPerShaderStage),r(n,`workgroupSize`,K,Math.min(a.maxComputeWorkgroupSizeX,a.maxComputeInvocationsPerWorkgroup)),r(n,`workgroup summary bytes`,Math.max(512,K)*4,a.maxComputeWorkgroupStorageSize);let s=q(i),c=Math.max(...s.map(([e,t])=>Math.ceil(e/64)*t*8),...i.method===`morris`?[i.trajectoryCount]:[],...o?[i.baseSampleCount*i.resampleCount]:[])*Float32Array.BYTES_PER_ELEMENT;return t(e.device,n,`sensitivity scratch`,c,`reduce sample, column or resample counts`),r(n,`sensitivity scratch bytes`,c,a.maxBufferSize),ye(e,n,i)}};function Ce({bounds:t,seed:n}){let r=O;a(r,`bounds.length`,t.length,1,64),P(n);for(let[n,[i,a]]of t.entries())l(r,`bounds[${n}].minimum`,i),l(r,`bounds[${n}].maximum`,a),e(r,a>i&&Number.isFinite(a-i),`bounds[${n}] must have minimum < maximum and finite width`)}function J([e,t],n){return n===1?t:Math.min(t,e+(t-e)*n)}function we(e){let{bounds:t,seed:n,baseSampleCount:i}=e;Ce(e);let o=O;a(o,`baseSampleCount`,i,2,k);let s=t.length,c=s+2,l=i*c;r(o,`design matrix element count`,l*s,A);let d=new Float64Array(l*s);for(let e=0;e<i;e++){let r=new u(n,e,ae,N),i=e*c*s,a=i+(c-1)*s;for(let e=0;e<s;e++)d[i+e]=J(t[e],r.nextUint32()/4294967296),d[a+e]=J(t[e],r.nextUint32()/4294967296);for(let e=0;e<s;e++){let t=i+(e+1)*s;d.copyWithin(t,i,i+s),d[t+e]=d[a+e]}}return{method:`sobol`,parameterCount:s,sampleCount:l,baseSampleCount:i,values:d}}var Y=[189,77],X=[`x1`,`x2`,`x3`,`x4`],Z=[.08,.24,.47,.84],Q=[.59,.24,.98,.84],$=[Z,Q],Te=T({parameters:re,caption:`Ishigami model with an inactive fourth input. The right chart shows 95% half-widths.`,createInputs({world:e}){let t=$.flatMap(t=>X.map((n,r)=>ee(t,e,(r+.5)/X.length)));return{centers:t,probe:D(t.flatMap(e=>[e,0])),selected:0}},build(e,t,{baseSampleCount:n,resampleCount:r}){let{parameterCount:i,sampleCount:a,values:o}=we({bounds:[[-Math.PI,Math.PI],[-Math.PI,Math.PI],[-Math.PI,Math.PI],[0,1]],baseSampleCount:n,seed:Y}),s=Float32Array.from({length:a},(e,t)=>{let[n,r,a]=o.subarray(t*i,t*i+3);return Math.sin(n)*(1+.1*a**4)+7*Math.sin(r)**2}),c=e.allocate(`first-order`,`float32`,i),l=e.allocate(`total-order`,`float32`,i),u=e.allocate(`total-confidence`,`float32`,i);return e.graph.add(new Se({method:`sobol`,parameterCount:i,columnCount:1,baseSampleCount:n,resampleCount:r,modelOutputs:e.upload(`model-outputs`,`float32`,s).view,parameters:e.upload(`seed`,`uint32`,P(Y)).view,output:{firstOrder:c.view,totalOrder:l.view,totalOrderConfidence:u.view,firstOrderConfidence:e.allocate(`first-confidence`,`float32`,i).view,confidenceValidity:e.allocate(`confidence-validity`,`uint32`,i).view,validity:e.allocate(`validity`,`uint32`,i).view,status:{complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{firstOrder:c,totalOrder:l,totalOrderConfidence:u}}},rebuildOn:[`baseSampleCount`,`resampleCount`],interaction:{kind:`probe`,hint:`inspect a parameter`,rest:[Z[0]+(Z[2]-Z[0])/(2*X.length),.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){t.selected=E(t.probe,e.x,0,t.selected);let a=t.selected%X.length,o=i(n.firstOrder)?.[a],s=i(n.totalOrder)?.[a],c=i(n.totalOrderConfidence)?.[a];return{spotlight:null,glyphs:$.map((e,n)=>{let i=t.centers[n*X.length+a],o=(e[2]-e[0])*r.width*.4/X.length,s=r.height*e[1];return{shape:`line`,from:[i-o,s],to:[i+o,s]}}),readout:o===void 0||s===void 0||c===void 0?X[a]:`${X[a]} · ST ${s.toFixed(2)} ± ${c.toFixed(2)} · S1 ${o.toFixed(2)}`}}},draw:({outputs:e,world:t})=>[{plot:Z,values:e.totalOrder,maximum:.8,title:`Total order`},{plot:Q,values:e.totalOrderConfidence,maximum:.3,title:`95% half-width`}].flatMap(({plot:e,values:n,maximum:r,title:i})=>{let a=[0,r],{grid:o,...s}=te({rectangle:ne(t,e),x:{categories:X},y:{range:a,ticks:[0,r/2,r],title:i}});return[{layer:`text`,...o},{layer:`chart`,kind:`bars`,values:n,range:a,rectangle:e},{layer:`text`,...s}]})});export{Te as default};