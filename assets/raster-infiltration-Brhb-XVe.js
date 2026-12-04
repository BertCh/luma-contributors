import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{D as t,I as n,M as r,N as i,O as a,_ as o,j as s,v as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as u}from"./gpu-raster-DyQ7IG51.js";import{d,n as f}from"./construction-snapshot-DoJVhTks.js";import{b as p,c as m,d as h,i as g}from"./raster-band-utils-CSuUYOxG.js";import{a as _,n as v}from"./raster-grid-metadata-DO6MhI3g.js";import{t as y}from"./gpu-reduction-3lRYdrui.js";import{d as b,m as x,s as S,u as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as w}from"./terrain-binding-preflight-BtK0W7sy.js";import{t as T}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{p as E,r as D}from"./wgsl-common-BKrfDSni.js";import{t as O}from"./raster-band-CkYV6eRc.js";import{t as k}from"./gpu-raster-grid-Czdi1kaA.js";import{n as A}from"./define-run-CmSjKmXo.js";import{a as j}from"./pointer-overlay-BrluZLp7.js";import{Wt as M}from"./entry-preview-BpX85BBF.js";var N=`raster-infiltration`,P=1048576,F=.2,I=Math.fround(1e-6),L=1e8,R=1e6,z=0xe8d4a51000,B={timeStep:0,hydraulicConductivity:1,wettingFrontSuctionHead:2,moistureDeficit:3,curveNumber:4,initialAbstractionRatio:5};function V(e){let{timeStep:t,hydraulicConductivity:n,wettingFrontSuctionHead:r,moistureDeficit:i,curveNumber:a,initialAbstractionRatio:o=F}=e;l(N,`timeStep`,t,I,L);let s=(e,t,n,r)=>{t!==void 0&&l(N,e,t,n,r)};s(`hydraulicConductivity`,n,0,100),s(`wettingFrontSuctionHead`,r,0,R),s(`moistureDeficit`,i,0,1),s(`curveNumber`,a,1,100),l(N,`initialAbstractionRatio`,o,0,1);let c=new Float32Array(6),u=B;return c[u.timeStep]=t,c[u.hydraulicConductivity]=n??NaN,c[u.wettingFrontSuctionHead]=r??NaN,c[u.moistureDeficit]=i??NaN,c[u.curveNumber]=a??NaN,c[u.initialAbstractionRatio]=o,c}var H=`
${E}
fn inInfiltrationRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}
`,U=128,W=127,ee=`
${H}
${D}
${T}

struct InfiltrationStep {
  infiltrated: f32,
  excess: f32,
  iterationStatus: u32,
}

fn validEventDepth(words: vec2<f32>) -> bool {
  // The high word is nonnegative. Use a conservative relative bound on the signed low
  // word so any normalized rounding residual of half an ulp or less is accepted.
  return inInfiltrationRange(words.x, 0.0, ${C(z)}) &&
    isFiniteValue(words.y) && abs(words.y) <= words.x * 5.96046448e-8;
}

fn advanceEventDepth(previous: vec2<f32>, increment: f32) -> vec2<f32> {
  if (increment == 0.0) { return previous; }
  // Event depths and increments are bounded; scaling by 2^24 cannot overflow. It puts
  // every normal operand above the rounding-error helper's 2^-103 cutoff, including
  // the signed remainder used to renormalize the two words.
  const depthScale = 16777216.0;
  let previousHigh = previous.x * depthScale;
  let previousLow = previous.y * depthScale;
  let scaledIncrement = increment * depthScale;
  let rounded = previousHigh + scaledIncrement;
  let remainder = previousLow + getAdditionRoundingError(previousHigh, scaledIncrement, rounded);
  let high = rounded + remainder;
  let low = getAdditionRoundingError(rounded, remainder, high);
  return vec2<f32>(high / depthScale, low / depthScale);
}

fn eventDepthAbove(previous: vec2<f32>, threshold: f32) -> f32 {
  // If the high word equals the threshold, the remainder alone determines the side.
  if (previous.x == threshold) { return previous.y; }
  return (previous.x - threshold) + previous.y;
}
`,te=`
override MAXIMUM_ITERATIONS: u32;

// 1 - log(1 + thickness / base) / (thickness / base), without cancellation at zero.
fn pondedCurvature(thickness: f32, base: f32) -> f32 {
  if (thickness > base) {
    let inverseRatio = base / thickness;
    if (inverseRatio == 0.0) { return 1.0; }
    return 1.0 - (log(1.0 + inverseRatio) - log(inverseRatio)) * inverseRatio;
  }
  let ratio = thickness / base;
  if (ratio <= 0.125) {
    // The series through ratio^8 stays well conditioned at zero.
    return ratio * (0.5 + ratio * (-1.0 / 3.0 + ratio * (0.25 + ratio *
      (-0.2 + ratio * (1.0 / 6.0 + ratio * (-1.0 / 7.0 + ratio *
      (0.125 - ratio / 9.0)))))));
  }
  return 1.0 - log(1.0 + ratio) / ratio;
}

// Evaluate conductivity * head / rateGap without flushing a representable quotient
// through a subnormal product or ratio. All three arguments are positive.
fn getPondingDepth(conductivity: f32, head: f32, rateGap: f32) -> f32 {
  let conductivityParts = frexp(conductivity);
  let headParts = frexp(head);
  let gapParts = frexp(rateGap);
  return ldexp(conductivityParts.fract * headParts.fract / gapParts.fract,
    conductivityParts.exp + headParts.exp - gapParts.exp);
}

fn greenAmptStep(
  previous: vec2<f32>, rainRate: f32, rainDepth: f32, timeStep: f32, conductivity: f32, head: f32
) -> InfiltrationStep {
  if (rainDepth == 0.0 || rainRate <= conductivity) {
    return InfiltrationStep(rainDepth, 0.0, 0u);
  }
  if (conductivity == 0.0) { return InfiltrationStep(0.0, rainDepth, 0u); }
  let rateGap = rainRate - conductivity;
  if (head == 0.0) {
    return InfiltrationStep(conductivity * timeStep, rateGap * timeStep, 0u);
  }

  // Before ponding, infiltration equals rainfall. After ponding, capacity is K(1 + head / F).
  let pondingDepth = getPondingDepth(conductivity, head, rateGap);
  let initialPondedGap = eventDepthAbove(previous, pondingDepth);
  let rainBeforePonding = min(rainDepth, max(-initialPondedGap, 0.0));
  let pondedRain = rainDepth - rainBeforePonding;
  if (pondedRain == 0.0) { return InfiltrationStep(rainDepth, 0.0, 0u); }
  let pondingStart = max(previous.x + previous.y, pondingDepth);
  let base = pondingStart + head;
  let pondedTime = select(pondedRain / rainRate, timeStep, rainBeforePonding == 0.0);
  // K * elapsed time can be subnormal even when capillary suction gives a normal depth.
  // Keep its factors normalized until the integrated time is relative to the bracket.
  let conductivityParts = frexp(conductivity);
  let timeParts = frexp(pondedTime);
  let timeSignificand = conductivityParts.fract * timeParts.fract;
  let timeExponent = conductivityParts.exp + timeParts.exp;

  // Bound by rainfall, the initial capacity, and the solution bound for dry soil.
  // Even from F = 0 the integrated time in conductivity units is at least
  // thickness^2 / (2 * (thickness + head)). In its inverse bound, use
  // sqrt(Kt + 2H) <= sqrt(Kt) + sqrt(2H). Take the square root in the normalized
  // range, then apply half the exponent. Fast math can fold sqrt(K)*sqrt(t)
  // into sqrt(K*t), where the subnormal product would flush before the square root.
  let oddTimeExponent = timeExponent & 1;
  let halfTimeExponent = (timeExponent - oddTimeExponent) / 2;
  let rootConductivityTime = ldexp(sqrt(ldexp(timeSignificand, oddTimeExponent)), halfTimeExponent);
  let dryUpper = rootConductivityTime * (2.0 * rootConductivityTime + sqrt(2.0 * head));
  let startingSlope = pondingStart / base;
  let capillaryFraction = head / base;
  var bracketScale = min(pondedRain, dryUpper);
  if (bracketScale == 0.0) { return InfiltrationStep(rainBeforePonding, pondedRain, 0u); }
  let bracketParts = frexp(bracketScale);
  var normalizedTime = min(1.0, ldexp(timeSignificand / bracketParts.fract,
    timeExponent - bracketParts.exp));
  if (normalizedTime < startingSlope) {
    let slopeParts = frexp(startingSlope);
    bracketScale = ldexp(timeSignificand / slopeParts.fract, timeExponent - slopeParts.exp);
    normalizedTime = startingSlope;
  }
  var lowerFraction = normalizedTime;
  var upperFraction = 1.0;

  var iterationCount: u32;
  let budget = min(MAXIMUM_ITERATIONS, 64u);
  // contract-allow: each cell bisects only its own bracket, bounded by GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS = 64.
  for (iterationCount = 0u; iterationCount < budget && upperFraction - lowerFraction > upperFraction * 1e-6; iterationCount++) {
    let middleFraction = lowerFraction + 0.5 * (upperFraction - lowerFraction);
    let trialDepth = middleFraction * bracketScale;
    // K * elapsed time divided by bracketScale, keeping the residual comparison at unit scale.
    let integrated = middleFraction * (startingSlope + capillaryFraction * pondedCurvature(trialDepth, base));
    if (integrated < normalizedTime) {
      lowerFraction = middleFraction;
    } else {
      upperFraction = middleFraction;
    }
  }
  let limited = upperFraction - lowerFraction > upperFraction * 1e-6;
  let midpoint = (lowerFraction + 0.5 * (upperFraction - lowerFraction)) * bracketScale;
  let pondedInfiltration = min(pondedRain, midpoint);
  if (!limited && pondedInfiltration >= 0.5 * pondedRain) {
    // At the solved increment x, x * (startingSlope + curvature) = pondedRain * K/r.
    // Evaluate the excess fraction without subtracting either two depths or two close slopes.
    // startingSlope - K/r = (r-K)/r * (Fstart - Fponding)/(Fstart + head).
    let curvature = capillaryFraction * pondedCurvature(pondedInfiltration, base);
    let slopeGap = (rateGap / rainRate) * (max(initialPondedGap, 0.0) / base);
    let excess = pondedRain * clamp((slopeGap + curvature) / (startingSlope + curvature), 0.0, 1.0);
    return InfiltrationStep(rainDepth - excess, excess, iterationCount);
  }
  let infiltrated = min(rainDepth, rainBeforePonding + pondedInfiltration);
  return InfiltrationStep(infiltrated, pondedRain - pondedInfiltration,
    iterationCount | select(0u, ${U}u, limited));
}
`,ne=`
fn curveNumberStep(
  previous: vec2<f32>, rainDepth: f32, curveNumber: f32, abstractionRatio: f32
) -> InfiltrationStep {
  if (curveNumber == 100.0) { return InfiltrationStep(0.0, rainDepth, 0u); }

  // S = (1000 / CN - 10) inches, expressed in meters.
  let retention = 0.254 * ((100.0 - curveNumber) / curveNumber);
  let signedEffectiveDepth = eventDepthAbove(previous, abstractionRatio * retention);
  let initiallyAbstracted = min(rainDepth, max(-signedEffectiveDepth, 0.0));
  let effectiveRain = rainDepth - initiallyAbstracted;
  let effectiveBefore = max(signedEffectiveDepth, 0.0);
  let effectiveAfter = effectiveBefore + effectiveRain;

  // Difference of Q(x) = x^2 / (x + S) in factored form, so a small step survives
  // even when the rounded before and after event depths coincide.
  let startTotal = effectiveBefore + retention;
  let endTotal = effectiveAfter + retention;
  let retentionAtStart = retention / startTotal;
  let excess = effectiveRain *
    (effectiveBefore / startTotal + retentionAtStart * (effectiveAfter / endTotal));
  let infiltrated = initiallyAbstracted + effectiveRain * retentionAtStart * (retention / endTotal);
  return InfiltrationStep(min(rainDepth, infiltrated), min(rainDepth, excess), 0u);
}
`;function re(e,t){return`
  let soilRow = soilOffset + 4u * index;
  let stateRow = eventDepthsOffset + 4u * index;
  let resultRow = resultOffset + 4u * index;
  let rainfallRate = rain[rainOffset + index];
  let timeStep = settings[settingsOffset + ${B.timeStep}u];
  let previousRain = vec2<f32>(eventDepths[stateRow], eventDepths[stateRow + 1u]);
  let previousInfiltration = vec2<f32>(eventDepths[stateRow + 2u], eventDepths[stateRow + 3u]);
  let validInput =
    ${e?`rainValidity[rainValidityOffset + index] != 0u &&`:``}
    soil[soilRow + 3u] != 0.0 &&
    inInfiltrationRange(rainfallRate, 0.0, ${C(100)}) &&
    inInfiltrationRange(timeStep, ${C(I)},
      ${C(L)}) &&
    validEventDepth(previousRain) && validEventDepth(previousInfiltration);
  result[resultRow] = getNaN();
  result[resultRow + 1u] = getNaN();
  result[resultRow + 2u] = getNaN();
  result[resultRow + 3u] = 0.0;
  cellIterations[cellIterationsOffset + index] = 0u;
  if (!validInput) { return; }

  let rainDepth = rainfallRate * timeStep;
  let step = ${t?`greenAmptStep(previousInfiltration, rainfallRate, rainDepth, timeStep, soil[soilRow], soil[soilRow + 1u])`:`curveNumberStep(previousRain, rainDepth, soil[soilRow], soil[soilRow + 1u])`};
  let nextRain = advanceEventDepth(previousRain, rainDepth);
  let nextInfiltration = advanceEventDepth(previousInfiltration, step.infiltrated);
  if (!validEventDepth(nextRain) || !validEventDepth(nextInfiltration)) { return; }

  eventDepths[stateRow] = nextRain.x;
  eventDepths[stateRow + 1u] = nextRain.y;
  eventDepths[stateRow + 2u] = nextInfiltration.x;
  eventDepths[stateRow + 3u] = nextInfiltration.y;
  result[resultRow] = step.infiltrated / timeStep;
  result[resultRow + 1u] = nextInfiltration.x;
  result[resultRow + 2u] = step.excess / timeStep;
  result[resultRow + 3u] = 1.0;
  cellIterations[cellIterationsOffset + index] = step.iterationStatus;`}var ie=`
  let row = resultOffset + 4u * index;
  infiltrationRate[infiltrationRateOffset + index] = result[row];
  cumulativeInfiltration[cumulativeInfiltrationOffset + index] = result[row + 1u];
  rainfallExcessRate[rainfallExcessRateOffset + index] = result[row + 2u];
  validity[validityOffset + index] = u32(result[row + 3u]);`,ae=`
  // Every limited cell reached the common cap, so a numeric maximum preserves both fields.
  let status = maximumStatus[maximumStatusOffset];
  let limited = status >= ${U}u;
  iterationCount[iterationCountOffset] = status & ${W}u;
  iterationLimitReached[iterationLimitReachedOffset] = u32(limited);
  converged[convergedOffset] = u32(!limited);`,G=`GPURasterInfiltration`,K=256,q=8;function J(e){let t=[];do t.push(e),e=Math.ceil(e/K);while(e>1);return t}function oe(e){return J(e).length+1}function se(e){return e.method===`green-ampt`?[[`hydraulicConductivity`,e.hydraulicConductivity,0,100],[`wettingFrontSuctionHead`,e.wettingFrontSuctionHead,0,R],[`moistureDeficit`,e.moistureDeficit,0,1]]:[[`curveNumber`,e.curveNumber,1,100],[`initialAbstractionRatio`,void 0,0,1]]}function ce(e,t,n,r,i){let{grid:o,model:s,rainfall:c,output:l,state:u,parameters:f}=n,p=s.method===`green-ampt`,m=se(s),h=m.filter(([,e])=>e!==void 0).length,_=h<m.length,v=Math.max(7,1+2*h+Number(_));a(t,`infiltration storage bindings per shader stage`,v,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),(c.storage.kind===`texture`||m.some(([,e])=>e?.storage.kind===`texture`))&&a(t,`raster conversion sampled textures per shader stage`,1,e.device.limits.maxSampledTexturesPerShaderStage,`maxSampledTexturesPerShaderStage`);let{maxComputeWorkgroupsPerDimension:C,maxComputeWorkgroupSizeY:T}=e.device.limits;a(t,`raster conversion workgroup size Y`,q,T,`maxComputeWorkgroupSizeY`);for(let[e,n]of[[`width`,o.width],[`height`,o.height]])a(t,`grid.${e} raster conversion workgroup count`,Math.ceil(n/q),C,`maxComputeWorkgroupsPerDimension`);x(e,{id:t,operation:G,bindings:[],invocationCount:r});for(let n of J(r))x(e,{id:t,operation:G,bindings:[],invocationCount:n,workgroupSize:K});w(e,t,i,{"prepared soil":4*Float32Array.BYTES_PER_ELEMENT*r,"step results":4*Float32Array.BYTES_PER_ELEMENT*r,"cell iteration status":Uint32Array.BYTES_PER_ELEMENT*r});let E=g(e,`${t}-rainfall`,c,o,!0),D=m.map(([n,r,i,a])=>[n,r?g(e,`${t}-${n}`,r,o,!0):void 0,i,a]),O=D.map(([e,t,n,r])=>[e,t?.band,n,r]),k=[...E.nodes,...D.flatMap(([,e])=>e?.nodes??[])],A=b,j=(e,t)=>b(e,t,`read_write`),M=d(e,`${t}-soil`,`float32x4`,r),N=d(e,`${t}-result`,`float32x4`,r),P=d(e,`${t}-cell-iterations`,`uint32`,r),F=d(e,`${t}-maximum-status`,`uint32`,1),I=A(`settings`,f),L=S(e,{id:`${t}-prepare-soil`,operation:G,invocationCount:r,bindings:[..._?[I]:[],...O.flatMap(([e,t])=>[...t?[A(e,t.storage.values)]:[],...t?.validity?[A(`${e}Validity`,t.validity)]:[]]),j(`soil`,M)],declarations:H,body:`
  ${O.map(([e,t])=>`let ${e}Value = ${t?`${e}[${e}Offset + index]`:`settings[settingsOffset + ${B[e]}u]`};`).join(`
  `)}
  let usable = ${O.map(([e,t,n,r])=>`${t?.validity?`${e}Validity[${e}ValidityOffset + index] != 0u && `:``}inInfiltrationRange(${e}Value, ${n}.0, ${r}.0)`).join(` &&
    `)};
  let row = soilOffset + 4u * index;
  ${p?`
  soil[row] = hydraulicConductivityValue;
  soil[row + 1u] = wettingFrontSuctionHeadValue * moistureDeficitValue;`:`
  soil[row] = curveNumberValue;
  soil[row + 1u] = initialAbstractionRatioValue;`}
  soil[row + 3u] = select(0.0, 1.0, usable);`}),R=S(e,{id:`${t}-advance`,operation:G,invocationCount:r,bindings:[A(`soil`,M),A(`rain`,E.band.storage.values),...E.band.validity?[A(`rainValidity`,E.band.validity)]:[],I,j(`eventDepths`,u.eventDepths),j(`result`,N),j(`cellIterations`,P)],declarations:ee+(p?te:ne),...p?{constants:{MAXIMUM_ITERATIONS:n.maximumIterations??32}}:{},body:re(!!E.band.validity,p)}),z=S(e,{id:`${t}-publish-rasters`,operation:G,invocationCount:r,bindings:[A(`result`,N),j(`infiltrationRate`,l.infiltrationRate),j(`cumulativeInfiltration`,l.cumulativeInfiltration),j(`rainfallExcessRate`,l.rainfallExcessRate),j(`validity`,l.validity)],body:ie}),V=new y({id:`${t}-reduce-iterations`,input:P,output:F,operation:`max`}).getCommandNodes(e),U=S(e,{id:`${t}-publish-status`,operation:G,invocationCount:1,bindings:[A(`maximumStatus`,F),j(`iterationCount`,l.status.iterationCount),j(`iterationLimitReached`,l.status.iterationLimitReached),j(`converged`,l.status.converged)],body:ae});return[...k,L,R,z,...V,U]}var Y=[`iterationCount`,`converged`,`iterationLimitReached`],X=[`infiltrationRate`,`cumulativeInfiltration`,`rainfallExcessRate`],le=class{id;estimatedCommandNodeCount;raster;props;cellCount;inputPorts;writablePorts;inputBands;constructor(t){let d=f(t,[`id`,`grid`,`rainfall`,`model`,`parameters`,`state`,`maximumIterations`,`output`]),h=d.id??`raster-infiltration`;e(h,d.grid!=null,`grid must supply raster metadata`),e(h,Array.isArray(d.grid.affine),`grid.affine must contain six finite values`);let g=v(d.grid),y=_(h,g);a(h,`grid cell count`,y,P),e(h,g.pixelInterpretation===`area`||g.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let b=d.maximumIterations??32;o(h,`maximumIterations`,b,0,64);let x=[[`parameters`,d.parameters,`float32`,6]],S=[],C=(t,n)=>{e(h,n!=null,`${t} must supply a raster band`);let{storage:r}=n;e(h,r?.kind===`buffer`||r?.kind===`texture`,`${t}.storage must supply buffer or texture storage`);let i=m(n);return e(h,typeof i.id==`string`&&i.id.length>0,`${t}.id must be nonempty`),e(h,i.format===`float32`||i.format===`sint32`||i.format===`uint32`,`${t}.format must be float32, sint32 or uint32`),i.scale!==void 0&&l(h,`${t}.scale`,i.scale),i.offset!==void 0&&l(h,`${t}.offset`,i.offset),i.storage.kind===`buffer`&&x.push([`${t}.storage.values`,i.storage.values,i.format,y]),i.validity!==void 0&&x.push([`${t}.validity`,i.validity,`uint32`,y]),S.push([t,i]),i},w=(e,t)=>t===void 0?void 0:C(`model.${e}`,t),T=C(`rainfall`,d.rainfall),E=d.model;e(h,E!=null,`model must supply a rainfall loss method`);let D=E.method;e(h,D===`green-ampt`||D===`scs-curve-number`,`model.method must be green-ampt or scs-curve-number`);let O;if(D===`green-ampt`){let e=f(E,[`hydraulicConductivity`,`wettingFrontSuctionHead`,`moistureDeficit`]);O={method:D,hydraulicConductivity:w(`hydraulicConductivity`,e.hydraulicConductivity),wettingFrontSuctionHead:w(`wettingFrontSuctionHead`,e.wettingFrontSuctionHead),moistureDeficit:w(`moistureDeficit`,e.moistureDeficit)}}else O={method:D,curveNumber:w(`curveNumber`,E.curveNumber)};e(h,d.state!=null,`state must supply an eventDepths view`);let k=f(d.state,[`eventDepths`]);e(h,d.output!=null,`output must supply three raster views, validity and status`);let A=f(d.output,[...X,`validity`,`status`]);e(h,A.status!=null,`output.status must supply iteration status views`),r(h,A.status,Y,e=>`output.status.${String(e)} is unsupported`);let j=f(A.status,Y),M={...A,status:j},N=[[`state.eventDepths`,k.eventDepths,`float32x4`,y],...X.map(e=>[`output.${e}`,M[e],`float32`,y]),[`output.validity`,M.validity,`uint32`,y],...Y.map(e=>[`output.status.${e}`,j[e],`uint32`,1])],F=new Map;for(let[e,t,r,a]of x)i(h,e,t,a),s(t,[r],`${h} ${e}`),F.set(n(t),e);for(let[t,n]of S)n.storage.kind===`texture`?(e(h,n.storage.view!=null,`${t}.storage.view must be a texture view`),p(`${h} ${t}`,n,g)):new u({id:`${h} ${t}`,metadata:g,bands:[n]});for(let[t,r,a,o]of N){i(h,t,r,o),s(r,[a],`${h} ${t}`),t===`state.eventDepths`&&e(h,!r.buffer.transient,`${t} must use a persistent (non-transient) graph buffer`);let c=n(r),l=F.get(c);e(h,l===void 0,`${t} must use a distinct physical buffer; conflicts with ${l}`),F.set(c,t)}this.estimatedCommandNodeCount=4+S.length+oe(y),c(h,this.estimatedCommandNodeCount),this.id=h,this.cellCount=y,this.inputPorts=x,this.inputBands=S,this.writablePorts=N,this.props={...d,grid:g,rainfall:T,model:O,state:k,output:M,maximumIterations:b},this.raster=new u({id:`${h}-output`,metadata:g,bands:X.map(e=>({id:e,format:`float32`,storage:{kind:`buffer`,values:M[e]},validity:M.validity}))})}getCommandNodes(e){let{id:n,props:r,cellCount:i}=this,a=[...this.inputPorts,...this.writablePorts],o=a.map(([,e])=>e);t(n,e,o);for(let[,t]of this.inputBands)h(n,e,t,[]);return ce(e,n,r,i,Object.fromEntries(a.map(([e,t])=>[e,t])))}},Z=64,Q=36,$=2304,ue=A({parameters:M,caption:`Color shows rainfall excess. Grey shows soil conductivity where rain soaks in.`,createInputs(){let e=new Uint32Array($),t=new Float32Array($);for(let n=0;n<$;n++){let r=(n%Z+.5)/Z,i=(Math.floor(n/Z)+.5)/Q,a=i-(.52+.18*Math.sin(2*Math.PI*r));t[n]=(1.7+4.6/(1+Math.exp(-a/.026)))*1e-6;let o=((r-.56)/.34)**2+((i-.39)/.36)**2;e[n]=Math.round(26+38*Math.exp(-o))}return{rain:e,conductivity:t}},build(e,t){let n=k({width:Z,height:Q,cellSize:30}),r=e.upload(`rainfall`,`uint32`,t.rain),i=e.upload(`conductivity`,`float32`,t.conductivity),a=e.allocate(`event-depths`,`float32x4`,$),o=new Float32Array(4*$),s=e.allocate(`settings`,`float32`,6),c=e.allocate(`rainfall-excess-rate`,`float32`,$),l=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new le({grid:n,rainfall:O(r.view,n,{id:`rainfall`,scale:.001/3600}),model:{method:`green-ampt`,hydraulicConductivity:O(i.view,n,{id:`conductivity`})},parameters:s.view,state:{eventDepths:a.view},output:{infiltrationRate:e.allocate(`infiltration-rate`,`float32`,$).view,cumulativeInfiltration:e.allocate(`cumulative-infiltration`,`float32`,$).view,rainfallExcessRate:c.view,validity:e.allocate(`validity`,`uint32`,$).view,status:{iterationCount:l(`iteration-count`),converged:l(`converged`),iterationLimitReached:l(`iteration-limit-reached`)}}})),{outputs:{conductivity:i,excess:c},update({timeStep:e,wettingFrontSuctionHead:t}){a.write(o),s.write(V({timeStep:e,wettingFrontSuctionHead:t,moistureDeficit:.25}))}}},interaction:j(M,{kind:`pad`,hint:`duration and suction`,x:`timeStep`,y:`wettingFrontSuctionHead`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`${e.timeStep} s · suction ${e.wettingFrontSuctionHead.toFixed(2)} m`})}),draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.conductivity,columns:Z,rows:Q,ramp:`grey`,range:[1e-6,7e-6],smoothing:!0},{layer:`raster`,values:e.excess,columns:Z,rows:Q,range:[0,115e-7],fade:!0,smoothing:!0}]});export{ue as default};