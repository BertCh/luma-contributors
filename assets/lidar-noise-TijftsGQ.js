import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,M as n,N as r,O as i,_ as a,j as o,n as s,v as c,w as l,x as u,y as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as f,n as p}from"./construction-snapshot-DoJVhTks.js";import{t as m}from"./gpu-scan-DYqXBYCv.js";import{b as h}from"./spatial-context-DmS4L1rK.js";import{a as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as _}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{n as v,t as y}from"./philox-random-CF1QEW4n.js";import{p as b}from"./wgsl-common-BKrfDSni.js";import{s as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as S}from"./define-run-CmSjKmXo.js";import{a as C}from"./pointer-overlay-BrluZLp7.js";import{s as w}from"./shape-segments-C12eHnty.js";import{Nh as T}from"./entry-preview-BpX85BBF.js";var E=`lidar-noise-model`,D=2**20,O=Math.floor(s/(3*Float32Array.BYTES_PER_ELEMENT)),k=D*8,A=Math.fround(1e-4),j=1e7,M=0xe8d4a51000,N=Math.fround(Math.PI/2),P={seed:0,beamHalfAngleRadians:1,rangeResolution:2,rangeSigmaIntercept:3,rangeSigmaSlope:4,intensityScale:5,incidenceDropout:6,reflectanceDropout:7,originX:8,originY:9,originZ:10};function F(t={}){let{seed:n=0,beamHalfAngleRadians:r=0,rangeResolution:i=0,rangeSigmaIntercept:o=0,rangeSigmaSlope:s=0,intensityScale:c=1,incidenceDropout:l=0,reflectanceDropout:d=0,scannerOrigin:f=[0,0,0]}=t;a(E,`seed`,n,0),u(E,`beamHalfAngleRadians`,r,0,N),u(E,`rangeResolution`,i,0,j),u(E,`rangeSigmaIntercept`,o,0,j),u(E,`rangeSigmaSlope`,s,0,1),u(E,`intensityScale`,c,0,M),u(E,`incidenceDropout`,l,0,1),u(E,`reflectanceDropout`,d,0,1),e(E,f?.length===3,`scannerOrigin must contain three coordinates`);let[p,m,h]=f;for(let[e,t]of[p,m,h].entries())u(E,`scannerOrigin[${e}]`,t,-1e7,j);let g=new Uint32Array(Float32Array.of(0,r,i,o,s,c,l,d,p,m,h).buffer);return g[P.seed]=n,g}var I=y.splatSimulateLiDAR.id,L=`GPULidarNoiseModel`,R=`
fn getLidarDirection(pulse: u32) -> vec3<f32> {
  let start = directionsOffset + pulse * 3u;
  return vec3<f32>(directions[start], directions[start + 1u], directions[start + 2u]);
}

fn getLidarDirectionScale(direction: vec3<f32>) -> f32 {
  let magnitude = abs(direction);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}
`,z=`
fn getLidarParameter(word: u32) -> f32 {
  return bitcast<f32>(parameters[parametersOffset + word]);
}
`;function B(e,t,n){let{id:r,pulseIds:i,directions:a,ranges:o,sampleAttributes:s,mask:c,parameters:l}=t,{counts:u,echoes:d}=n,f=P;return x(e,{id:`${r}-classify`,operation:L,variant:`sample-footprint`,invocationCount:i.length,bindings:[{name:`pulseIds`,view:i,type:`u32`,access:`read`},{name:`directions`,view:a,type:`f32`,access:`read`},{name:`ranges`,view:o,type:`f32`,access:`read`},{name:`sampleAttributes`,view:s,type:`f32`,access:`read`},...c?[{name:`mask`,view:c,type:`u32`,access:`read`}]:[],{name:`parameters`,view:l,type:`u32`,access:`read`},{name:`counts`,view:u,type:`u32`,access:`read_write`},{name:`echoes`,view:d,type:`f32`,access:`read_write`}],declarations:`
${v}
${_}
${b}
${R}
${z}
const SUB_RAY_COUNT = ${t.subRayCount}u;
const MAXIMUM_RETURNS = ${t.maximumReturns}u;
const MINIMUM_RANGE = ${A}f;
const MAXIMUM_CLEAN_RANGE = ${j}.0;

fn getLidarHitSurvival(hit: vec3<f32>, angleDropout: f32, materialDropout: f32) -> f32 {
  if (hit.y <= 0.0 || hit.z <= 0.0) {
    return 0.0;
  }
  let angleSurvival = (1.0 - angleDropout) + angleDropout * hit.y;
  let materialSurvival = (1.0 - materialDropout) + materialDropout * hit.z;
  return angleSurvival * materialSurvival;
}

fn getLidarScaledHitIntensity(hit: vec3<f32>, significand: f32) -> f32 {
  // Apply the gain's significand first so weak material factors do not underflow prematurely.
  return (significand / (hit.x * hit.x)) * max(hit.y, hit.z) * min(hit.y, hit.z);
}

fn isLidarEchoRetained(randomWord: u32, retention: f32) -> bool {
  if (retention <= 0.0) {
    return false;
  }
  if (retention >= 1.0) {
    return true;
  }
  // Count the uint32 words with word / 2^32 strictly below retention.
  return randomWord < u32(ceil(retention * 4294967296.0));
}
`,body:`
  counts[countsOffset + index] = 0u;
  let pulseId = pulseIds[pulseIdsOffset + index];
  let direction = getLidarDirection(index);
  if (pulseId == 0xffffffffu || !isFiniteValue(direction.x) ||
      !isFiniteValue(direction.y) || !isFiniteValue(direction.z) ||
      getLidarDirectionScale(direction) < 1.17549435e-38) {
    return;
  }

  let halfAngle = getLidarParameter(${f.beamHalfAngleRadians}u);
  var footprintCount = 0u;
  var hitCount = 0u;
  var hits: array<vec3<f32>, SUB_RAY_COUNT>;
  // Stable insertion sort within the bounded clean sub-rays of this pulse.
  for (var sample = 0u; sample < SUB_RAY_COUNT; sample++) {
    let row = index * SUB_RAY_COUNT + sample;
    let attributeStart = sampleAttributesOffset + row * 3u;
    let offAxisAngle = sampleAttributes[attributeStart + 2u];
    if (!isFiniteValue(offAxisAngle) || offAxisAngle < 0.0 || offAxisAngle > halfAngle) {
      continue;
    }
    footprintCount++;
    ${c?`if (mask[maskOffset + row] == 0u) { continue; }`:``}
    let cleanRange = ranges[rangesOffset + row];
    let incidenceCosine = sampleAttributes[attributeStart];
    let reflectance = sampleAttributes[attributeStart + 1u];
    if (!isFiniteValue(cleanRange) || cleanRange < MINIMUM_RANGE ||
        cleanRange > MAXIMUM_CLEAN_RANGE || !isFiniteValue(incidenceCosine) ||
        incidenceCosine < 0.0 || incidenceCosine > 1.0 || !isFiniteValue(reflectance) ||
        reflectance < 0.0 || reflectance > 1.0) {
      continue;
    }

    var insertion = hitCount;
    for (; insertion > 0u; insertion--) {
      let previous = hits[insertion - 1u];
      if (previous.x <= cleanRange) {
        break;
      }
      hits[insertion] = previous;
    }
    hits[insertion] = vec3<f32>(cleanRange, incidenceCosine, reflectance);
    hitCount++;
  }
  if (hitCount == 0u) {
    return;
  }

  let resolution = getLidarParameter(${f.rangeResolution}u);
  let sigmaIntercept = getLidarParameter(${f.rangeSigmaIntercept}u);
  let sigmaSlope = getLidarParameter(${f.rangeSigmaSlope}u);
  let intensityScaleWord = parameters[parametersOffset + ${f.intensityScale}u];
  if (intensityScaleWord == 0u || (intensityScaleWord & 0x80000000u) != 0u) {
    return;
  }
  var intensitySignificand: f32;
  var intensityExponent = 0;
  if (intensityScaleWord < 0x00800000u) {
    // Decode a positive subnormal as a normal significand before any float operations.
    let leadingBit = i32(firstLeadingBit(intensityScaleWord));
    intensitySignificand = ldexp(f32(intensityScaleWord), -leadingBit);
    intensityExponent = leadingBit - 149;
  } else {
    intensitySignificand = bitcast<f32>(intensityScaleWord);
  }
  let incidenceDropout = getLidarParameter(${f.incidenceDropout}u);
  let reflectanceDropout = getLidarParameter(${f.reflectanceDropout}u);
  let seed = parameters[parametersOffset + ${f.seed}u];

  var cursor = 0u;
  var returnCount = 0u;
  // Each iteration consumes at least one hit. Both loops are bounded by SUB_RAY_COUNT.
  for (var group = 0u; cursor < hitCount && returnCount < MAXIMUM_RETURNS; group++) {
    let start = cursor;
    let anchor = hits[start];
    let nearest = anchor.x;
    var rangeOffsetSum = 0.0;
    var intensitySum = getLidarScaledHitIntensity(anchor, intensitySignificand);
    var survivalSum = getLidarHitSurvival(anchor, incidenceDropout, reflectanceDropout);
    for (cursor = start + 1u; cursor < hitCount; cursor++) {
      let hit = hits[cursor];
      let gap = hit.x - nearest;
      if (gap > resolution ||
          (gap == resolution && getAdditionRoundingError(hit.x, -nearest, gap) > 0.0)) {
        break;
      }
      rangeOffsetSum += gap;
      intensitySum += getLidarScaledHitIntensity(hit, intensitySignificand);
      survivalSum += getLidarHitSurvival(hit, incidenceDropout, reflectanceDropout);
    }
    let groupSize = f32(cursor - start);
    let retention = survivalSum / groupSize;
    let words = philox4x32(
      vec4<u32>(pulseId, group, 1u, 0u),
      vec2<u32>(seed, ${I}u)
    );
    if (!isLidarEchoRetained(words.x, retention)) {
      continue;
    }

    let radius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.y)));
    let phaseFraction = philoxOpenUnitFloat(words.z);
    // Cosine is symmetric about pi. Folding stays within WGSL's guaranteed error interval.
    let phase = 6.283185307179586 * min(phaseFraction, 1.0 - phaseFraction);
    let meanRange = nearest + rangeOffsetSum / groupSize;
    let sigma = sigmaIntercept + sigmaSlope * meanRange;
    let noisyRange = max(MINIMUM_RANGE, meanRange + sigma * radius * cos(phase));
    var intensity = intensitySum / f32(footprintCount);
    if (intensityExponent < 0) {
      // Each ldexp uses a normal power of two, including for the smallest packed gain.
      intensity = ldexp(ldexp(intensity, intensityExponent + 126), -126);
    }
    let scratchRow = echoesOffset + 2u * (index * MAXIMUM_RETURNS + returnCount);
    echoes[scratchRow] = noisyRange;
    echoes[scratchRow + 1u] = intensity;
    returnCount++;
  }
  counts[countsOffset + index] = returnCount;
`})}function V(e,t,n){let{id:r,pulseIds:i,output:{ids:a,status:o}}=t;return x(e,{id:`${r}-cardinality`,operation:L,variant:`cardinality`,invocationCount:1,bindings:[...n?[{name:`counts`,view:n.counts,type:`u32`,access:`read`},{name:`offsets`,view:n.offsets,type:`u32`,access:`read`}]:[],{name:`countOutput`,view:o.count,type:`u32`,access:`read_write`},{name:`requiredCount`,view:o.requiredCount,type:`u32`,access:`read_write`},{name:`overflow`,view:o.overflow,type:`u32`,access:`read_write`},{name:`approximation`,view:o.approximation,type:`u32`,access:`read_write`}],declarations:`override OUTPUT_CAPACITY: u32;`,constants:{OUTPUT_CAPACITY:a.length},body:`
  let needed = ${n?`counts[countsOffset + ${i.length-1}u] + offsets[offsetsOffset + ${i.length-1}u]`:`0u`};
  countOutput[countOutputOffset] = min(needed, OUTPUT_CAPACITY);
  requiredCount[requiredCountOffset] = needed;
  overflow[overflowOffset] = select(0u, 1u, needed > OUTPUT_CAPACITY);
  approximation[approximationOffset] = 1u;
`})}function H(e,t){let{id:n,inputStatus:r,output:{status:i}}=t,a=Object.entries(r??{}).flatMap(([e,t])=>t?[{name:`input_${e}`,view:t,type:`u32`,access:`read`}]:[]),o=[`false`],s=[`false`];for(let{name:e}of a){let t=`${e}[${e}Offset]`;e===`input_overflow`||e===`input_candidateOverflow`?o.push(`${t} != 0u`):s.push(`${t} ${e===`input_complete`?`== 0u`:`!= 0u`}`)}return x(e,{id:`${n}-completeness`,operation:L,variant:`completeness`,invocationCount:1,bindings:[...a,{name:`overflow`,view:i.overflow,type:`u32`,access:`read`},{name:`candidateOverflow`,view:i.candidateOverflow,type:`u32`,access:`read_write`},{name:`complete`,view:i.complete,type:`u32`,access:`read_write`},...i.inputIncomplete?[{name:`inputIncomplete`,view:i.inputIncomplete,type:`u32`,access:`read_write`}]:[]],body:`
  let capacityLoss = ${o.join(` || `)};
  let incompleteInput = ${s.join(` || `)};
  candidateOverflow[candidateOverflowOffset] = select(0u, 1u, capacityLoss);
  complete[completeOffset] = select(0u, 1u, !capacityLoss && !incompleteInput && overflow[overflowOffset] == 0u);
  ${i.inputIncomplete?`inputIncomplete[inputIncompleteOffset] = select(0u, 1u, incompleteInput);`:``}
`})}function U(e,t,n){let{id:r,pulseIds:i,directions:a,parameters:o,maximumReturns:s,output:c}=t,{counts:l,offsets:u,echoes:d}=n,f=P,p=i.length,m=[{name:`counts`,view:l,type:`u32`,access:`read`},{name:`offsets`,view:u,type:`u32`,access:`read`}],h=`
  let start = offsets[offsetsOffset + index];
  if (start >= OUTPUT_CAPACITY) {
    return;
  }
  let returnCount = min(counts[countsOffset + index], OUTPUT_CAPACITY - start);
  if (returnCount == 0u) {
    return;
  }
`,g={OUTPUT_CAPACITY:c.ids.length};return[x(e,{id:`${r}-scatter-geometry`,operation:L,variant:`scatter-geometry`,invocationCount:p,bindings:[...m,{name:`echoes`,view:d,type:`f32`,access:`read`},{name:`directions`,view:a,type:`f32`,access:`read`},{name:`parameters`,view:o,type:`u32`,access:`read`},{name:`positions`,view:c.positions,type:`f32`,access:`read_write`},{name:`outputRanges`,view:c.ranges,type:`f32`,access:`read_write`},{name:`intensities`,view:c.intensities,type:`f32`,access:`read_write`}],declarations:`${R}${z}
override OUTPUT_CAPACITY: u32;
const MAXIMUM_RETURNS = ${s}u;`,constants:g,body:`${h}
  let direction = getLidarDirection(index);
  // WGSL only guarantees division accuracy through a divisor of 2^126.
  let boundedDirection = select(direction, direction * 0.25, getLidarDirectionScale(direction) > 0x1p126f);
  let unitDirection = normalize(boundedDirection / getLidarDirectionScale(boundedDirection));
  let origin = vec3<f32>(
    getLidarParameter(${f.originX}u),
    getLidarParameter(${f.originY}u),
    getLidarParameter(${f.originZ}u)
  );
  for (var slot = 0u; slot < returnCount; slot++) {
    let row = start + slot;
    let scratchRow = echoesOffset + 2u * (index * MAXIMUM_RETURNS + slot);
    let measuredRange = echoes[scratchRow];
    let position = origin + measuredRange * unitDirection;
    let positionStart = positionsOffset + 3u * row;
    positions[positionStart] = position.x;
    positions[positionStart + 1u] = position.y;
    positions[positionStart + 2u] = position.z;
    outputRanges[outputRangesOffset + row] = measuredRange;
    intensities[intensitiesOffset + row] = echoes[scratchRow + 1u];
  }
`}),x(e,{id:`${r}-scatter-identity`,operation:L,variant:`scatter-identity`,invocationCount:p,bindings:[...m,{name:`pulseIds`,view:i,type:`u32`,access:`read`},{name:`ids`,view:c.ids,type:`u32`,access:`read_write`},{name:`sourcePulseRows`,view:c.sourcePulseRows,type:`u32`,access:`read_write`},{name:`returnNumbers`,view:c.returnNumbers,type:`u32`,access:`read_write`}],declarations:`override OUTPUT_CAPACITY: u32;`,constants:g,body:`${h}
  let pulseId = pulseIds[pulseIdsOffset + index];
  for (var slot = 0u; slot < returnCount; slot++) {
    let row = start + slot;
    ids[idsOffset + row] = pulseId;
    sourcePulseRows[sourcePulseRowsOffset + row] = index;
    returnNumbers[returnNumbersOffset + row] = slot + 1u;
  }
`})]}var W={ids:`uint32`,positions:`float32x3`,ranges:`float32`,intensities:`float32`,sourcePulseRows:`uint32`,returnNumbers:`uint32`},G=[`candidateOverflow`,`overflow`,`unresolvedCount`,`complete`],K=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`complete`,`approximation`,`inputIncomplete`],q=class{id;spatialContext;estimatedCommandNodeCount;plan;views;constructor(t){let s=p(t,[`id`,`spatialContext`,`pulseIds`,`directions`,`ranges`,`sampleAttributes`,`mask`,`inputStatus`,`parameters`,`subRayCount`,`maximumReturns`,`output`]),u=s.id??`lidar-noise-model`;this.id=u,this.spatialContext=h(`${u} spatialContext`,s.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]});let{pulseIds:f,directions:m,ranges:g,sampleAttributes:_,mask:v,parameters:y,subRayCount:b,maximumReturns:x}=s;a(u,`subRayCount`,b,1,32),a(u,`maximumReturns`,x,1,Math.min(8,b)),o(f,[`uint32`],`${u} pulseIds`,u),a(u,`pulseIds.length`,f.length,0,D);let S=f.length*b;i(u,`pulseIds.length * subRayCount`,S,O),o(m,[`float32x3`],`${u} directions`,u),r(u,`directions`,m,f.length),o(g,[`float32`],`${u} ranges`,u),r(u,`ranges`,g,S),o(_,[`float32x3`],`${u} sampleAttributes`,u),r(u,`sampleAttributes`,_,S),v!==void 0&&(o(v,[`uint32`],`${u} mask`,u),r(u,`mask`,v,S)),o(y,[`uint32`],`${u} parameters`,u),r(u,`parameters`,y,11),e(u,s.inputStatus===void 0||s.inputStatus!==null&&typeof s.inputStatus==`object`,`inputStatus must contain named one-row uint32 views when supplied`),s.inputStatus!==void 0&&n(u,s.inputStatus,G,e=>`inputStatus.${String(e)} is not a supported status view (allowed: ${G.join(`, `)})`);let C=s.inputStatus===void 0?void 0:p(s.inputStatus,G),w={pulseIds:f,directions:m,ranges:g,sampleAttributes:_,mask:v,parameters:y};for(let e of G){let t=C?.[e];if(t===void 0)continue;let n=`inputStatus.${e}`;o(t,[`uint32`],`${u} ${n}`,u),r(u,n,t,1),w[n]=t}e(u,!!s.output,`output must contain packed destinations`);let T=p(s.output,[`ids`,`positions`,`ranges`,`intensities`,`sourcePulseRows`,`returnNumbers`,`status`]);e(u,!!T.status,`output.status must contain named one-row uint32 views`),n(u,T.status,K,e=>`output.status.${String(e)} is not a supported status view (allowed: ${K.join(`, `)})`);let E=p(T.status,K),A={...T,status:E};d(u,A);let j=A.ids.length;a(u,`output.ids.length`,j,0,k);let M={};for(let e of Object.keys(W)){let t=`output.${e}`,n=A[e];o(n,[W[e]],`${u} ${t}`,u),r(u,t,n,j),M[t]=n}for(let t of K){let n=`output.status.${t}`,i=E[t];i===void 0?e(u,t===`inputIncomplete`,`${n} must be one packed view`):(o(i,[`uint32`],`${u} ${n}`,u),r(u,n,i,1),M[n]=i)}l(u,M,w);let N={};for(let[e,t]of Object.entries(M))l(u,{[e]:t},N),N[e]=t;this.plan={id:u,pulseIds:f,directions:m,ranges:g,sampleAttributes:_,mask:v,inputStatus:C,parameters:y,subRayCount:b,maximumReturns:x,output:A},this.views={...w,...M},this.estimatedCommandNodeCount=f.length===0?2:11+(j===0?0:2),c(u,this.estimatedCommandNodeCount)}getCommandNodes(e){let n=this.plan,r=n.pulseIds.length;if(g(e,this.id,this.views),r===0)return[V(e,n,void 0),H(e,n)];let i=r*n.maximumReturns;t(e.device,this.id,`maximumReturns echo scratch`,i*2*Float32Array.BYTES_PER_ELEMENT,`reduce pulseIds.length or maximumReturns`);let a={counts:f(e,`${this.id}-counts`,`uint32`,r),offsets:f(e,`${this.id}-offsets`,`uint32`,r),echoes:f(e,`${this.id}-echoes`,`float32x2`,i)},o=new m({id:`${this.id}-scan`,input:a.counts,output:a.offsets});return[B(e,n,a),...o.getCommandNodes(e),V(e,n,a),H(e,n),...n.output.ids.length>0?U(e,n,a):[]]}},J=320,Y=11,X=2,Z=.35,Q=.71,$=S({parameters:T,caption:`Synthetic screen and wall in grey. Wider beams catch both surfaces at slat edges, producing a second return in a different color.`,createInputs({world:e,seed:t}){let n=[e.width/2,.14,0],r=Math.min(.8,Math.atan(e.width*.4/Q)),i=Z*Math.tan(r),a=Uint32Array.from({length:J},(e,t)=>t+1),o=new Float32Array(J*3),s=new Float32Array(J*Y),c=new Float32Array(s.length*3),l=new Float32Array(J*2);for(let e=0;e<J;e++){let t=(2*e/319-1)*r,a=Math.sin(t),u=Math.cos(t);o.set([a,u,0],e*3);for(let r=0;r<Y;r++){let o=(r-5)*.02,d=t+o,f=Math.cos(d),p=2.75*(Z*Math.tan(d)/i+1),m=p-Math.floor(p)<.52,h=(m?Z:Q)/f,g=e*Y+r;s[g]=h,c.set([f,m?.18:.73,Math.abs(o)],g*3),o===0&&l.set([n[0]+a*h,n[1]+u*h],e*2)}}return{seed:t,scannerOrigin:n,pulseIds:a,directions:o,ranges:s,sampleAttributes:c,cleanPoints:l}},build(e,t){let n=J*X,r=e.allocate(`calibration`,`uint32`,11),i=e.allocate(`positions`,`float32x3`,n),a=e.allocate(`return-numbers`,`uint32`,n),o=t=>e.allocate(t,`uint32`,1),s=o(`count`);e.graph.add(new q({pulseIds:e.upload(`pulse-ids`,`uint32`,t.pulseIds).view,directions:e.upload(`directions`,`float32x3`,t.directions).view,ranges:e.upload(`clean-ranges`,`float32`,t.ranges).view,sampleAttributes:e.upload(`sample-attributes`,`float32x3`,t.sampleAttributes).view,subRayCount:Y,maximumReturns:X,parameters:r.view,output:{ids:e.allocate(`ids`,`uint32`,n).view,positions:i.view,ranges:e.allocate(`noisy-ranges`,`float32`,n).view,intensities:e.allocate(`intensities`,`float32`,n).view,sourcePulseRows:e.allocate(`source-pulse-rows`,`uint32`,n).view,returnNumbers:a.view,status:{count:s.view,requiredCount:o(`required-count`).view,overflow:o(`overflow`).view,candidateOverflow:o(`candidate-overflow`).view,complete:o(`complete`).view,approximation:o(`approximation`).view}}}));let c=e.allocate(`display-positions`,`float32x2`,n);return w(e,{id:`lidar-return-display`,invocationCount:n,bindings:[{name:`positions`,buffer:i,access:`read`},{name:`count`,buffer:s,access:`read`},{name:`display`,buffer:c,access:`read_write`}],body:`var place = vec2f(-1e6);
if (index < count[countOffset]) {
  let offset = positionsOffset + index * 3u;
  place = vec2f(positions[offset], positions[offset + 1u]);
}
display[displayOffset + index * 2u] = place.x;
display[displayOffset + index * 2u + 1u] = place.y;`}),{outputs:{clean:e.upload(`clean-points`,`float32x2`,t.cleanPoints),display:c,returnNumbers:a},update:e=>r.write(F({seed:t.seed,scannerOrigin:t.scannerOrigin,rangeResolution:.24,beamHalfAngleRadians:e.beamHalfAngleRadians,rangeSigmaIntercept:e.rangeSigmaIntercept,reflectanceDropout:e.reflectanceDropout}))}},interaction:C(T,{kind:`pad`,hint:`adjust aperture and jitter`,x:`beamHalfAngleRadians`,y:`rangeSigmaIntercept`,decorate(e,t){return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`aperture ${e.beamHalfAngleRadians.toFixed(3)} rad · σ ${e.rangeSigmaIntercept.toFixed(3)}`}}}),draw:({outputs:e})=>[{layer:`dots`,positions:e.clean,context:!0,radius:2},{layer:`dots`,positions:e.display,values:e.returnNumbers,radius:2.5}]});export{$ as default};