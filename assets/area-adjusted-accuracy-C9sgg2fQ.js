import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n}from"./construction-snapshot-DoJVhTks.js";import{a as r,i}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as a,D as o,N as s,O as c,_ as l,j as u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as p}from"./classification-agreement-parameters-DlFS0JRE.js";import{t as m}from"./compensated-sum-wgsl-BN0GHFR_.js";import{b as h,d as g,s as _,u as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as y}from"./wgsl-common-BKrfDSni.js";import{n as b}from"./define-run-CmSjKmXo.js";import{B as x,R as S,V as C}from"./pointer-overlay-BrluZLp7.js";import{i as w,n as T,o as E}from"./text-fVlFSh6m.js";import{fg as D}from"./entry-preview-BpX85BBF.js";var O=2**-16,k=2**64,A=Object.freeze({pointEstimates:1,uncertainty:2}),j=`GPUAreaAdjustedAccuracy`;function M(e,t,n,r,i,a){let o=r.length,s=n**2,c=(n,r,i)=>h(e,`${t}-internal-${n}`,r,i),l=c(`stratum-cells`,`uint32`,o*s),u=c(`row-totals`,`uint32`,o*(n+1)),d=c(`input-evidence`,`uint32`,o*2),f=c(`stratum-state`,`uint32`,o*3),b=c(`survey-state`,`float32`,4),x=`
const CLASS_COUNT: u32 = ${n}u;
const MATRIX_SIZE: u32 = ${s}u;
const ROW_STRIDE: u32 = ${n+1}u;
const STRATUM_COUNT: u32 = ${o}u;
const EVIDENCE_STRIDE: u32 = 2u;
const STRATUM_STATE_STRIDE: u32 = 3u;
const MAXIMUM_SAMPLE_COUNT: u32 = ${p}u;
const INVALID_COUNT: u32 = ${p+1}u;
const UNSUPPLIED_COUNT: u32 = 0xffffffffu;
const POINT_ESTIMATES: u32 = ${A.pointEstimates}u;
const UNCERTAINTY: u32 = ${A.uncertainty}u;
`,S=r.map((r,i)=>{let{confusionMatrix:a,status:o}=r,s=o?.complete,c=o?.invalidCount,f=o?.validCount,p=a.format===`float32`?`
  let word = bitcast<u32>(inputCounts[inputCountsOffset + position]);
  if ((word & 0x7fffffffu) == 0u) { return 0u; }
  // This rejects negatives, fractions below one (including subnormals), infinity and NaN.
  if (word < bitcast<u32>(1.0f) || word > bitcast<u32>(f32(MAXIMUM_SAMPLE_COUNT))) {
    return INVALID_COUNT;
  }
  let countValue = bitcast<f32>(word);
  if (countValue != floor(countValue)) { return INVALID_COUNT; }
  return u32(countValue);
`:`
  return min(inputCounts[inputCountsOffset + position], INVALID_COUNT);
`;return _(e,{id:`${t}-ingest-${i}`,operation:j,workgroupSize:32,invocationCount:n+1,constants:{STRATUM_INDEX:i},bindings:[g(`inputCounts`,a),g(`stratumCells`,l,`read_write`),g(`rowTotals`,u,`read_write`),g(`inputEvidence`,d,`read_write`),...s?[g(`inputComplete`,s)]:[],...c?[g(`inputInvalidCount`,c)]:[],...f?[g(`inputValidCount`,f)]:[]],declarations:`${x}
override STRATUM_INDEX: u32;
fn readCount(position: u32) -> u32 {
  ${p}
}
`,body:`
  let diagonal = index == CLASS_COUNT;
  let matrixBase = stratumCellsOffset + STRATUM_INDEX * MATRIX_SIZE;
  var total = 0u;
  for (var mappedClass = 0u; mappedClass < CLASS_COUNT; mappedClass++) {
    let referenceClass = select(index, mappedClass, diagonal);
    let position = referenceClass * CLASS_COUNT + mappedClass;
    let countValue = readCount(position);
    if (!diagonal) { stratumCells[matrixBase + position] = countValue; }
    // Each cell is already capped at INVALID_COUNT. Saturate before the total is reused.
    total = min(total + countValue, INVALID_COUNT);
  }
  rowTotals[rowTotalsOffset + STRATUM_INDEX * ROW_STRIDE + index] = total;
  if (index == 0u) {
    let evidenceBase = inputEvidenceOffset + STRATUM_INDEX * EVIDENCE_STRIDE;
    let sourceIncomplete = ${s?`inputComplete[inputCompleteOffset] != 1u`:`false`} ||
      ${c?`inputInvalidCount[inputInvalidCountOffset] != 0u`:`false`};
    inputEvidence[evidenceBase] = u32(sourceIncomplete);
    inputEvidence[evidenceBase + 1u] = ${f?`min(inputValidCount[inputValidCountOffset], INVALID_COUNT)`:`UNSUPPLIED_COUNT`};
  }
`})});return S.push(_(e,{id:`${t}-check-strata`,operation:j,workgroupSize:32,invocationCount:o,bindings:[g(`rowTotals`,u),g(`inputEvidence`,d),g(`mappedAreas`,i),g(`stratumState`,f,`read_write`)],declarations:`${x}
const MINIMUM_POSITIVE_AREA: f32 = ${v(O)};
const MAXIMUM_AREA: f32 = ${v(k)};
`,body:`
  let rowBase = rowTotalsOffset + index * ROW_STRIDE;
  var sampleCount = 0u;
  for (var referenceClass = 0u; referenceClass < CLASS_COUNT; referenceClass++) {
    sampleCount = min(sampleCount + rowTotals[rowBase + referenceClass], INVALID_COUNT);
  }
  let areaWord = bitcast<u32>(mappedAreas[mappedAreasOffset + index]);
  let zeroArea = (areaWord & 0x7fffffffu) == 0u;
  let admissibleArea = zeroArea ||
    (areaWord >= bitcast<u32>(MINIMUM_POSITIVE_AREA) && areaWord <= bitcast<u32>(MAXIMUM_AREA));
  let evidenceBase = inputEvidenceOffset + index * EVIDENCE_STRIDE;
  let sourceIncomplete = inputEvidence[evidenceBase];
  let declaredCount = inputEvidence[evidenceBase + 1u];
  let usable = sampleCount <= MAXIMUM_SAMPLE_COUNT && admissibleArea &&
    (zeroArea == (sampleCount == 0u)) && sourceIncomplete == 0u &&
    (declaredCount == UNSUPPLIED_COUNT || declaredCount == sampleCount);
  let stateBase = stratumStateOffset + index * STRATUM_STATE_STRIDE;
  stratumState[stateBase] = sampleCount;
  stratumState[stateBase + 1u] = u32(!usable);
  stratumState[stateBase + 2u] = sourceIncomplete;
`}),_(e,{id:`${t}-summarize-design`,operation:j,workgroupSize:32,invocationCount:1,bindings:[g(`stratumState`,f),g(`mappedAreas`,i),g(`surveyState`,b,`read_write`)],declarations:x+m,body:`
  var areaSum = vec2<f32>(0.0);
  var invalidCount = 0u;
  var anySourceIncomplete = 0u;
  var hasSingleton = false;
  for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
    let stateBase = stratumStateOffset + stratum * STRATUM_STATE_STRIDE;
    let sampleCount = stratumState[stateBase];
    let unusable = stratumState[stateBase + 1u];
    invalidCount += unusable;
    anySourceIncomplete |= stratumState[stateBase + 2u];
    if (unusable == 0u && sampleCount > 0u) {
      addCompensated(&areaSum, mappedAreas[mappedAreasOffset + stratum]);
      hasSingleton = hasSingleton || sampleCount == 1u;
    }
  }
  let totalArea = getCompensated(areaSum);
  let usable = invalidCount == 0u && totalArea > 0.0;
  let validityBits = select(0u, POINT_ESTIMATES, usable) |
    select(0u, UNCERTAINTY, usable && !hasSingleton);
  surveyState[surveyStateOffset] = totalArea;
  surveyState[surveyStateOffset + 1u] = f32(invalidCount);
  surveyState[surveyStateOffset + 2u] = f32(anySourceIncomplete);
  surveyState[surveyStateOffset + 3u] = f32(validityBits);
`}),_(e,{id:`${t}-publish-area-proportions`,operation:j,workgroupSize:32,invocationCount:s,bindings:[g(`stratumCells`,l),g(`stratumState`,f),g(`surveyState`,b),g(`mappedAreas`,i),g(`areaProportions`,a.areaProportions,`read_write`)],declarations:x+y+m,body:`
  let destination = areaProportionsOffset + index;
  if ((u32(surveyState[surveyStateOffset + 3u]) & POINT_ESTIMATES) == 0u) {
    areaProportions[destination] = getNaN();
    return;
  }
  var cellArea = vec2<f32>(0.0);
  for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
    let sampleCount = stratumState[stratumStateOffset + stratum * STRATUM_STATE_STRIDE];
    if (sampleCount > 0u) {
      let cell = stratumCells[stratumCellsOffset + stratum * MATRIX_SIZE + index];
      let area = mappedAreas[mappedAreasOffset + stratum];
      addCompensated(&cellArea, area * (f32(cell) / f32(sampleCount)));
    }
  }
  areaProportions[destination] = getCompensated(cellArea) / surveyState[surveyStateOffset];
`}),_(e,{id:`${t}-publish-estimates`,operation:j,workgroupSize:32,invocationCount:n+1,bindings:[g(`rowTotals`,u),g(`stratumState`,f),g(`surveyState`,b),g(`mappedAreas`,i),g(`classProportions`,a.classProportions,`read_write`),g(`classAreas`,a.classAreas,`read_write`),g(`overallAccuracy`,a.overallAccuracy,`read_write`)],declarations:`${x}${y}${m}
fn makeEstimate(estimate: f32, standardError: f32, uncertainty: bool) -> vec4<f32> {
  if (!uncertainty) { return vec4<f32>(estimate, getNaN(), getNaN(), getNaN()); }
  let halfWidth = 1.96f * standardError;
  return vec4<f32>(estimate, standardError, estimate - halfWidth, estimate + halfWidth);
}
`,body:`
  let validityBits = u32(surveyState[surveyStateOffset + 3u]);
  let pointsAvailable = (validityBits & POINT_ESTIMATES) != 0u;
  let uncertainty = (validityBits & UNCERTAINTY) != 0u;
  let totalArea = surveyState[surveyStateOffset];
  var estimatedArea = getNaN();
  var areaStandardError = 0.0f;
  var proportion = getNaN();
  var proportionStandardError = 0.0f;
  if (pointsAvailable) {
    var areaSum = vec2<f32>(0.0);
    for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
      let sampleCount = stratumState[stratumStateOffset + stratum * STRATUM_STATE_STRIDE];
      if (sampleCount == 0u) { continue; }
      let countValue = rowTotals[rowTotalsOffset + stratum * ROW_STRIDE + index];
      let area = mappedAreas[mappedAreasOffset + stratum];
      let fraction = f32(countValue) / f32(sampleCount);
      addCompensated(&areaSum, area * fraction);
      if (uncertainty) {
        // Complement in integer space, preserving a small disagreement near the count cap.
        let complement = f32(sampleCount - countValue) / f32(sampleCount);
        let contribution = area * sqrt(fraction * complement / f32(sampleCount - 1u));
        // Combine independent stratum standard errors in quadrature without squaring raw areas.
        let larger = max(areaStandardError, contribution);
        if (larger > 0.0) {
          let ratio = min(areaStandardError, contribution) / larger;
          areaStandardError = larger * sqrt(1.0 + ratio * ratio);
        }
      }
    }
    estimatedArea = getCompensated(areaSum);
    proportion = estimatedArea / totalArea;
    proportionStandardError = areaStandardError / totalArea;
  }
  let proportionResult = makeEstimate(proportion, proportionStandardError, uncertainty);
  if (index == CLASS_COUNT) {
    ${N(`overallAccuracy`,`overallAccuracyOffset`,`proportionResult`)}
  } else {
    let areaResult = makeEstimate(estimatedArea, areaStandardError, uncertainty);
    ${N(`classProportions`,`classProportionsOffset + 4u * index`,`proportionResult`)}
    ${N(`classAreas`,`classAreasOffset + 4u * index`,`areaResult`)}
  }
`}),_(e,{id:`${t}-publish-status`,operation:j,workgroupSize:32,invocationCount:1,bindings:[g(`surveyState`,b),g(`validity`,a.validity,`read_write`),g(`complete`,a.status.complete,`read_write`),g(`invalidCount`,a.status.invalidCount,`read_write`),g(`inputIncomplete`,a.status.inputIncomplete,`read_write`),g(`approximation`,a.status.approximation,`read_write`)],declarations:x,body:`
  let validityBits = u32(surveyState[surveyStateOffset + 3u]);
  let uncertaintyAvailable = u32((validityBits & UNCERTAINTY) != 0u);
  validity[validityOffset] = validityBits;
  complete[completeOffset] = uncertaintyAvailable;
  invalidCount[invalidCountOffset] = u32(surveyState[surveyStateOffset + 1u]);
  inputIncomplete[inputIncompleteOffset] = u32(surveyState[surveyStateOffset + 2u]);
  approximation[approximationOffset] = uncertaintyAvailable;
`})),S}function N(e,t,n){return[`x`,`y`,`z`,`w`].map((r,i)=>`${e}[${t} + ${i}u] = ${n}.${r};`).join(`
    `)}var P=[`float32`,`uint32`],F=-2147483648,I=4294967294,L=[`classOrder`,`confusionMatrix`,`status`],R=[`complete`,`invalidCount`,`validCount`],z=[`complete`,`invalidCount`,`inputIncomplete`,`approximation`],B=[`areaProportions`,`classProportions`,`classAreas`,`overallAccuracy`,`validity`,`status`],V=class{id;classOrder;output;estimatedCommandNodeCount;strata;mappedAreas;inputViews;outputViews;constructor(r){let a=t(r,[`id`,`strata`,`mappedAreas`,`output`]),o=a.id??`area-adjusted-accuracy`;this.id=o,e(o,Array.isArray(a.strata),`strata must be an array`);let c=a.strata.length;l(o,`strata.length`,c,1,64);let p={mappedAreas:a.mappedAreas},m=Array.from({length:c},(n,r)=>{let i=`strata[${r}]`,c=a.strata[r];e(o,typeof c==`object`&&!!c,`${i} must supply one stratum object`);let{classOrder:d,confusionMatrix:f,status:m}=t(c,L);e(o,Array.isArray(d),`${i}.classOrder must be an array`);let h=d.length;l(o,`${i}.classOrder.length`,h,1,64);let g=Array.from({length:h},(e,t)=>{let n=d[t];return n===0?0:n});u(f,P,`${o} ${i}.confusionMatrix`,o),s(o,`${i}.confusionMatrix`,f,h**2),p[`${i}.confusionMatrix`]=f,e(o,m===void 0||typeof m==`object`&&!!m,`${i}.status must be an object of agreement evidence views`);let _=m===void 0?void 0:t(m,R);for(let e of R){let t=_?.[e];t!==void 0&&(H(o,`${i}.status.${e}`,t,`uint32`,1),p[`${i}.status.${e}`]=t)}return{classOrder:g,confusionMatrix:f,status:_}}),h=m[0].classOrder,g=new Set;for(let[t,n]of h.entries()){let r=`strata[0].classOrder[${t}]`;l(o,r,n,F,I),e(o,!g.has(n),`${r} must be a unique class label`),g.add(n)}for(let t=1;t<m.length;t++){let n=m[t].classOrder;e(o,n.length===h.length&&n.every((e,t)=>e===h[t]),`strata[${t}].classOrder must match strata[0].classOrder exactly`)}H(o,`mappedAreas`,a.mappedAreas,`float32`,c),this.classOrder=Object.freeze(h),this.strata=m,this.mappedAreas=a.mappedAreas,this.inputViews=p,e(o,a.output!==null&&typeof a.output==`object`,`output must supply the caller-owned result views as an object`);let{status:_,...v}=t(a.output,B);e(o,typeof _==`object`&&!!_,`output.status must supply the caller-owned status views as an object`);let y=n(o,_,z),b={},x=h.length;for(let[e,t,n]of[[`areaProportions`,`float32`,x**2],[`classProportions`,`float32x4`,x],[`classAreas`,`float32x4`,x],[`overallAccuracy`,`float32x4`,1],[`validity`,`uint32`,1]]){let r=`output.${e}`;H(o,r,v[e],t,n),b[r]=v[e]}for(let e of z){let t=`output.status.${e}`;H(o,t,y[e],`uint32`,1),b[t]=y[e]}f(o,b,p),i(o,b,{separateDispatches:!0}),i(o,{"output.classProportions":v.classProportions,"output.classAreas":v.classAreas,"output.overallAccuracy":v.overallAccuracy},{strictAlignedBindings:!0}),i(o,{"output.validity":v.validity,"output.status.complete":y.complete,"output.status.invalidCount":y.invalidCount,"output.status.inputIncomplete":y.inputIncomplete,"output.status.approximation":y.approximation},{strictAlignedBindings:!0}),this.output=Object.freeze({...v,status:y}),this.outputViews=b,this.estimatedCommandNodeCount=c+5,d(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,classOrder:n,strata:i,mappedAreas:s,output:l}=this;o(t,e,Object.values(this.inputViews)),r(e,t,{...this.inputViews,...this.outputViews});let{limits:u}=e.device;c(t,`kernel storage bindings`,7,u.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),c(t,`workgroupSize`,32,u.maxComputeWorkgroupSizeX,`maxComputeWorkgroupSizeX`),c(t,`workgroupSize`,32,u.maxComputeInvocationsPerWorkgroup,`maxComputeInvocationsPerWorkgroup`);for(let[r,o]of[[`stratumCells`,i.length*n.length**2],[`rowTotals`,i.length*(n.length+1)],[`inputEvidence`,i.length*2],[`stratumState`,i.length*3],[`surveyState`,4]]){let n=o*4;a(e.device,t,r,n,`reduce strata.length or classOrder.length`),c(t,`${r} byteLength`,n,u.maxBufferSize,`maxBufferSize`)}return M(e,t,n.length,i,s,l)}};function H(e,t,n,r,i){u(n,[r],`${e} ${t}`,e),s(e,t,n,i)}var U=[17,4],W=U.length,G=U.map(String),K=[.15,.26,.49,.78],q=[.59,.26,.95,.78],J=[-50,175];function Y(e,t,n){let[r,i,a,o]=E(e,q),s=(n-J[0])/(J[1]-J[0]);return[r+(t+.5)/W*(a-r),i+s*(o-i)]}var X=b({parameters:D,caption:`Synthetic survey with four observations in stratum 1 and three in stratum 2.`,createInputs:({world:e})=>({world:e}),build(e){let t=e.upload(`first-counts`,`float32`,Float32Array.of(1,1,0,2)),n=e.upload(`second-counts`,`uint32`,Uint32Array.of(1,1,1,0)),r=e.allocate(`mapped-areas`,`float32`,2),i=e.allocate(`area-proportions`,`float32`,W**2),a=e.allocate(`class-areas`,`float32x4`,W),o=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new V({strata:[t,n].map(({view:e})=>({classOrder:U,confusionMatrix:e})),mappedAreas:r.view,output:{areaProportions:i.view,classAreas:a.view,classProportions:e.allocate(`class-proportions`,`float32x4`,W).view,overallAccuracy:e.allocate(`overall-accuracy`,`float32x4`,1).view,validity:o(`validity`),status:{complete:o(`complete`),invalidCount:o(`invalid-count`),inputIncomplete:o(`input-incomplete`),approximation:o(`approximation`)}}})),{outputs:{areaProportions:i,classAreas:a},update:e=>r.write(Float32Array.of(e[`mappedAreas[0]`],e[`mappedAreas[1]`]))}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let i=await n(t.classAreas),a=new Float32Array(i.buffer,i.byteOffset,W*4),o=new Float32Array(W*2),s=new Float32Array(W*4);for(let t=0;t<W;t++){let n=t*4;o.set(Y(e.world,t,a[n]),t*2),s.set(Y(e.world,t,a[n+2]),n),s.set(Y(e.world,t,a[n+3]),n+2)}return{areas:a,estimates:r(`plot-estimates`,`float32x2`,o),intervals:r(`plot-intervals`,`float32x4`,s)}},interaction:{kind:`probe`,hint:`inspect weighted estimates`,rest:[.235,.35],resolveAfterRun:!0,resolve(e,{outputs:t,extra:n,world:r,peek:i}){if(e.unitX<.54){let n=E(r,K),{row:a,column:o,index:s}=x(W,W,n,e.x,e.y),c=C(W,W,n,o,a),l=i(t.areaProportions)?.[s];return{glyphs:[{shape:`crosshair`,at:c}],readout:l===void 0?`Reading area share…`:`Ref ${U[a]} / map ${U[o]} · ${(100*l).toFixed(1)}%`,spotlight:null}}let{u:a}=S(q,r,e.x,e.y),o=Math.min(W-1,Math.floor(a*W));if(!n)return{readout:`Reading class area…`};let[s,,c,l]=n.areas.subarray(o*4,o*4+4);return{glyphs:[{shape:`crosshair`,at:Y(r,o,s)}],readout:`${U[o]} · ${s.toFixed(1)} [${c.toFixed(1)}, ${l.toFixed(1)}]`,spotlight:null}}},draw:({outputs:e,extra:t,theme:n,world:r})=>{let i=w({rectangle:E(r,K),rows:G,columns:G,rowTitle:`Ref.`,columnTitle:`Mapped`}),{grid:a,...o}=T({rectangle:E(r,q),x:{categories:G},y:{range:J,ticks:[0,50,100,150],title:`Area (units)`}}),s=[...n.categories[0],1];return[{layer:`raster`,values:e.areaProportions,columns:W,rows:W,panel:K,range:[0,.5]},{layer:`text`,...i},{layer:`text`,...a},...t?[{layer:`lines`,segments:t.intervals,color:s},{layer:`dots`,positions:t.estimates,radius:6,color:s}]:[],{layer:`text`,...o}]}});export{X as default};