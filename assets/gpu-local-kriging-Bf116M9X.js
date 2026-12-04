import{n as e,r as t}from"./interpolation-view-validation-C5WhSIZb.js";import{n,t as r}from"./interpolation-neighborhood-loss-C4tVwHjt.js";import{t as i}from"./interpolation-construction-snapshot-DqTGU9hp.js";import{n as a,r as o}from"./analysis-validation-error-CvcPbFHS.js";import{d as s,n as c}from"./construction-snapshot-DoJVhTks.js";import{b as l,s as u}from"./spatial-context-DmS4L1rK.js";import{s as d,u as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p,r as m}from"./wgsl-common-BKrfDSni.js";import{t as h}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{C as g,D as _,N as v,O as y,_ as b,k as x,t as S,v as C,x as w}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as T}from"./gpu-prediction-utils-C-tbUrS-.js";import{i as E,n as D,r as O,t as k}from"./graph-chunk-groups-Dy8Uitqd.js";import{a as ee,i as A}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as j,l as M,u as N}from"./neighbor-search-kernels-iCBiohWU.js";import{n as P,r as F,t as I}from"./equilibrated-solve-wgsl-BSumuJHj.js";import{t as te}from"./conditional-simulation-block-kernel-B7UJpddP.js";import{a as L,i as ne,n as re,r as ie,t as R}from"./interpolation-sample-index-DcTGK2Bb.js";import{a as ae,l as z,n as B,r as V,t as H}from"./prediction-covariance-DcPzDAd4.js";import{rt as U}from"./dist-DkmyNt-b.js";function oe(e){return Math.ceil(e*e/4)*16+2*(Math.ceil(e/4)*16)+32}function se(e){return`
${F(e)}
var<workgroup> matrix: array<f32, ${e*e}>;
var<workgroup> right: array<f32, ${e}>;
var<workgroup> systemScale: array<f32, ${e}>;
var<workgroup> systemSize: u32;
var<workgroup> solveSucceeded: u32;
// Only lane zero reads and writes this diagnostic.
var<private> pivotRatio: f32;

fn equilibratePredictionSystem(size: u32) -> bool {
${I}
  return true;
}

fn solveTiledSystem(size: u32, lane: u32) -> bool {
  if (lane == 0u) {
    pivotRatio = 0.0;
    solveSucceeded = select(0u, 1u, equilibratePredictionSystem(size));
  }
  if (workgroupUniformLoad(&solveSucceeded) == 0u) { return false; }
  // This barrier keeps the next leader write from overlapping the uniform load on other lanes.
  workgroupBarrier();
  for (var row = lane; row < size; row += 256u) {
    let rowScale = systemScale[row];
    right[row] *= rowScale;
    for (var column = 0u; column < size; column++) {
      matrix[row * SYSTEM_CAPACITY + column] *= rowScale * systemScale[column];
    }
  }
  workgroupBarrier();
  var largestEntry = 0.0;
  var smallestPivot = 3.4028234663852886e38;
  var largestPivot = 0.0;
  if (lane == 0u) {
    var finiteEntries = true;
    for (var row = 0u; row < size; row++) {
      for (var column = 0u; column < size; column++) {
        let entry = matrix[row * SYSTEM_CAPACITY + column];
        finiteEntries = finiteEntries && isFiniteValue(entry);
        largestEntry = max(largestEntry, abs(entry));
      }
    }
    solveSucceeded = select(0u, 1u, finiteEntries);
  }
  if (workgroupUniformLoad(&solveSucceeded) == 0u) { return false; }
  workgroupBarrier();
  for (var column = 0u; column < size; column++) {
    let pivotBase = column * SYSTEM_CAPACITY;
    if (lane == 0u) {
      var pivotRow = column;
      for (var row = column + 1u; row < size; row++) {
        if (abs(matrix[row * SYSTEM_CAPACITY + column]) > abs(matrix[pivotRow * SYSTEM_CAPACITY + column])) {
          pivotRow = row;
        }
      }
      let pivotMagnitude = abs(matrix[pivotRow * SYSTEM_CAPACITY + column]);
      let usablePivot = isFiniteValue(pivotMagnitude) && pivotMagnitude > SYSTEM_PIVOT_TOLERANCE * largestEntry && pivotMagnitude > 0.0;
      solveSucceeded = select(0u, 1u, usablePivot);
      if (usablePivot) {
        smallestPivot = min(smallestPivot, pivotMagnitude);
        largestPivot = max(largestPivot, pivotMagnitude);
        if (pivotRow != column) {
          let swapBase = pivotRow * SYSTEM_CAPACITY;
          for (var entry = column; entry < size; entry++) {
            let held = matrix[pivotBase + entry];
            matrix[pivotBase + entry] = matrix[swapBase + entry];
            matrix[swapBase + entry] = held;
          }
          let held = right[column];
          right[column] = right[pivotRow];
          right[pivotRow] = held;
        }
      }
    }
    // Broadcast success after the pivot-row and RHS swap have been published.
    if (workgroupUniformLoad(&solveSucceeded) == 0u) { return false; }
    let pivot = matrix[pivotBase + column];
    let pivotRight = right[column];
    for (var row = column + 1u + lane; row < size; row += 256u) {
      let rowBase = row * SYSTEM_CAPACITY;
      let multiplier = matrix[rowBase + column] / pivot;
      right[row] -= multiplier * pivotRight;
      for (var entry = column + 1u; entry < size; entry++) {
        matrix[rowBase + entry] -= multiplier * matrix[pivotBase + entry];
      }
    }
    // The next pivot's scan reads every updated trailing row.
    workgroupBarrier();
  }
  if (lane == 0u) {
    pivotRatio = smallestPivot / largestPivot;
    solveSucceeded = select(0u, 1u, pivotRatio >= SYSTEM_PIVOT_RATIO_TOLERANCE);
    if (solveSucceeded != 0u) {
      for (var remaining = size; remaining > 0u; remaining--) {
        let row = remaining - 1u;
        let rowBase = row * SYSTEM_CAPACITY;
        var value = right[row];
        for (var column = row + 1u; column < size; column++) {
          value -= matrix[rowBase + column] * right[column];
        }
        right[row] = value / matrix[rowBase + row];
      }
      for (var row = 0u; row < size; row++) {
        right[row] *= systemScale[row];
        if (!isFiniteValue(right[row])) { solveSucceeded = 0u; }
      }
    }
  }
  return workgroupUniformLoad(&solveSucceeded) != 0u;
}
`}function W(e,t,n,r){let i=r?.destination??s(e,`${t}-covariance`,`float32`,n.values.length,U.STORAGE|U.COPY_DST);r&&v(t,`parameter upload destination`,i,n.values.length);let a=r?.sourceId??`${t}-covariance-source`;return{parameters:i,nodes:[{id:r?.nodeId??`${t}-upload-covariance`,type:`copy`,resources:[{buffer:i,usage:`copy-destination`}],workload:{operation:r?.operation??`GPULocalKriging`,commandCount:1,writeByteLength:n.values.byteLength},compile:({device:e})=>{let t=new S(e,{id:a,format:`float32`,length:n.values.length,values:n.values});return n.buffers.add(t),{encode:({commandEncoder:e,getBuffer:n})=>{e.copyBufferToBuffer({sourceBuffer:t.buffer,destinationBuffer:n(i),destinationOffset:i.byteOffset,size:i.length*Float32Array.BYTES_PER_ELEMENT})},destroy:()=>{n.buffers.delete(t),t.destroy()}}}}]}}function G(e,t){o(e,!!t&&typeof t==`object`,`coregionalizationFit must be a fit port`);let n=c(t,[`variableCount`,`structureCount`,`parameters`,`output`]);o(e,!!n.output&&typeof n.output==`object`,`coregionalizationFit.output must provide matrices and status`);let r=c(n.output,[`matrices`,`status`]);o(e,!!r.status&&typeof r.status==`object`,`coregionalizationFit.output.status must provide validity, converged and iterationLimitReached`);let i=c(r.status,[`validity`,`converged`,`iterationLimitReached`]);return Object.freeze({...n,output:Object.freeze({...r,status:i})})}function K(e,t,n){let{variableCount:r,structureCount:i}=n,a=r**2,o=4+4*i,c=s(e,`${t}-fit-covariance`,`float32`,B(i,r)),{validity:l,converged:u,iterationLimitReached:f}=n.output.status;return{parameters:c,node:d(e,{id:`${t}-fit-parameters`,operation:`GPULocalKriging`,variant:`fit-parameters`,invocationCount:1,bindings:[{name:`fitParameters`,view:n.parameters,type:`f32`,access:`read`},{name:`matrices`,view:n.output.matrices,type:`f32`,access:`read`},{name:`validity`,view:l,type:`u32`,access:`read`},{name:`converged`,view:u,type:`u32`,access:`read`},{name:`iterationLimitReached`,view:f,type:`u32`,access:`read`},{name:`predictionParameters`,view:c,type:`f32`,access:`read_write`}],declarations:`${p}
const STRUCTURE_COUNT: u32 = ${i}u;
const MATRIX_STRIDE: u32 = ${a}u;
const COEFFICIENT_OFFSET: u32 = ${o}u;`,body:`// A zero header makes every query reject the fit, even on replay after a valid fit.
predictionParameters[predictionParametersOffset] = 0.0;
if (validity[validityOffset] != 1u || converged[convergedOffset] != 1u ||
    iterationLimitReached[iterationLimitReachedOffset] != 0u) { return; }
var covarianceScale = 0.0;
for (var structure = 0u; structure < STRUCTURE_COUNT; structure++) {
  let fitBase = fitParametersOffset + 1u + 4u * structure;
  let predictionBase = predictionParametersOffset + 4u + 4u * structure;
  let modelCode = fitParameters[fitBase];
  let nugget = fitParameters[fitBase + 1u];
  let sill = fitParameters[fitBase + 2u];
  let range = fitParameters[fitBase + 3u];
  let totalSill = nugget + sill;
  if (!(modelCode >= 0.0 && modelCode <= 4.0 &&
        floor(modelCode) == modelCode) ||
      !(nugget >= 0.0 && sill >= 0.0 && totalSill > 0.0 && isFiniteValue(totalSill)) ||
      !(range > 0.0 && isFiniteValue(range))) { return; }
  predictionParameters[predictionBase] = modelCode;
  predictionParameters[predictionBase + 1u] = nugget;
  predictionParameters[predictionBase + 2u] = sill;
  predictionParameters[predictionBase + 3u] = range;
  var maximumCoefficient = 0.0;
  for (var entry = 0u; entry < MATRIX_STRIDE; entry++) {
    let coefficientIndex = structure * MATRIX_STRIDE + entry;
    let coefficient = matrices[matricesOffset + coefficientIndex];
    if (!isFiniteValue(coefficient)) { return; }
    maximumCoefficient = max(maximumCoefficient, abs(coefficient));
    predictionParameters[predictionParametersOffset + COEFFICIENT_OFFSET + coefficientIndex] = coefficient;
  }
  let structureScale = totalSill * maximumCoefficient;
  if (!isFiniteValue(structureScale)) { return; }
  covarianceScale = max(covarianceScale, structureScale);
}
predictionParameters[predictionParametersOffset + 1u] = 0.0;
predictionParameters[predictionParametersOffset + 2u] = 0.0;
predictionParameters[predictionParametersOffset + 3u] = 0.0;
predictionParameters[predictionParametersOffset] = select(covarianceScale, 1.0, covarianceScale == 0.0);`})}}var q=2048,ce=8,J=2**32,le=8,Y=32,X=-62,ue=2**X,Z=96,Q=2**Z,de=`fn sameSupportCoordinate(first: f32, second: f32) -> bool {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  return firstBits == secondBits || ((firstBits | secondBits) & 0x7fffffffu) == 0u;
}`,fe=`${h}
fn getKrigingDistanceCoordinate(value: f32) -> PlanarDistanceValue {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude < 0x00800000u) {
    // Decode the subnormal before performing any float arithmetic on it.
    let mantissa = f32(magnitude);
    return getPlanarDistanceValue(select(mantissa, -mantissa, (bits & 0x80000000u) != 0u), -149i);
  }
  return getPlanarDistanceValue(value, 0i);
}
fn getKrigingDistanceDifference(first: f32, second: f32) -> PlanarDistanceValue {
  return addPlanarDistanceValues(getKrigingDistanceCoordinate(first),
    negatePlanarDistanceValue(getKrigingDistanceCoordinate(second)));
}
fn getKrigingSearchDistance(first: vec2<f32>, second: vec2<f32>, scaled: bool) -> f32 {
  if (!scaled) { return distance(first, second); }
  if (sameSupportCoordinate(first.x, second.x) && sameSupportCoordinate(first.y, second.y)) { return 0.0; }
  let displacement = PlanarDistanceVector(getKrigingDistanceDifference(first.x, second.x),
    getKrigingDistanceDifference(first.y, second.y));
  let separation = getPlanarDistanceVectorLength(displacement);
  // Saturate distant candidates above every radius that uses this comparison.
  if (separation.exponent > ${X}i) { return ${f(ue*Q)}; }
  return ldexp(separation.significand, separation.exponent + ${Z}i);
}`,pe=`var hasPositiveSupport = false;
var supportsCoincide = true;
var coincidentPosition = vec2<f32>(0.0);`,me=`let weightBits = bitcast<u32>(weight);
if (weightBits > 0u && weightBits < 0x80000000u) {
  if (!hasPositiveSupport) { coincidentPosition = point; }
  supportsCoincide = supportsCoincide && sameSupportCoordinate(point.x, coincidentPosition.x) &&
    sameSupportCoordinate(point.y, coincidentPosition.y);
  hasPositiveSupport = true;
}`;function $(e){return Math.min(e+Math.max(e,le),256)}function he(e,t,n){return Math.max(0,Math.floor((e-t*8)/(n*4)))}var ge=Object.freeze({...u,measure:`distance`}),_e=class{id;estimatedCommandNodeCount;chunkPlan;props;neighborCount;solver;supportCount;driftCount;queryCount;variableCount;suppliedDrift;covarianceStructureCount;spatialContext;sampleIndex;covarianceParameters;get sampleIndexChunkQueryCount(){}constructor(r){let s=i(r,`coKrigingMean.coregionalization.coregionalizationFit.coregionalizationModels.covariance.covarianceStructureCount.driftCount.emptyNeighborhood.id.layout.means.mode.neighborCount.neighborhoodCapacity.neighborhoodOffsets.neighborhoods.neighborhoodWeights.neighborhoodStatus.observations.output.parameters.positions.queryDrift.sampleDrift.sampleIndex.searchRadius.solver.spatialContext.supportCount.supports.targetVariable.variableCount`.split(`.`),[`values`,`status`,`weights`]);this.id=s.id??`local-kriging`;let c=s.layout??`standard`;a(this.id,`layout`,c,H);let u=c===`extended`;o(this.id,!u||s.mode===`co-kriging`,`layout 'extended' requires mode 'co-kriging'`);let d=s.coregionalizationFit;o(this.id,d===void 0||u,`coregionalizationFit requires layout 'extended'`),o(this.id,d===void 0||s.parameters===void 0&&s.covariance===void 0&&s.coregionalization===void 0&&s.coregionalizationModels===void 0,`coregionalizationFit must be the only covariance source`),this.props=r=d===void 0?s:Object.freeze({...s,coregionalizationFit:G(this.id,d)});let f=r.coregionalizationFit;if(t({id:this.id,contributor:`GPULocalKriging`},r,{positions:{required:!0,viewType:`data`,formats:[`float32x2`]},observations:{required:!0,viewType:`data`,formats:[`float32x4`]},supports:{required:!0,viewType:`either`,formats:[`float32x2`,`float32x4`]},sampleDrift:{required:!1,viewType:`data`,formats:[`float32`,`float32x4`]},queryDrift:{required:!1,viewType:`either`,formats:[`float32`,`float32x4`]},neighborhoods:{required:!1,viewType:`data`,formats:[`uint32`]},neighborhoodOffsets:{required:!1,viewType:`data`,formats:[`uint32`]},parameters:{required:!1,viewType:`data`,formats:[`float32`]},"output.values":{required:!0,viewType:`either`,formats:[`float32x4`]},"output.status":{required:!0,viewType:`either`,formats:[`uint32`]},"output.weights":{required:!1,viewType:`either`,formats:[`float32`]}}),this.spatialContext=l(this.id,r.spatialContext,ge),this.neighborCount=r.neighborCount??16,this.supportCount=r.supportCount??1,this.variableCount=r.mode===`co-kriging`?r.variableCount??f?.variableCount??2:1,this.covarianceStructureCount=r.covarianceStructureCount??f?.structureCount??r.coregionalizationModels?.length??1,u&&(b(this.id,`variableCount`,this.variableCount,2,8),b(this.id,`covarianceStructureCount`,this.covarianceStructureCount,1,8),r.coregionalizationModels&&b(this.id,`coregionalizationModels.length`,r.coregionalizationModels.length,1,8),r.parameters)){let e=B(this.covarianceStructureCount,this.variableCount);o(this.id,r.parameters.length>=e,`parameters.length must be at least ${e} for the extended layout`)}if(f){o(this.id,f.variableCount===this.variableCount,`coregionalizationFit.variableCount must match variableCount`),o(this.id,f.structureCount===this.covarianceStructureCount,`coregionalizationFit.structureCount must match covarianceStructureCount`),t({id:this.id,contributor:`GPULocalKriging`},r,{"coregionalizationFit.parameters":{required:!0,viewType:`data`,formats:[`float32`]},"coregionalizationFit.output.matrices":{required:!0,viewType:`data`,formats:[`float32`]},"coregionalizationFit.output.status.validity":{required:!0,viewType:`data`,formats:[`uint32`]},"coregionalizationFit.output.status.converged":{required:!0,viewType:`data`,formats:[`uint32`]},"coregionalizationFit.output.status.iterationLimitReached":{required:!0,viewType:`data`,formats:[`uint32`]}});let e=1+4*this.covarianceStructureCount,n=this.covarianceStructureCount*this.variableCount**2;o(this.id,f.parameters.length>=e,`coregionalizationFit.parameters.length must be at least ${e}`),o(this.id,f.output.matrices.length>=n,`coregionalizationFit.output.matrices.length must be at least ${n}`);for(let[e,t]of Object.entries(f.output.status))o(this.id,t.length>=1,`coregionalizationFit.output.status.${e}.length must be at least 1`)}this.suppliedDrift=r.mode===`external-drift`||r.mode===`universal`&&!!(r.sampleDrift||r.queryDrift),this.driftCount=this.suppliedDrift?r.driftCount??1:r.mode===`co-kriging`&&r.coKrigingMean===`ordinary`?this.variableCount:r.mode===`universal`?3:r.mode===`ordinary`?1:r.mode===`external-drift`?r.driftCount??1:0,this.queryCount=r.supports.length/this.supportCount,this.solver=r.solver??`private`,o(this.id,this.solver===`private`||this.solver===`tiled`,`solver must be 'private' or 'tiled'`),b(this.id,`neighborCount`,this.neighborCount,1,this.solver===`tiled`?48:32),b(this.id,`supportCount`,this.supportCount,1,64),b(this.id,`queryCount`,this.queryCount,0),r.searchRadius!==void 0&&r.searchRadius!==1/0&&x(this.id,`searchRadius`,r.searchRadius);for(let[e,t]of(r.means??[]).entries())w(this.id,`means[${e}]`,t);r.neighborhoods&&!r.neighborhoodOffsets&&b(this.id,`neighborhoodCapacity`,r.neighborhoodCapacity??0),f||r.parameters||r.mode===`co-kriging`&&r.coregionalizationModels||(o(this.id,!!r.covariance,`covariance or parameters must be supplied (or coregionalizationModels in co-kriging mode)`),z(r.covariance,this.id)),o(this.id,!(!u&&r.parameters&&(r.parameters.format!==`float32`||!Number.isInteger(this.covarianceStructureCount)||this.covarianceStructureCount<1||this.covarianceStructureCount>4||r.mode!==`co-kriging`&&this.covarianceStructureCount!==1||r.parameters.length<B(this.covarianceStructureCount,this.variableCount))),`parameters must be float32 with getGPULocalKrigingParameterLength(structureCount, variableCount) elements; covarianceStructureCount must be an integer in [1, 4] and equal 1 outside co-kriging`),o(this.id,!(this.driftCount<0||this.driftCount>8||!Number.isInteger(this.driftCount)||r.positions.length!==r.observations.length||r.output.values.length<this.queryCount||r.output.status.length<this.queryCount||r.output.weights&&r.output.weights.length<this.queryCount*this.neighborCount),`driftCount must be an integer in [0, 8]; observations.length must equal positions.length; output.values/status must cover queryCount and output.weights must cover queryCount * neighborCount`),o(this.id,!(r.neighborhoodOffsets&&(!r.neighborhoods||r.neighborhoodOffsets.length!==this.queryCount+1)||r.neighborhoods&&!r.neighborhoodOffsets&&r.neighborhoods.length!==this.queryCount*(r.neighborhoodCapacity??0)),`neighborhoodOffsets requires neighborhoods and queryCount + 1 rows; fixed neighborhoods.length must equal queryCount * neighborhoodCapacity`),o(this.id,!(![`simple`,`ordinary`,`universal`,`external-drift`,`co-kriging`].includes(r.mode)||!(r.searchRadius===void 0||r.searchRadius>0)),`mode must be simple, ordinary, universal, external-drift or co-kriging; searchRadius must be positive when supplied`),o(this.id,!(this.suppliedDrift&&(!r.sampleDrift||!r.queryDrift||r.sampleDrift.length!==r.positions.length*(r.sampleDrift.format===`float32`?this.driftCount:1)||r.queryDrift.length!==this.queryCount*(r.queryDrift.format===`float32`?this.driftCount:1)||this.driftCount>4&&(r.sampleDrift.format!==`float32`||r.queryDrift.format!==`float32`)||this.driftCount<1)),`sampleDrift and queryDrift must provide driftCount columns per sample/query; driftCount must be in [1, 8], with scalar float32 required above 4 columns`),o(this.id,!(r.mode===`co-kriging`&&!f&&!r.parameters&&!r.coregionalization&&!r.coregionalizationModels),`co-kriging requires parameters, coregionalization or coregionalizationModels with PSD loading factors`),o(this.id,!![...r.means??[0,0],...r.coregionalization??[1,0,0,1]].every(Number.isFinite),`means and coregionalization entries must be finite`);let p=r.coregionalizationModels;o(this.id,!(this.variableCount<(r.mode===`co-kriging`?2:1)||!u&&this.variableCount>4||!Number.isInteger(this.variableCount)||!Number.isInteger(r.targetVariable??0)||(r.targetVariable??0)<0||(r.targetVariable??0)>=this.variableCount||r.means&&r.means.length<this.variableCount||r.coKrigingMean&&![`known`,`ordinary`].includes(r.coKrigingMean)||r.mode===`co-kriging`&&this.variableCount!==2&&!p&&!f&&!r.parameters||!u&&p&&(p.length<1||p.length>4)),u?`targetVariable must be an integer in [0, variableCount); means must cover variableCount; coKrigingMean must be known or ordinary; above 2 variables supply parameters, coregionalizationFit or coregionalizationModels`:`variableCount must be an integer in [2, 4] for co-kriging or 1 otherwise; targetVariable must be an integer in [0, variableCount); means must cover variableCount; coKrigingMean must be known or ordinary; 1..4 coregionalizationModels are required above 2 variables without parameters`);for(let e of p??[])z(e.covariance,this.id),o(this.id,!(e.loadings.length!==this.variableCount**2||!e.loadings.every(Number.isFinite)),`coregionalizationModels.loadings must contain variableCount squared finite entries`);let m=r.emptyNeighborhood??`insufficient`;o(this.id,[`insufficient`,`prior`].includes(m),`emptyNeighborhood must be 'insufficient' or 'prior'`),o(this.id,m===`insufficient`||r.mode===`simple`,`emptyNeighborhood 'prior' needs mode 'simple' (only a known mean has a prior prediction)`);let h=r.sampleIndex??`auto`;o(this.id,[`auto`,`brute-force`,`grid`].includes(h),`sampleIndex must be 'auto', 'brute-force' or 'grid'`),o(this.id,!(r.neighborhoods&&h===`grid`),`sampleIndex 'grid' needs neighborhoods to be omitted`);let g=r.positions.length;if(r.neighborhoods)this.sampleIndex=`supplied`;else if(h===`brute-force`)y(this.id,`sampleIndex 'brute-force' work (samples times queries)`,g*this.queryCount,J),this.sampleIndex=`brute-force`;else{let e=g*this.queryCount,t=g<=4096&&e<=J,n=r.positions.buffer.graph.device.limits.maxStorageBufferBindingSize,i=g>0&&this.queryCount>0&&g*12<=n&&he(n,g,$(this.neighborCount))>0;this.sampleIndex=h===`grid`||!t&&i?`grid`:`brute-force`,o(this.id,this.sampleIndex!==`grid`||g>0&&this.queryCount>0,`sampleIndex 'grid' needs at least one sample and one query`),this.sampleIndex===`brute-force`&&h===`auto`&&y(this.id,`sampleIndex 'auto' scan work (samples times queries) where the grid does not fit`,e,J),this.sampleIndexChunkQueryCount!==void 0&&b(this.id,`sampleIndexChunkQueryCount`,this.sampleIndexChunkQueryCount,1)}this.chunkPlan=D({id:this.id,contributor:`GPULocalKriging`},{view:r.supports,rowsPerQuery:this.supportCount},{supports:{view:r.supports,rowsPerQuery:this.supportCount},results:{view:r.output.values,allowPackedCapacity:!0},statuses:{view:r.output.status,allowPackedCapacity:!0},weights:r.output.weights?{view:r.output.weights,rowsPerQuery:this.neighborCount,allowPackedCapacity:!0}:void 0,queryDrift:this.suppliedDrift&&r.queryDrift?{view:r.queryDrift,rowsPerQuery:r.queryDrift.format===`float32`?this.driftCount:1}:void 0});let _=n(this.id,r),v={...Object.fromEntries(_.map((e,t)=>[`neighborhoodLoss${t}`,e])),positions:r.positions,observations:r.observations,sampleDrift:r.sampleDrift,neighborhoods:r.neighborhoods,neighborhoodOffsets:r.neighborhoodOffsets,parameters:r.parameters};A(this.id,r.output),e(this.id,Object.values(r.output),[...Object.values(v),...f?[f.parameters,f.output.matrices,...Object.values(f.output.status)]:[],r.supports,r.queryDrift]);let S=r.positions.buffer.graph,T=this.solver===`tiled`?q:1/0,E=Math.max(1,Math.min(this.sampleIndexChunkQueryCount??1/0,T,he(S.device.limits.maxStorageBufferBindingSize,g,$(this.neighborCount)))),O=this.sampleIndex===`grid`?this.chunkPlan.chunks.reduce((e,t)=>e+Math.ceil(t.length/E)*2,0):this.chunkPlan.chunks.reduce((e,t)=>e+Math.ceil(t.length/Math.min(T,Math.max(t.length,1))),0);this.estimatedCommandNodeCount=R+O+(f?2:0)+_.length*this.chunkPlan.nonemptyChunkCount,C(this.id,this.estimatedCommandNodeCount),!r.parameters&&!f&&(this.covarianceParameters={values:V({covariance:r.covariance,...r.mode===`co-kriging`?{coregionalization:r.coregionalization,coregionalizationModels:r.coregionalizationModels,layout:c,variableCount:this.variableCount}:{}}),buffers:new Set},o(this.id,this.covarianceParameters.values.length===B(this.covarianceStructureCount,this.variableCount),`covarianceStructureCount must match the initial covariance structures`))}setCovariance(e){let t=this.covarianceParameters;o(this.id,!!t,`setCovariance requires convenience covariance props`);let n=this.props.layout??`standard`,r=i(e,[`layout`,`covariance`,`coregionalization`,`coregionalizationModels`,`variableCount`],[]);o(this.id,r.layout===void 0||r.layout===n,`setCovariance must preserve layout`);let a=r.coregionalizationModels?.length??1,s=r.variableCount??(r.coregionalization||r.coregionalizationModels?2:1);o(this.id,a===this.covarianceStructureCount&&s===this.variableCount,`setCovariance must preserve covarianceStructureCount and variableCount`);let c=V({...r,layout:n});t.values=c;for(let e of t.buffers)e.write(c)}getCommandNodes(e){let{props:t,id:i,driftCount:a}=this,c=t.coregionalizationFit,l=c?{"coregionalizationFit.parameters":c.parameters,"coregionalizationFit.output.matrices":c.output.matrices,"coregionalizationFit.output.status.validity":c.output.status.validity,"coregionalizationFit.output.status.converged":c.output.status.converged,"coregionalizationFit.output.status.iterationLimitReached":c.output.status.iterationLimitReached}:{};ee(e,i,{positions:t.positions,observations:t.observations,supports:t.supports,sampleDrift:t.sampleDrift,queryDrift:t.queryDrift,neighborhoods:t.neighborhoods,neighborhoodOffsets:t.neighborhoodOffsets,parameters:t.parameters,...l,...t.output}),c&&_(i,e,Object.values(l));let u=6+(this.suppliedDrift?2:0)+(t.neighborhoods&&this.sampleIndex!==`grid`?1:0)+ +!!t.neighborhoodOffsets+ +!!t.output.weights,f=Math.min(e.device.limits.maxStorageBuffersPerShaderStage,this.solver===`tiled`?ce:1/0),p=!!(this.covarianceParameters||c)&&u>f;this.solver===`tiled`&&y(i,`solver 'tiled' storage bindings`,u-Number(p),f),E(e,i,u-Number(p),this.solver===`tiled`?256:Y),this.solver===`tiled`&&y(i,`solver 'tiled' workgroup storage byteLength`,oe(this.neighborCount+a),e.device.limits.maxComputeWorkgroupStorageSize);let m=t.observations.length*4,h=c?B(this.covarianceStructureCount,this.variableCount):t.parameters?.length??this.covarianceParameters.values.length,v=m+h;g(e.device,i,`covariance parameters`,h*4,`reduce covarianceStructureCount`),p&&g(e.device,i,`observations plus covariance`,v*4,`reduce the sample count`);let b=t.positions.length,x=$(this.neighborCount),S=he(e.device.limits.maxStorageBufferBindingSize,b,x),C=this.chunkPlan.chunks.reduce((e,t)=>Math.max(e,t.length),0),w=Math.min(C,this.sampleIndexChunkQueryCount??1/0,S,this.solver===`tiled`?q:1/0);if(this.sampleIndex===`grid`){o(i,w>0,`sampleIndex 'grid' candidate binding must hold at least one query and the packed sample positions`);let t=Math.max(1,Math.ceil(Math.sqrt(b/2)));for(let[n,r]of Object.entries({gridPositions:b*8,sortedTargets:b*12,cellOffsets:(t*t+1)*4,candidateRows:w*x*4+b*8,gridParameters:48}))g(e.device,i,n,r,`reduce the packed sample count or query chunk size`)}let T=t.sampleDrift?.format===`float32`?a:4,D=`fn isUsableSample(sampleIndex: u32) -> bool {
  let observation = read_observations(sampleIndex);
  let position = read_positions(sampleIndex);
  if (!(observation.w > 0.0) || !isFiniteValue(observation.x) || !isFiniteValue(observation.y) || observation.y < 0.0 || !isFiniteValue(position.x) || !isFiniteValue(position.y)) { return false; }
  ${t.mode===`co-kriging`?`if (!isFiniteValue(observation.z) || observation.z < 0.0 || observation.z >= ${this.variableCount}.0 || floor(observation.z) != observation.z) { return false; }`:``}
  ${this.suppliedDrift?`for (var column = 0u; column < ${a}u; column++) { if (!isFiniteValue(sampleDrift[sampleDriftOffset + sampleIndex * ${T}u + column])) { return false; } }`:``}
  return true;
}`,k=this.covarianceParameters?W(e,i,this.covarianceParameters):void 0,A=c?K(e,i,c):void 0,j=t.parameters??A?.parameters??k.parameters,M=A?[A.node]:[...k?.nodes??[]],N;p&&(N=s(e,`${i}-observations-covariance`,`float32`,v),M.push(d(e,{id:`${i}-pack-observations-covariance`,operation:`GPULocalKriging`,variant:`pack-observations-covariance`,invocationCount:v,bindings:[{name:`observations`,view:t.observations,type:`f32`,access:`read`},{name:`parameters`,view:j,type:`f32`,access:`read`},{name:`packed`,view:N,type:`f32`,access:`read_write`}],body:`if (index < ${m}u) { packed[packedOffset + index] = observations[observationsOffset + index]; }
else { packed[packedOffset + index] = parameters[parametersOffset + index - ${m}u]; }`})));let P=this.sampleIndex===`grid`?this.getSampleIndexNodes(e,D,w):void 0;P&&M.push(...P.nodes);let F=0;for(let n of this.chunkPlan.chunks){let r=P?w:this.solver===`tiled`?q:Math.max(n.length,1);for(let o=0;o<n.length;o+=r){let s=Math.min(r,n.length-o),c=(t,r)=>n.views[t]?O(e,n.views[t],o*r,s*r):void 0,l={...t,supports:c(`supports`,this.supportCount),queryDrift:c(`queryDrift`,t.queryDrift?.format===`float32`?a:1),output:{values:c(`results`,1),status:c(`statuses`,1),weights:c(`weights`,this.neighborCount)}},u=F===0?i:`${i}-chunk-${F}`;P&&M.push(this.getGridCandidateNode(e,l,P,`${u}-candidates`)),M.push(this.getKrigingKernelNode(e,D,j,N,P?{nodeId:u,candidateCapacity:x,candidates:P.candidates}:void 0,l,n.rowBase+o)),F++}}let I=n(i,t);for(let t of this.chunkPlan.chunks)t.length>0&&M.push(...r(e,`${i}-chunk-${t.chunkIndex}`,I,{values:t.views.results,status:t.views.statuses,weights:t.views.weights},t.length));return M}getKrigingKernelNode(e,t,n,r,i,a,o=0){let{id:s,neighborCount:c,supportCount:l,driftCount:u}=this,d=this.solver===`tiled`,h=a??this.props,g=h.supports.length/l,v=h.sampleDrift?.format===`float32`?u:4,y=h.queryDrift?.format===`float32`?u:4,b=i?i.candidates:h.neighborhoods,x=h.neighborhoodOffsets,S=i?i.candidateCapacity:h.neighborhoodCapacity,C=[...i?[]:[{name:`positions`,view:h.positions,type:`f32`,access:`read`}],{name:`observations`,view:r??h.observations,type:`f32`,access:`read`},{name:`supports`,view:h.supports,type:`f32`,access:`read`},{name:`results`,view:h.output.values,type:`f32`,access:`read_write`},{name:`statuses`,view:h.output.status,type:`u32`,access:`read_write`}];this.suppliedDrift&&C.push({name:`sampleDrift`,view:h.sampleDrift,type:`f32`,access:`read`},{name:`queryDrift`,view:h.queryDrift,type:`f32`,access:`read`}),x&&C.push({name:`neighborhoodOffsets`,view:x,type:`u32`,access:`read`}),b&&C.push({name:`neighborhoods`,view:b,type:`u32`,access:`read`}),r||C.push({name:`params`,view:n,type:`f32`,access:`read`}),h.output.weights&&C.push({name:`weights`,view:h.output.weights,type:`f32`,access:`read_write`}),_(s,e,C.map(e=>e.view));let w=h.mode===`co-kriging`?h.targetVariable??0:0,E=h.means??Array.from({length:this.variableCount},()=>0),D=h.mode===`co-kriging`&&!this.suppliedDrift&&u>0,O=D?`var driftColumns: array<u32, ${u}>;
var driftColumnCount = 0u;
for (var variable = 0u; variable < DRIFT_COUNT; variable++) {
  var present = variable == TARGET_VARIABLE;
  for (var row = 0u; row < retained; row++) {
    if (u32(read_observations(neighbors[row]).z) == variable) { present = true; break; }
  }
  if (present) { driftColumns[driftColumnCount] = variable; driftColumnCount++; }
}`:`let driftColumnCount = DRIFT_COUNT;`,ee=this.suppliedDrift?`sampleDrift[sampleDriftOffset + neighbors[row] * ${v}u + column]`:h.mode===`co-kriging`?`select(0.0, 1.0, u32(observation.z) == ${D?`driftColumns[column]`:`column`})`:h.mode===`universal`?`select((read_positions(neighbors[row]) - center)[min(column - 1u, 1u)] / coordinateScale, 1.0, column == 0u)`:`1.0`,A=this.suppliedDrift?`queryDrift[queryDriftOffset + index * ${y}u + column]`:h.mode===`co-kriging`?`select(0.0, 1.0, TARGET_VARIABLE == ${D?`driftColumns[column]`:`column`})`:`select(0.0, 1.0, column == 0u)`,j=r?`(observationsOffset + ${h.observations.length*4}u)`:`paramsOffset`,M=r?`observations`:`params`,N=h.layout===`extended`,F=ae(this.covarianceStructureCount,this.variableCount,{extended:N,readCoefficientsFromStorage:N&&!d}).replace(/\bparamsOffset\b/g,j).replace(/\bparams\b/g,M),I=Number.isFinite(h.searchRadius),L=I&&Math.fround(h.searchRadius)<ue,re=f(I?h.searchRadius:3402823e32),R=L?`admissionRadius`:`SEARCH_RADIUS`,z=e=>L?`getKrigingSearchDistance(position, ${e}, useScaledRadius)`:`distance(position, ${e})`,B=(e,t=!1)=>`if (sampleIndex < SAMPLE_COUNT && isUsableSample(sampleIndex)) {
  let position = read_positions(sampleIndex);
  let separation = ${z(`center`)};
  ${e&&t?`var indexSeparation = separation;`:``}
  ${e?`if (checkRadiusAdmission) {
    let coincidentSeparation = ${z(`coincidentPosition`)};
    ${t?`indexSeparation = coincidentSeparation;`:``}
    if ((separation <= ${R}) != (coincidentSeparation <= ${R})) {
      radiusAdmissionChanged = true;
    }
  }`:``}
  ${t?`farthestCandidate = max(farthestCandidate, ${e?`indexSeparation`:`separation`});`:``}
  if (separation <= ${R}) {
    var insertion = retained;
    for (var neighbor = 0u; neighbor < retained; neighbor++) { if (separation < distances[neighbor] || (separation == distances[neighbor] && sampleIndex < neighbors[neighbor])) { insertion = neighbor; break; } }
    if (insertion < NEIGHBOR_COUNT) {
      var shift = min(retained, NEIGHBOR_COUNT - 1u);
      loop { if (shift <= insertion) { break; } neighbors[shift] = neighbors[shift - 1u]; distances[shift] = distances[shift - 1u]; shift--; }
      neighbors[insertion] = sampleIndex; distances[insertion] = separation; retained = min(retained + 1u, NEIGHBOR_COUNT);
    }
  }
}`,V=`var exactPredictionRow = retained;
var positiveCount = 0u;
var allPositiveCoincide = true;
var supportPosition = vec2<f32>(0.0);
for (var support = 0u; support < SUPPORT_COUNT; support++) {
  let supportValue = read_supports(index * SUPPORT_COUNT + support);
  let weight = ${h.supports.format===`float32x4`?`supportValue.z`:`1.0`};
  if ((bitcast<u32>(weight) & 0x7fffffffu) != 0u) {
    if (positiveCount == 0u) { supportPosition = supportValue.xy; }
    allPositiveCoincide = allPositiveCoincide &&
      supportValue.x == supportPosition.x && supportValue.y == supportPosition.y;
    positiveCount++;
  }
}`,H=d?`right`:`solution`,U=`prediction += ${H}[row] * (observation.x - MEANS[${h.mode===`co-kriging`?`u32(observation.z)`:`0u`}]);`,oe=u>0?`prediction += ${H}[row] * observation.x;`:`// Keep ordinary centering when the observed value and mean are of comparable magnitude.
  // A mean 2^16 times larger leaves at most eight significant float32 bits in the observation.
  let largeMean = abs(observation.x) < abs(MEANS[TARGET_VARIABLE]) * 0.0000152587890625;
  if (allPositiveCoincide && positiveCount > 0u && observation.y == 0.0${h.mode===`co-kriging`?` && u32(observation.z) == TARGET_VARIABLE`:``} &&
      (largeMean || (positiveCount == 1u && retained == 1u && ${H}[row] == 1.0))) {
    let position = read_positions(neighbors[row]);
    if (position.x == supportPosition.x && position.y == supportPosition.y) { exactPredictionRow = row; }
  }
  ${U}`,W=(e,t=!1)=>`for (var candidate = 0u; candidate < CANDIDATE_COUNT; candidate++) {
  let sampleIndex = neighborhoods[candidateBase + candidate];
  ${t?`if (sampleIndex < SAMPLE_COUNT) { listed++; }`:``}
  ${e}
}`,G=e=>`for (var sampleIndex = 0u; sampleIndex < SAMPLE_COUNT; sampleIndex++) {
  ${e}
}`,K=e=>`for (var candidate = ${x?`candidateBegin`:`0u`}; candidate < ${x?`candidateEnd`:b?`${S}u`:`SAMPLE_COUNT`}; candidate++) {
  let sampleIndex = ${b?`neighborhoods[neighborhoodsOffset + ${x?``:`queryIndex * ${S}u + `}candidate]`:`candidate`};
  ${e}
}`,q=`center = coincidentPosition;
retained = 0u;`,ce=i?`var farthestCandidate = -1.0;
var listed = 0u;
let candidateBase = neighborhoodsOffset + index * CANDIDATE_COUNT;
let uncertified = neighborhoods[candidateBase] == GRID_RESCAN;
if (!uncertified) {
  ${W(B(I,!0),!0)}
}
${I?`var`:`let`} boundary = select(${R}, distances[NEIGHBOR_COUNT - 1u], retained == NEIGHBOR_COUNT);
${I?`var gridDistanceOverflow = false;
if (checkRadiusAdmission${L?` && !useScaledRadius`:``}) {
  let centerShift = abs(coincidentPosition - center);
  boundary = SEARCH_RADIUS;
  if (!radiusAdmissionChanged) { boundary += centerShift.x + centerShift.y; }
  gridDistanceOverflow = !isFiniteValue(farthestCandidate);
}`:``}
let rescanSamples = uncertified || (listed == CANDIDATE_COUNT &&
    (${L?`useScaledRadius || `:``}${I?`gridDistanceOverflow || `:``}farthestCandidate <= boundary * ${f(1+ne)}));
if (rescanSamples${I?` && !radiusAdmissionChanged`:``}) {
  retained = 0u;
  ${G(B(I))}
}
${I?`if (radiusAdmissionChanged) {
  ${q}
  if (rescanSamples) {
    ${G(B(!1))}
  } else {
    ${W(B(!1))}
  }
}`:``}`:`${x?`let candidateBegin = neighborhoodOffsets[neighborhoodOffsetsOffset + queryIndex];\nlet candidateEnd = neighborhoodOffsets[neighborhoodOffsetsOffset + queryIndex + 1u];\nif (candidateBegin > candidateEnd || candidateEnd > ${d?`KRIGING_CANDIDATE_LENGTH`:`getChunkParameter(36u)`}) { return; }`:``}
${K(B(I))}
${I?`if (radiusAdmissionChanged) {
  ${q}
  ${K(B(!1))}
}`:``}`,J=T({...i?{}:{positions:2},observations:4,supports:h.supports.format===`float32x4`?4:2},[`results`]),le=i?`const CANDIDATE_COUNT: u32 = ${i.candidateCapacity}u;
${ie}
fn read_positions(row: u32) -> vec2<f32> { return vec2<f32>(bitcast<f32>(neighborhoods[arrayLength(&neighborhoods) - SAMPLE_COUNT * 2u + row * 2u]), bitcast<f32>(neighborhoods[arrayLength(&neighborhoods) - SAMPLE_COUNT * 2u + row * 2u + 1u])); }`:``,X={id:i?i.nodeId:o===0?s:`${s}-chunk-${o}`,operation:`GPULocalKriging`,variant:d?`${h.mode}-tiled`:h.mode,bindings:C,invocationCount:g,workgroupSize:Y,declarations:`${J}\n${le}\nconst SEARCH_RADIUS: f32 = ${re};\n${m}\n${p}\n${t}
${I?de:``}
${L?fe:``}
${d?se(c+u):P(c+u)}\n${F}
const NEIGHBOR_COUNT: u32 = ${c}u;
const DRIFT_COUNT: u32 = ${u}u;
const SUPPORT_COUNT: u32 = ${l}u;
const SAMPLE_COUNT: u32 = ${h.positions.length}u;
const TARGET_VARIABLE: u32 = ${w}u;
const MEANS: array<f32, ${E.length}> = array<f32, ${E.length}>(${E.map(f).join(`, `)});
`,body:``},Z=`write_results(index, vec4<f32>(getNaN(), getNaN(), 0.0, 0.0));
statuses[statusesOffset + index] = 1u;
${h.output.weights?`for (var column = 0u; column < NEIGHBOR_COUNT; column++) { weights[weightsOffset + index * NEIGHBOR_COUNT + column] = 0.0; }`:``}
if (!loadCovarianceParameters()) { return; }
let covarianceScale = ${M}[${j}];
var center = vec2<f32>(0.0);
var supportWeightSum = 0.0;
var supportWeights: array<f32, ${l}>;
${I?pe:``}
for (var support = 0u; support < SUPPORT_COUNT; support++) {
  let supportValue = read_supports(index * SUPPORT_COUNT + support);
  let point = supportValue.xy;
  let weight = ${h.supports.format===`float32x4`?`supportValue.z`:`1.0`};
  if (!isFiniteValue(weight) || weight < 0.0) { return; }
  supportWeights[support] = weight; supportWeightSum += weight;
  if (!isFiniteValue(point.x) || !isFiniteValue(point.y)) { return; }
  center += point * weight;
  ${I?me:``}
}
if (!(supportWeightSum > 0.0) || !isFiniteValue(supportWeightSum)) { return; }
center /= supportWeightSum;
${I?`let hasCoincidentSupport = hasPositiveSupport && supportsCoincide;
let hasFiniteCenter = isFiniteValue(center.x) && isFiniteValue(center.y);
let checkRadiusAdmission = hasCoincidentSupport && hasFiniteCenter &&
  !(sameSupportCoordinate(center.x, coincidentPosition.x) && sameSupportCoordinate(center.y, coincidentPosition.y));
var radiusAdmissionChanged = false;`:``}
${L?`let useScaledRadius = hasCoincidentSupport && hasFiniteCenter;
let admissionRadius = select(SEARCH_RADIUS, ${f(Math.fround(h.searchRadius)*Q)}, useScaledRadius);`:``}
for (var support = 0u; support < SUPPORT_COUNT; support++) { supportWeights[support] /= supportWeightSum; }
var neighbors: array<u32, ${c}>;
var distances: array<f32, ${c}>;
var retained = 0u;
${ce}
${O}
${h.emptyNeighborhood===`prior`?`if (retained == 0u) {
  // Simple kriging of an empty neighbourhood: the known mean and the prior variance of the support.
  var priorVariance = 0.0;
  for (var first = 0u; first < SUPPORT_COUNT; first++) {
    for (var second = 0u; second < SUPPORT_COUNT; second++) {
      priorVariance += crossCovariance(read_supports(index * SUPPORT_COUNT + first).xy, read_supports(index * SUPPORT_COUNT + second).xy, TARGET_VARIABLE, TARGET_VARIABLE) * supportWeights[first] * supportWeights[second];
    }
  }
  if (isFiniteValue(priorVariance) && priorVariance >= 0.0) {
    write_results(index, vec4<f32>(MEANS[TARGET_VARIABLE], priorVariance, 1.0, 0.0));
    statuses[statusesOffset + index] = 0u;
  }
  return;
}`:``}
if (retained == 0u || retained < driftColumnCount) { return; }
${L?`let retainedDistance = select(distances[retained - 1u], distances[retained - 1u] * ${f(1/Q)}, useScaledRadius);
let coordinateScale = max(retainedDistance, 1e-20);`:`let coordinateScale = max(distances[retained - 1u], 1e-20);`}
var crossValues: array<f32, ${c}>;
var queryDesign: array<f32, ${Math.max(u,1)}>;
for (var row = 0u; row < retained; row++) {
  let position = read_positions(neighbors[row]);
  let observation = read_observations(neighbors[row]);
  let variable = ${h.mode===`co-kriging`?`u32(observation.z)`:`0u`};
  for (var column = 0u; column < retained; column++) {
    let otherObservation = read_observations(neighbors[column]);
    matrix[row * SYSTEM_CAPACITY + column] = crossCovariance(position, read_positions(neighbors[column]), variable, ${h.mode===`co-kriging`?`u32(otherObservation.z)`:`0u`}) / covarianceScale;
  }
  matrix[row * SYSTEM_CAPACITY + row] += observation.y / covarianceScale;
  var crossValue = 0.0;
  for (var support = 0u; support < SUPPORT_COUNT; support++) { crossValue += crossCovariance(position, read_supports(index * SUPPORT_COUNT + support).xy, variable, TARGET_VARIABLE) * supportWeights[support]; }
  crossValues[row] = crossValue; right[row] = crossValue / covarianceScale;
  for (var column = 0u; column < driftColumnCount; column++) {
    let value = ${ee};
    matrix[row * SYSTEM_CAPACITY + retained + column] = value;
    matrix[(retained + column) * SYSTEM_CAPACITY + row] = value;
  }
}
for (var column = 0u; column < driftColumnCount; column++) {
  let value = ${A};
  if (!isFiniteValue(value)) { return; }
  queryDesign[column] = value; right[retained + column] = value;
  for (var other = 0u; other < driftColumnCount; other++) { matrix[(retained + column) * SYSTEM_CAPACITY + retained + other] = 0.0; }
}
statuses[statusesOffset + index] = 2u;
`,$=`var prediction = ${u?`0.0`:`MEANS[TARGET_VARIABLE]`};
${u?``:V}
var variance = 0.0;
for (var first = 0u; first < SUPPORT_COUNT; first++) {
  for (var second = 0u; second < SUPPORT_COUNT; second++) {
    variance += crossCovariance(read_supports(index * SUPPORT_COUNT + first).xy, read_supports(index * SUPPORT_COUNT + second).xy, TARGET_VARIABLE, TARGET_VARIABLE) * supportWeights[first] * supportWeights[second];
  }
}
let varianceScale = max(variance, 1e-20);
for (var row = 0u; row < retained; row++) {
  let observation = read_observations(neighbors[row]);
  ${oe}
  variance -= ${H}[row] * crossValues[row];
}
${u?``:`if (exactPredictionRow < retained) { prediction = read_observations(neighbors[exactPredictionRow]).x; }`}
for (var column = 0u; column < driftColumnCount; column++) { variance -= ${H}[retained + column] * queryDesign[column] * covarianceScale; }
if (!isFiniteValue(prediction) || !isFiniteValue(variance) || variance < -1e-4 * varianceScale) { return; }
write_results(index, vec4<f32>(prediction, max(variance, 0.0), pivotRatio, f32(retained)));
statuses[statusesOffset + index] = 0u;
${h.output.weights?`for (var row = 0u; row < retained; row++) { weights[weightsOffset + index * NEIGHBOR_COUNT + row] = ${H}[row]; }`:``}
`;return d?te(e,{...X,invocationCount:g*256,workgroupSize:256,blockStart:o,declarations:`${X.declarations}
${x?`const KRIGING_CANDIDATE_LENGTH: u32 = ${b.length}u;`:``}
struct TiledKrigingPredictionState {
  retained: u32,
  driftColumnCount: u32,
  covarianceScale: f32,
  neighbors: array<u32, ${c}>,
  supportWeights: array<f32, ${l}>,
  crossValues: array<f32, ${c}>,
  queryDesign: array<f32, ${Math.max(u,1)}>,
}
var<private> predictionState: TiledKrigingPredictionState;
fn prepareTiledKriging(index: u32, queryIndex: u32) {
  systemSize = 0u;
  ${Z}
  predictionState = TiledKrigingPredictionState(retained, driftColumnCount, covarianceScale, neighbors, supportWeights, crossValues, queryDesign);
  systemSize = retained + driftColumnCount;
}
fn publishTiledKriging(index: u32) {
  let retained = predictionState.retained;
  let driftColumnCount = predictionState.driftColumnCount;
  let covarianceScale = predictionState.covarianceScale;
  let neighbors = predictionState.neighbors;
  let supportWeights = predictionState.supportWeights;
  let crossValues = predictionState.crossValues;
  let queryDesign = predictionState.queryDesign;
  ${$}
}`,body:`let queryRow = workgroupIndex;
let queryIndex = getChunkParameter(0u) + queryRow;
if (localInvocationIndex == 0u) { prepareTiledKriging(queryRow, queryIndex); }
let size = workgroupUniformLoad(&systemSize);
if (size == 0u) { return; }
let solved = solveTiledSystem(size, localInvocationIndex);
if (localInvocationIndex == 0u) {
  if (solved) { publishTiledKriging(queryRow); }
  else { results[resultsOffset + queryRow * 4u + 2u] = pivotRatio; }
}`}):k(e,{...X,pipelineId:s,rowBase:o,totalLength:this.queryCount,parameterValues:x?[b.length]:void 0,body:`let queryIndex = getChunkParameter(0u) + index;
${Z}
if (!solveSystem(retained + driftColumnCount)) { results[resultsOffset + index * 4u + 2u] = pivotRatio; return; }
${$}`})}getSampleIndexNodes(e,t,n){let{props:r,id:i}=this,a=r.positions.length,o=$(this.neighborCount),c=s(e,`${i}-index-rows`,`uint32`,n*o+a*2);return{...L(e,{id:`${i}-index`,operation:`GPULocalKriging`,positions:r.positions,sampleBindings:[{name:`observations`,view:r.observations,type:`f32`,access:`read`},...this.suppliedDrift?[{name:`sampleDrift`,view:r.sampleDrift,type:`f32`,access:`read`}]:[]],sampleDeclarations:`${T({observations:4})}\n${t}`,candidatesWithPositions:c}),candidates:c}}getGridCandidateNode(e,t,n,r){let i=$(this.neighborCount),a=N(`knn`,n.gridSize),o=Number.isFinite(t.searchRadius);return k(e,{id:r,pipelineId:`${this.id}-index-candidates`,operation:`GPULocalKriging`,variant:`sample-index-candidates`,invocationCount:t.supports.length/this.supportCount,workgroupSize:Y,bindings:[{name:`supports`,view:t.supports,type:`f32`,access:`read`},{name:`parameters`,view:n.parameters,type:`f32`,access:`read`},{name:`cellOffsets`,view:n.cellOffsets,type:`u32`,access:`read`},{name:`sortedTargets`,view:n.sortedTargets,type:`u32`,access:`read`},{name:`candidates`,view:n.candidates,type:`u32`,access:`read_write`}],declarations:`${T({supports:t.supports.format===`float32x4`?4:2})}\n${a}\n${p}\n${re}\n${ie}\n${j(i)}
${o?de:``}`,body:`for (var slot = 0u; slot < K; slot++) { candidates[candidatesOffset + index * K + slot] = 0xffffffffu; }
var center = vec2<f32>(0.0); var weightSum = 0.0;
${o?pe:``}
for (var support = 0u; support < ${this.supportCount}u; support++) {
  let value = read_supports(index * ${this.supportCount}u + support);
  let weight = ${t.supports.format===`float32x4`?`value.z`:`1.0`};
  if (!isFiniteValue(value.x) || !isFiniteValue(value.y) || !isFiniteValue(weight) || weight < 0.0) { return; }
  center += value.xy * weight; weightSum += weight;
  ${o?`let point = value.xy;
  ${me}`:``}
}
if (!(weightSum > 0.0) || !isFiniteValue(weightSum)) { return; }
center /= weightSum;
${o?`if (hasPositiveSupport && supportsCoincide) { center = coincidentPosition; }`:``}
let x = center.x; let y = center.y;
let lattice = readKrigingGridLattice();
if (!lattice.valid) {
  candidates[candidatesOffset + index * K] = GRID_RESCAN;
  return;
}
if (cellOffsets[cellOffsetsOffset + CELL_COUNT] == 0u) { return; }
var found = 0u; var bestDistances: array<f32, ${i}>; var bestIds: array<u32, ${i}>;
${M(`true`)}
for (var slot = 0u; slot < found; slot++) { candidates[candidatesOffset + index * K + slot] = bestIds[slot]; }`})}};export{W as n,_e as t};