import{a as e,i as t,n,r,t as i}from"./statistics-execution-plan-BM1u8G6R.js";import{n as a,t as o}from"./spatial-analysis-packed-kernel-DJjak8tZ.js";import{d as s}from"./construction-snapshot-DoJVhTks.js";import{t as c}from"./gpu-scan-DYqXBYCv.js";import{t as l}from"./gpu-sort-DJW-ayr2.js";import{o as u,t as d,u as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as p,n as m,r as h}from"./sorted-segment-sums-CXGMYNg_.js";import{O as g,_,j as v,v as y,x as b}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as x,p as S}from"./wgsl-common-BKrfDSni.js";import{b as C,s as w}from"./spatial-context-DmS4L1rK.js";import{n as T,t as E}from"./grouped-sum-reduction-D9A-UCrI.js";import{a as D}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as O,t as k}from"./geographic-distribution-validation-BXgIOa9a.js";import{t as A}from"./spatial-analysis-quotient-CbSG4rNM.js";import{t as j}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{t as M}from"./rounded-difference-wgsl-DgXXQtNj.js";var N=[{name:`auto-chunked-crossover`,kind:`auto-crossover`,quantity:`groupCount`,unit:`elements`,appliesWhen:`reduction auto`,maximum:64,scope:`domain`,alternative:`reduction: 'sorted'`,accuracyImplications:`Both routes compute the same moments and Vardi-Zhang median iteration; float32 reduction order may change roundoff and convergence at tolerance boundaries.`,source:`modules/analysis/src/gpu-spatial-analysis/geographic-distribution/gpu-geographic-distribution.ts`,planner:{package:`@luma-contributors/analysis/gpu-spatial-analysis`,exportName:`GPUGeographicDistribution`}}],P=`
const PI: f32 = 3.14159265358979;
const HALF_PI: f32 = 1.57079632679490;
const TWO_PI: f32 = 6.28318530717959;
// Bit test: NaN and infinity have an all-ones exponent, and a float comparison may be folded away.
${S}
${x}
`,ee=1e-12,F=2**24-1;function I(e={},t=new Float32Array(8)){if(t.length<8)throw Error(`Geographic distribution target must hold 8 elements`);let[n,r]=e.origin??[0,0],i=e.standardDeviations??1,a=e.ellipseConvention??`root-two`,o=e.medianTolerance??.001;for(let e of[n,r,i,o])if(!Number.isFinite(e))throw Error(`Geographic distribution origin, standardDeviations and medianTolerance must be finite`);if(i<=0)throw Error(`Geographic distribution standardDeviations must be positive`);if(o<0)throw Error(`Geographic distribution medianTolerance must not be negative`);let s=`getGPUGeographicDistributionParameterValues`;if(b(s,`origin[0]`,n),b(s,`origin[1]`,r),b(s,`standardDeviations`,i,Number.MIN_VALUE),b(s,`medianTolerance`,o,0),a!==`root-two`&&a!==`standard`)throw Error(`Geographic distribution ellipseConvention must be root-two or standard`);return t.set([n,r,i,a===`root-two`?Math.SQRT2:1,+!!e.orientationOnly,o,0,0]),t}var L=`GPUGeographicDistribution`,R=Object.freeze({...w,measure:`distance`}),z=256,te=256,B=256,V=2147483647,H=256,U=16,W=24,G=64;function ne(e,t,n){return`let coincidentWeight = ${n};
  if (coincidentWeight > 0.0) {
    let pullLength = sqrt(${e} * ${e} + ${t} * ${t});
    var gamma = 1.0;
    if (pullLength > 0.0) {
      gamma = min(1.0, getSpatialAnalysisQuotient(coincidentWeight,pullLength));
    }
    stepX = stepX * (1.0 - gamma);
    stepY = stepY * (1.0 - gamma);
  }`}var K=class{static get routes(){return N}static getExecutionPlan(e,t){return q(e,t)}id;props;groupCount;maximumMedianIterations;estimatedCommandNodeCount;polygonVertexCount;reduction;spatialContext;constructor(t){t={...t,output:{...t.output}},this.id=t.id??`geographic-distribution`,this.props=t;let{id:n}=this;this.spatialContext=C(n,t.spatialContext,R);let{output:r}=t;v(t.positions,[`float32x2`],`${n} positions`);let i=t.positions.length;if(i<1)throw Error(`${n} needs at least one row`);if(i>F)throw Error(`${n} supports fewer than 2^24 rows`);t.weights&&v(t.weights,[`float32`],`${n} weights`),t.groupIds&&v(t.groupIds,[`uint32`],`${n} groupIds`),t.mask&&v(t.mask,[`uint32`],`${n} mask`),t.lineEnds&&v(t.lineEnds,[`float32x2`],`${n} lineEnds`);for(let[e,r]of[[`weights`,t.weights],[`groupIds`,t.groupIds],[`mask`,t.mask],[`lineEnds`,t.lineEnds]])if(r&&r.length!==i)throw Error(`${n} ${e} length must equal positions length`);if(v(t.parameters,[`float32`],`${n} parameters`),t.parameters.length<8)throw Error(`${n} parameters must hold 8 float32 values`);if(this.groupCount=t.groupCount??1,_(n,`groupCount`,this.groupCount,1,F),!t.groupIds&&this.groupCount!==1)throw Error(`${n} groupCount must be 1 without groupIds`);this.maximumMedianIterations=t.maximumMedianIterations??W,_(n,`maximumMedianIterations`,this.maximumMedianIterations,1,B);let a=t.reduction??`auto`;if(a!==`auto`&&a!==`chunked`&&a!==`sorted`)throw Error(`${n} reduction must be auto, chunked, or sorted`);if(a===`chunked`&&this.groupCount>256)throw Error(`${n} chunked reduction supports at most 256 groups`);let o=q(t);this.reduction=o.route,this.polygonVertexCount=t.polygonVertexCount??G,_(n,`polygonVertexCount`,this.polygonVertexCount,3);let s=this.groupCount,c=s*this.polygonVertexCount;(r.ellipseVertices||r.circleVertices)&&g(n,`groupCount * polygonVertexCount`,c,V),this.estimatedCommandNodeCount=H+(r.medianCenters||r.medianConverged?this.maximumMedianIterations*U:0),y(n,this.estimatedCommandNodeCount),e(n,o);let l=[[`counts`,r.counts,[`uint32`],s],[`weightSums`,r.weightSums,[`float32`],s],[`meanCenters`,r.meanCenters,[`float32x2`],s],[`medianCenters`,r.medianCenters,[`float32x2`],s],[`medianConverged`,r.medianConverged,[`uint32`],s],[`standardDistances`,r.standardDistances,[`float32`],s],[`ellipses`,r.ellipses,[`float32`],s*3],[`directionalMeans`,r.directionalMeans,[`float32`],s*3],[`ellipseVertices`,r.ellipseVertices,[`float32x2`],c],[`circleVertices`,r.circleVertices,[`float32x2`],c]],u=0;for(let[e,t,r,i]of l)if(t&&(u++,v(t,r,`${n} output.${e}`),t.length<i))throw Error(`${n} output.${e} must hold at least ${i} rows`);if(u===0)throw Error(`${n} needs at least one output`);if(r.directionalMeans&&!t.lineEnds)throw Error(`${n} output.directionalMeans requires lineEnds`);let d={positions:t.positions,weights:t.weights,groupIds:t.groupIds,mask:t.mask,lineEnds:r.directionalMeans?t.lineEnds:void 0,parameters:t.parameters},f={parameters:t.parameters};O(n,d,r,[{reads:f,writes:{counts:r.counts,weightSums:r.weightSums,meanCenters:r.meanCenters}},{reads:f,writes:{standardDistances:r.standardDistances,ellipses:r.ellipses}},{reads:f,writes:{medianCenters:r.medianCenters,medianConverged:r.medianConverged}},{reads:f,writes:{directionalMeans:r.directionalMeans}},{reads:{...f,ellipses:r.ellipses},writes:{ellipseVertices:r.ellipseVertices}},{reads:{...f,standardDistances:r.standardDistances},writes:{circleVertices:r.circleVertices}}])}getCommandNodes(t){e(this.id,q(this.props,t.device.limits));let{props:n,id:r,groupCount:i,polygonVertexCount:g}=this,{output:_,positions:v,weights:y,groupIds:b,mask:x,lineEnds:S,parameters:C}=n;a(t,r,_),D(t,r,{positions:v,weights:y,groupIds:b,mask:x,lineEnds:_.directionalMeans?S:void 0,parameters:C,..._});let w=(e,n)=>k(t.device,r,e,n);if(this.reduction===`sorted`&&w(`row scratch`,v.length*4),w(`group mean scratch`,i*8),w(`group offsets scratch`,(i+1)*4),(_.ellipses||_.ellipseVertices)&&(w(`ellipse scratch`,i*12),w(`ellipse projection scratch`,i*20)),(_.medianCenters||_.medianConverged)&&(w(`median records scratch`,(4*i+1)*4),w(`median dispatch scratch`,36)),this.reduction===`chunked`){let e=Math.min(1024,Math.max(1,Math.ceil(v.length/256)));w(`grouped partial sums scratch`,(_.directionalMeans||_.medianCenters||_.medianConverged?4:3)*i*e*4)}let O=v.length,N=(e,n)=>s(t,`${r}-${e}`,`float32`,n),F=(e,n)=>s(t,`${r}-${e}`,`uint32`,n),I=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),R=(e,t,n=`f32`)=>({name:e,view:t,type:n,access:`read_write`}),B=(e,n,i,a,s=``,c,l=e)=>o(t,{id:`${r}-${e}`,operation:L,variant:l,bindings:i,invocationCount:n,declarations:`${P}
${A}\n${s}`,body:a,...c}),V=`const GROUP_COUNT: u32 = ${i}u;`,H=[],U=this.reduction===`chunked`,W=F(`group-counts`,i),G=N(`weight-sums`,i),K=s(t,`${r}-mean`,`float32x2`,i),J=_.standardDistances||_.ellipses||_.ellipseVertices||_.circleVertices,Y=_.standardDistances??(J?N(`standard-distances`,i):void 0),X=_.ellipses??(_.ellipseVertices?N(`ellipses`,i*3):void 0),re=[I(`positions`,v,`f32`),I(`parameters`,C,`f32`),...y?[I(`weights`,y,`f32`)]:[],...b?[I(`groupIds`,b,`u32`)]:[],...x?[I(`mask`,x,`u32`)]:[]],ie=`${P}
${A}
struct RowData {
  group: u32,
  weight: f32,
  x: f32,
  y: f32
}
// An excluded row has group NO_GROUP (and weight 0); x and y are relative to the local origin.
fn loadRow(row: u32) -> RowData {
  var data = RowData(0xffffffffu, 0.0, 0.0, 0.0);
  let x = positions[positionsOffset + row * 2u];
  let y = positions[positionsOffset + row * 2u + 1u];
  var valid = isFiniteValue(x) && isFiniteValue(y);
  var weight = 1.0;
  ${y?`weight = weights[weightsOffset + row]; valid = valid && isFiniteValue(weight) && weight > 0.0;`:``}
  var group = 0u;
  ${b?`group = groupIds[groupIdsOffset + row]; valid = valid && group < GROUP_COUNT;`:``}
  ${x?`valid = valid && mask[maskOffset + row] != 0u;`:``}
  if (valid) {
    data = RowData(group, weight, x - parameters[parametersOffset], y - parameters[parametersOffset + 1u]);
  }
  return data;
}`,Z=(e,n)=>T(t,{id:`${r}-${e}`,operation:L,rows:O,groupCount:i,bindings:[...re,...n.bindings??[]],declarations:`${ie}\n${n.declarations??``}`,rowSnippet:n.rowSnippet,outputs:n.outputs,countOutput:n.countOutput,finish:n.finish,foldSuffix:n.foldSuffix,gates:n.gates}),Q=N(`sum-x`,i),ae=N(`sum-y`,i),$=X?N(`ellipse-projection`,i*5):void 0,oe=`${j}\n${M}
fn getTransverseResidual(dx: f32, dy: f32, slope: f32, swap: bool, opaqueZero: u32) -> f32 {
  let primary = select(dx, dy, swap);
  let secondary = select(dy, dx, swap);
  let product = getRoundedDifference(slope * primary, 0.0, opaqueZero);
  return getRoundedDifference(secondary, product, opaqueZero) - getMultiplicationRoundingError(slope, primary, product);
}`,se=(e,t)=>B(`projection-publish`,i,[I(`projection`,$,`f32`),I(`squared`,e,`f32`),I(`cross`,t,`f32`),I(`weightSums`,G,`f32`),I(`parameters`,C,`f32`),R(`ellipses`,X)],`let total = weightSums[weightSumsOffset + index];
  let primaryVariance = projection[projectionOffset + index * 5u + 1u];
  let largeVariance = projection[projectionOffset + index * 5u + 2u];
  if (total > 0.0) {
    var smallVariance = 0.0;
    if (primaryVariance > 0.0 && largeVariance > 0.0) {
      let transverseVariance = getSpatialAnalysisQuotient(squared[squaredOffset + index], total);
      let covariance = getSpatialAnalysisQuotient(cross[crossOffset + index], total);
      smallVariance = (primaryVariance / largeVariance) * (transverseVariance - covariance * (covariance / primaryVariance));
    }
    let scale = parameters[parametersOffset + 2u] * parameters[parametersOffset + 3u];
    ellipses[ellipsesOffset + index * 3u + 1u] = scale * sqrt(max(smallVariance, 0.0));
  }`),ce=(e,t,n)=>{let r=[I(`weightSums`,G,`f32`),I(`sumXX`,e,`f32`),I(`sumYY`,t,`f32`),I(`sumXY`,n,`f32`),I(`parameters`,C,`f32`)];return Y&&r.push(R(`standardDistances`,Y)),X&&r.push(R(`ellipses`,X),R(`projection`,$)),B(`spread`,i,r,`let total = weightSums[weightSumsOffset + index];
  let isEmpty = !(total > 0.0);
  let varianceX = getSpatialAnalysisQuotient(sumXX[sumXXOffset + index],total);
  let varianceY = getSpatialAnalysisQuotient(sumYY[sumYYOffset + index],total);
  let covariance = getSpatialAnalysisQuotient(sumXY[sumXYOffset + index],total);
  let multiplier = parameters[parametersOffset + 2u];
  let scale = multiplier * parameters[parametersOffset + 3u];
  ${Y?`standardDistances[standardDistancesOffset + index] = select(multiplier * sqrt(max(varianceX + varianceY, 0.0)), getQuietNaN(index), isEmpty);`:``}
  ${X?`let halfDifference = 0.5 * (varianceX - varianceY);
  // Squaring a representable variance can overflow even when both axes are finite.
  let varianceScale = max(abs(halfDifference), abs(covariance));
  var radius = 0.0;
  if (varianceScale > 1.0e19) {
    let normalizedDifference = halfDifference / varianceScale;
    let normalizedCovariance = covariance / varianceScale;
    radius = varianceScale * sqrt(normalizedDifference * normalizedDifference + normalizedCovariance * normalizedCovariance);
  } else {
    radius = sqrt(halfDifference * halfDifference + covariance * covariance);
  }
  // Jacobi eigenvalue correction avoids subtracting halfSum-radius when a
  // narrow ellipse's smaller variance is below the larger variance's f32 ulp.
  var correction = 0.0;
  if (radius > 0.0) {
    correction = covariance * (covariance / (abs(halfDifference) + radius));
  }
  let largeVariance = max(varianceX, varianceY) + correction;
  // The rounded covariance matrix determines orientation and the large axis. A separate
  // centered transverse projection retains variance below those covariance entries' ulps.
  let primaryVariance = max(varianceX, varianceY);
  var slope = 0.0;
  if (primaryVariance > 0.0) { slope = covariance / primaryVariance; }
  projection[projectionOffset + index * 5u] = slope;
  projection[projectionOffset + index * 5u + 1u] = primaryVariance;
  projection[projectionOffset + index * 5u + 2u] = largeVariance;
  projection[projectionOffset + index * 5u + 3u] = select(0.0, 1.0, varianceY > varianceX);
  projection[projectionOffset + index * 5u + 4u] = parameters[parametersOffset + 6u];
  var majorAngle = 0.0;
  if (radius > 0.0) {
    majorAngle = 0.5 * atan2(covariance, halfDifference);
  }
  var angle = majorAngle + HALF_PI;
  if (angle > HALF_PI) {
    angle = angle - PI;
  }
  let nan = getQuietNaN(index);
  ellipses[ellipsesOffset + index * 3u] = select(angle, nan, isEmpty);
  ellipses[ellipsesOffset + index * 3u + 1u] = select(0.0, nan, isEmpty);
  ellipses[ellipsesOffset + index * 3u + 2u] = select(scale * sqrt(max(largeVariance, 0.0)), nan, isEmpty);`:``}`,``)},le=(e,t,n,r)=>B(`median-start`,i,[I(`mean`,K,`f32`),R(`median`,e),R(`lastMoves`,t),R(`dispatch`,n.view,`u32`),...r?[R(`medianActive`,r,`u32`)]:[]],`median[medianOffset + index * 4u] = 0.0;
  median[medianOffset + index * 4u + 1u] = 0.0;
  median[medianOffset + index * 4u + 2u] = mean[meanOffset + index * 2u];
  median[medianOffset + index * 4u + 3u] = mean[meanOffset + index * 2u + 1u];
  lastMoves[lastMovesOffset + index] = 0.0;
  if (index == 0u) {
    median[medianOffset + 4u * ${i}u] = 0.0;
    ${r?`medianActive[medianActiveOffset] = 0u;`:``}
    ${n.armWGSL}
  }`),ue=`fn isMedianMoving(medianX: f32, stepLength: f32, tolerance: f32) -> bool {
  return isFiniteValue(medianX) && !(stepLength <= tolerance);
}`,de=(e,t)=>{let n=[I(`median`,e,`f32`),I(`lastMoves`,t,`f32`),I(`parameters`,C,`f32`)];return _.medianCenters&&n.push(R(`medianCenters`,_.medianCenters)),_.medianConverged&&n.push(R(`medianConverged`,_.medianConverged,`u32`)),B(`median-publish`,i,n,`${_.medianCenters?`medianCenters[medianCentersOffset + index * 2u] =
    (median[medianOffset + index * 4u + 2u] + median[medianOffset + index * 4u]) + parameters[parametersOffset];
  medianCenters[medianCentersOffset + index * 2u + 1u] =
    (median[medianOffset + index * 4u + 3u] + median[medianOffset + index * 4u + 1u]) + parameters[parametersOffset + 1u];`:``}
  ${_.medianConverged?`let isValid = isFiniteValue(median[medianOffset + index * 4u + 2u]) && isFiniteValue(median[medianOffset + index * 4u]);
  medianConverged[medianConvergedOffset + index] = select(0u, 1u, isValid && lastMoves[lastMovesOffset + index] <= parameters[parametersOffset + 5u]);`:``}`)},fe=(e,t,n,r)=>B(`direction-publish`,i,[I(`sumCosine`,e,`f32`),I(`sumSine`,t,`f32`),I(`sumLength`,n,`f32`),I(`sumWeight`,r,`f32`),I(`parameters`,C,`f32`),R(`directionalMeans`,_.directionalMeans)],`let total = sumWeight[sumWeightOffset + index];
  let isEmpty = !(total > 0.0);
  let cosine = sumCosine[sumCosineOffset + index];
  let sine = sumSine[sumSineOffset + index];
  let resultant = min(length(vec2<f32>(getSpatialAnalysisQuotient(cosine,total),getSpatialAnalysisQuotient(sine,total))), 1.0);
  let hasAngle = cosine != 0.0 || sine != 0.0;
  var angle = atan2(sine, cosine);
  if (parameters[parametersOffset + 4u] > 0.5) {
    angle = 0.5 * angle;
  }
  let nan = getQuietNaN(index);
  directionalMeans[directionalMeansOffset + index * 3u] = select(angle, nan, isEmpty || !hasAngle);
  directionalMeans[directionalMeansOffset + index * 3u + 1u] = select(1.0 - resultant, nan, isEmpty);
  directionalMeans[directionalMeansOffset + index * 3u + 2u] = select(getSpatialAnalysisQuotient(sumLength[sumLengthOffset + index],total), nan, isEmpty);`),pe=()=>B(`mean`,i,[I(`weightSums`,G,`f32`),I(`sumX`,Q,`f32`),I(`sumY`,ae,`f32`),R(`mean`,K)],`let total = weightSums[weightSumsOffset + index];
  let isEmpty = !(total > 0.0);
  mean[meanOffset + index * 2u] = select(getSpatialAnalysisQuotient(sumX[sumXOffset + index],total), getQuietNaN(index), isEmpty);
  mean[meanOffset + index * 2u + 1u] = select(getSpatialAnalysisQuotient(sumY[sumYOffset + index],total), getQuietNaN(index), isEmpty);`);if(U){if(H.push(...Z(`mean-sums`,{rowSnippet:`let data = loadRow(row);
      group = data.group;
      value0 = data.weight;
      value1 = data.weight * data.x;
      value2 = data.weight * data.y;`,outputs:[G,Q,ae],countOutput:W}),pe()),J){let e=N(`sum-xx`,i),t=N(`sum-yy`,i),n=N(`sum-xy`,i);if(H.push(...Z(`moments`,{bindings:[I(`mean`,K,`f32`)],rowSnippet:`let data = loadRow(row);
      group = data.group;
      if (group != NO_GROUP) {
        let dx = data.x - mean[meanOffset + group * 2u];
        let dy = data.y - mean[meanOffset + group * 2u + 1u];
        value0 = data.weight * dx * dx;
        value1 = data.weight * dy * dy;
        value2 = data.weight * dx * dy;
      }`,outputs:[e,t,n]}),ce(e,t,n)),$){let e=N(`projection-squared`,i),t=N(`projection-cross`,i);H.push(...Z(`projection`,{bindings:[I(`mean`,K,`f32`),I(`projection`,$,`f32`)],declarations:oe,rowSnippet:`let data = loadRow(row);
      group = data.group;
      if (group != NO_GROUP) {
        let dx = data.x - mean[meanOffset + group * 2u];
        let dy = data.y - mean[meanOffset + group * 2u + 1u];
        let slope = projection[projectionOffset + group * 5u];
        let swap = projection[projectionOffset + group * 5u + 3u] != 0.0;
        let zero = bitcast<u32>(projection[projectionOffset + group * 5u + 4u]);
        let residual = getTransverseResidual(dx, dy, slope, swap, zero);
        value0 = data.weight * residual * residual;
        value1 = data.weight * residual * select(dx, dy, swap);
      }`,outputs:[e,t]}),se(e,t))}}if(_.medianCenters||_.medianConverged){let e=s(t,`${r}-median`,`float32`,4*i+1),n=N(`median-moves`,i),a=N(`median-sum-weight`,i),c=N(`median-sum-x`,i),l=N(`median-sum-y`,i),d=N(`median-sum-coincident`,i),p=f(ee),m=E(O,i),h=u(t,{id:`${r}-median-dispatch`,operation:L,shapes:[m.partial,m.fold]});H.push(le(e,n,h));for(let i=0;i<this.maximumMedianIterations;i++)H.push(...Z(`median-${i}`,{gates:{partial:h.getGate(0),fold:h.getGate(1)},bindings:[I(`median`,e,`f32`)],rowSnippet:`let data = loadRow(row);
      group = data.group;
      if (group != NO_GROUP) {
        let opaqueZero = bitcast<u32>(median[medianOffset + 4u * GROUP_COUNT]);
        let relative = bitcast<vec2f>(bitcast<vec2u>(vec2f(data.x, data.y) -
          vec2f(median[medianOffset + group * 4u + 2u], median[medianOffset + group * 4u + 3u])) ^ vec2u(opaqueZero));
        let dx = relative.x - median[medianOffset + group * 4u];
        let dy = relative.y - median[medianOffset + group * 4u + 1u];
        let distanceSquared = dx * dx + dy * dy;
        if (distanceSquared > ${p}) {
          let inverseWeight = data.weight / sqrt(distanceSquared);
          value0 = inverseWeight;
          value1 = inverseWeight * dx;
          value2 = inverseWeight * dy;
        } else {
          value3 = data.weight;
        }
      }`,outputs:[a,c,l,d],foldSuffix:`update`,finish:{declarations:`${P}
${A}`,bindings:[R(`median`,e),R(`lastMoves`,n)],body:`var stepX = 0.0;
    var stepY = 0.0;
    if (sum0 > 0.0) {
      stepX = getSpatialAnalysisQuotient(sum1,sum0);
      stepY = getSpatialAnalysisQuotient(sum2,sum0);
    }
    ${ne(`sum1`,`sum2`,`sum3`)}
    median[medianOffset + group * 4u] = median[medianOffset + group * 4u] + stepX;
    median[medianOffset + group * 4u + 1u] = median[medianOffset + group * 4u + 1u] + stepY;
    lastMoves[lastMovesOffset + group] = sqrt(stepX * stepX + stepY * stepY);`}}),o(t,{id:`${r}-median-${i}-check`,operation:L,variant:`median-check`,bindings:[I(`median`,e,`f32`),I(`lastMoves`,n,`f32`),I(`parameters`,C,`f32`),R(`dispatch`,h.view,`u32`)],invocationCount:z,workgroupSize:z,guardIndex:!1,declarations:`${P}
${A}
${ue}
${V}
var<workgroup> moving: atomic<u32>;`,body:`if (localInvocationIndex == 0u) {
    atomicStore(&moving, 0u);
  }
  workgroupBarrier();
  let group = localInvocationIndex;
  if (group < GROUP_COUNT &&
      isMedianMoving(median[medianOffset + group * 4u + 2u] + median[medianOffset + group * 4u], lastMoves[lastMovesOffset + group], parameters[parametersOffset + 5u])) {
    atomicOr(&moving, 1u);
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u && atomicLoad(&moving) == 0u) {
    ${h.disarmWGSL}
  }`}));H.push(de(e,n))}if(_.directionalMeans&&S){let e=N(`direction-sum-cosine`,i),t=N(`direction-sum-sine`,i),n=N(`direction-sum-length`,i),r=N(`direction-sum-weight`,i);H.push(...Z(`direction`,{bindings:[I(`lineEnds`,S,`f32`)],declarations:`
fn getLineWeight(weight: f32, dx: f32, dy: f32) -> f32 {
  let lengthSquared = dx * dx + dy * dy;
  let isValid = weight > 0.0 && isFiniteValue(dx) && isFiniteValue(dy) && isFiniteValue(lengthSquared) && lengthSquared > 0.0;
  return select(0.0, weight, isValid);
}`,rowSnippet:`let data = loadRow(row);
      group = data.group;
      if (group != NO_GROUP) {
        let dx = lineEnds[lineEndsOffset + row * 2u] - positions[positionsOffset + row * 2u];
        let dy = lineEnds[lineEndsOffset + row * 2u + 1u] - positions[positionsOffset + row * 2u + 1u];
        let lineWeight = getLineWeight(data.weight, dx, dy);
        if (lineWeight > 0.0) {
          let lengthSquared = dx * dx + dy * dy;
          var cosine = 0.0;
          var sine = 0.0;
          if (parameters[parametersOffset + 4u] > 0.5) {
            cosine = getSpatialAnalysisQuotient(dx * dx - dy * dy,lengthSquared);
            sine = getSpatialAnalysisQuotient(2.0 * dx * dy,lengthSquared);
          } else {
            let lineLength = sqrt(lengthSquared);
            cosine = dx / lineLength;
            sine = dy / lineLength;
          }
          value0 = lineWeight * cosine;
          value1 = lineWeight * sine;
          value2 = lineWeight * sqrt(lengthSquared);
          value3 = lineWeight;
        }
      }`,outputs:[e,t,n,r]}),fe(e,t,n,r))}}else{let e=F(`sort-keys`,O),n=F(`sort-indices`,O),a=N(`row-weights`,O),g=[I(`positions`,v,`f32`)];y&&g.push(I(`weights`,y,`f32`)),b&&g.push(I(`groupIds`,b,`u32`)),x&&g.push(I(`mask`,x,`u32`)),g.push(R(`sortKeys`,e,`u32`),R(`sortIndices`,n,`u32`),R(`rowWeights`,a)),H.push(B(`prepare`,O,g,`let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  var valid = isFiniteValue(x) && isFiniteValue(y);
  var weight = 1.0;
  ${y?`weight = weights[weightsOffset + index]; valid = valid && isFiniteValue(weight) && weight > 0.0;`:``}
  var group = 0u;
  ${b?`group = groupIds[groupIdsOffset + index]; valid = valid && group < GROUP_COUNT;`:``}
  ${x?`valid = valid && mask[maskOffset + index] != 0u;`:``}
  sortKeys[sortKeysOffset + index] = select(GROUP_COUNT, group, valid);
  sortIndices[sortIndicesOffset + index] = index;
  rowWeights[rowWeightsOffset + index] = select(0.0, weight, valid);`,V),d(t,{id:`${r}-zero-counts`,operation:L,view:W,type:`u32`,value:`0u`}),B(`count`,O,[I(`sortKeys`,e,`u32`),R(`groupCounts`,W,`atomic<u32>`)],`let group = sortKeys[sortKeysOffset + index];
  if (group < GROUP_COUNT) {
    atomicAdd(&groupCounts[groupCountsOffset + group], 1u);
  }`,V));let w=F(`sorted-keys`,O),T=F(`sorted-indices`,O);H.push(...new l({id:`${r}-sort`,keys:e,values:n,outputKeys:w,outputValues:T,keyBits:p(i)}).getCommandNodes(t));let E=F(`segment-offsets`,i+1);H.push(...new c({id:`${r}-segment-scan`,input:W,output:E,mode:`exclusive`}).getCommandNodes(t),B(`segment-total`,1,[I(`counts`,W,`u32`),R(`segmentOffsets`,E,`u32`)],`segmentOffsets[segmentOffsetsOffset + ${i}u] =
    segmentOffsets[segmentOffsetsOffset + ${i-1}u] + counts[countsOffset + ${i-1}u];`));let D=(e,n,a,o)=>m(t,{id:`${r}-sum-${e}`,operation:L,segmentCount:i,input:n,segmentOffsets:E,output:a,...o}),k=N(`sorted-x`,O),j=N(`sorted-y`,O),M=N(`sorted-weights`,O),z=N(`weighted-x`,O),U=N(`weighted-y`,O);if(H.push(B(`gather`,O,[I(`sortedIndices`,T,`u32`),I(`positions`,v,`f32`),I(`rowWeights`,a,`f32`),I(`parameters`,C,`f32`),R(`sortedX`,k),R(`sortedY`,j),R(`sortedWeights`,M)],`let row = sortedIndices[sortedIndicesOffset + index];
  let weight = rowWeights[rowWeightsOffset + row];
  let isIncluded = weight > 0.0;
  sortedX[sortedXOffset + index] = select(0.0, positions[positionsOffset + row * 2u] - parameters[parametersOffset], isIncluded);
  sortedY[sortedYOffset + index] = select(0.0, positions[positionsOffset + row * 2u + 1u] - parameters[parametersOffset + 1u], isIncluded);
  sortedWeights[sortedWeightsOffset + index] = weight;`),B(`weighted-coordinates`,O,[I(`sortedX`,k,`f32`),I(`sortedY`,j,`f32`),I(`sortedWeights`,M,`f32`),R(`weightedX`,z),R(`weightedY`,U)],`let weight = sortedWeights[sortedWeightsOffset + index];
  weightedX[weightedXOffset + index] = weight * sortedX[sortedXOffset + index];
  weightedY[weightedYOffset + index] = weight * sortedY[sortedYOffset + index];`),D(`weight`,M,G),D(`x`,z,Q),D(`y`,U,ae)),H.push(pe()),J){let e=N(`contribution-xx`,O),t=N(`contribution-yy`,O),n=N(`contribution-xy`,O),r=N(`sum-xx`,i),a=N(`sum-yy`,i),o=N(`sum-xy`,i);if(H.push(B(`moments-diagonal`,O,[I(`sortedKeys`,w,`u32`),I(`sortedX`,k,`f32`),I(`sortedY`,j,`f32`),I(`sortedWeights`,M,`f32`),I(`mean`,K,`f32`),R(`contributionXX`,e),R(`contributionYY`,t)],`let group = sortedKeys[sortedKeysOffset + index];
  var xx = 0.0;
  var yy = 0.0;
  if (group < GROUP_COUNT) {
    let weight = sortedWeights[sortedWeightsOffset + index];
    let dx = sortedX[sortedXOffset + index] - mean[meanOffset + group * 2u];
    let dy = sortedY[sortedYOffset + index] - mean[meanOffset + group * 2u + 1u];
    xx = weight * dx * dx;
    yy = weight * dy * dy;
  }
  contributionXX[contributionXXOffset + index] = xx;
  contributionYY[contributionYYOffset + index] = yy;`,V),B(`moments-cross`,O,[I(`sortedKeys`,w,`u32`),I(`sortedX`,k,`f32`),I(`sortedY`,j,`f32`),I(`sortedWeights`,M,`f32`),I(`mean`,K,`f32`),R(`contributionXY`,n)],`let group = sortedKeys[sortedKeysOffset + index];
  var xy = 0.0;
  if (group < GROUP_COUNT) {
    let weight = sortedWeights[sortedWeightsOffset + index];
    let dx = sortedX[sortedXOffset + index] - mean[meanOffset + group * 2u];
    let dy = sortedY[sortedYOffset + index] - mean[meanOffset + group * 2u + 1u];
    xy = weight * dx * dy;
  }
  contributionXY[contributionXYOffset + index] = xy;`,V),D(`xx`,e,r),D(`yy`,t,a),D(`xy`,n,o)),H.push(ce(r,a,o)),$){let e=N(`projection-squared`,i),t=N(`projection-cross`,i);for(let[n,r,i]of[[`squared`,e,!0],[`cross`,t,!1]]){let e=N(`projection-${n}-contributions`,O);H.push(B(`projection-${n}`,O,[I(`sortedKeys`,w,`u32`),I(`sortedX`,k,`f32`),I(`sortedY`,j,`f32`),I(`sortedWeights`,M,`f32`),I(`mean`,K,`f32`),I(`projection`,$,`f32`),R(`contribution`,e)],`let group = sortedKeys[sortedKeysOffset + index];
  var value = 0.0;
  if (group < GROUP_COUNT) {
    let dx = sortedX[sortedXOffset + index] - mean[meanOffset + group * 2u];
    let dy = sortedY[sortedYOffset + index] - mean[meanOffset + group * 2u + 1u];
    let slope = projection[projectionOffset + group * 5u];
    let swap = projection[projectionOffset + group * 5u + 3u] != 0.0;
    let zero = bitcast<u32>(projection[projectionOffset + group * 5u + 4u]);
    let residual = getTransverseResidual(dx, dy, slope, swap, zero);
    value = sortedWeights[sortedWeightsOffset + index] * residual * ${i?`residual`:`select(dx, dy, swap)`};
  }
  contribution[contributionOffset + index] = value;`,`${V}\n${oe}`),D(`projection-${n}`,e,r))}H.push(se(e,t))}}if(_.medianCenters||_.medianConverged){let e=s(t,`${r}-median`,`float32`,4*i+1),n=N(`median-moves`,i),a=N(`median-contribution-weight`,O),c=N(`median-contribution-x`,O),l=N(`median-contribution-y`,O),d=N(`median-sum-weight`,i),p=N(`median-sum-x`,i),m=N(`median-sum-y`,i),g=N(`median-contribution-coincident`,O),_=N(`median-sum-coincident`,i),v=f(ee),y=u(t,{id:`${r}-median-dispatch`,operation:L,shapes:[[O],[i,te],h(i)]}),b=F(`median-medianActive`,1);H.push(le(e,n,y,b));for(let s=0;s<this.maximumMedianIterations;s++){let u=`median-${s}`;H.push(B(`${u}-x`,O,[I(`sortedKeys`,w,`u32`),I(`sortedX`,k,`f32`),I(`sortedY`,j,`f32`),I(`sortedWeights`,M,`f32`),I(`median`,e,`f32`),R(`contributionWeight`,a),R(`contributionX`,c),R(`contributionCoincident`,g)],`let group = sortedKeys[sortedKeysOffset + index];
  var inverseWeight = 0.0;
  var deltaX = 0.0;
  var coincidentWeight = 0.0;
  if (group < GROUP_COUNT) {
    let opaqueZero = bitcast<u32>(median[medianOffset + 4u * GROUP_COUNT]);
    let relative = bitcast<vec2f>(bitcast<vec2u>(vec2f(sortedX[sortedXOffset + index], sortedY[sortedYOffset + index]) -
      vec2f(median[medianOffset + group * 4u + 2u], median[medianOffset + group * 4u + 3u])) ^ vec2u(opaqueZero));
    let dx = relative.x - median[medianOffset + group * 4u];
    let dy = relative.y - median[medianOffset + group * 4u + 1u];
    let distanceSquared = dx * dx + dy * dy;
    if (distanceSquared > ${v}) {
      inverseWeight = sortedWeights[sortedWeightsOffset + index] / sqrt(distanceSquared);
      deltaX = inverseWeight * dx;
    } else {
      coincidentWeight = sortedWeights[sortedWeightsOffset + index];
    }
  }
  contributionWeight[contributionWeightOffset + index] = inverseWeight;
  contributionX[contributionXOffset + index] = deltaX;
  contributionCoincident[contributionCoincidentOffset + index] = coincidentWeight;`,V,y.getGate(0),`median-x`),B(`${u}-y`,O,[I(`sortedKeys`,w,`u32`),I(`sortedY`,j,`f32`),I(`contributionWeight`,a,`f32`),I(`median`,e,`f32`),R(`contributionY`,l)],`let group = sortedKeys[sortedKeysOffset + index];
  var deltaY = 0.0;
  if (group < GROUP_COUNT) {
    deltaY = contributionWeight[contributionWeightOffset + index] * (bitcast<f32>(bitcast<u32>(sortedY[sortedYOffset + index] - median[medianOffset + group * 4u + 3u]) ^
      bitcast<u32>(median[medianOffset + 4u * GROUP_COUNT])) - median[medianOffset + group * 4u + 1u]);
  }
  contributionY[contributionYOffset + index] = deltaY;`,V,y.getGate(0),`median-y`),D(`${u}-weight`,a,d,y.getGate(2)),D(`${u}-x`,c,p,y.getGate(2)),D(`${u}-y`,l,m,y.getGate(2)),D(`${u}-coincident`,g,_,y.getGate(2)),o(t,{id:`${r}-${u}-update`,operation:L,variant:`median-update`,bindings:[I(`sumWeight`,d,`f32`),I(`sumX`,p,`f32`),I(`sumY`,m,`f32`),I(`sumCoincident`,_,`f32`),R(`median`,e),R(`lastMoves`,n),I(`parameters`,C,`f32`),R(`medianActive`,b,`atomic<u32>`)],invocationCount:i,workgroupSize:te,guardIndex:!1,...y.getGate(1),declarations:`${P}
${A}
${ue}
var<workgroup> moving: atomic<u32>;`,body:`if (localInvocationIndex == 0u) {
    atomicStore(&moving, 0u);
  }
  workgroupBarrier();
  if (index < INVOCATION_COUNT) {
  let total = sumWeight[sumWeightOffset + index];
  var stepX = 0.0;
  var stepY = 0.0;
  if (total > 0.0) {
    stepX = getSpatialAnalysisQuotient(sumX[sumXOffset + index],total);
    stepY = getSpatialAnalysisQuotient(sumY[sumYOffset + index],total);
  }
  ${ne(`sumX[sumXOffset + index]`,`sumY[sumYOffset + index]`,`sumCoincident[sumCoincidentOffset + index]`)}
  let nextX = median[medianOffset + index * 4u] + stepX;
  median[medianOffset + index * 4u] = nextX;
  median[medianOffset + index * 4u + 1u] = median[medianOffset + index * 4u + 1u] + stepY;
  let stepLength = sqrt(stepX * stepX + stepY * stepY);
  lastMoves[lastMovesOffset + index] = stepLength;
  if (isMedianMoving(median[medianOffset + index * 4u + 2u] + nextX, stepLength, parameters[parametersOffset + 5u])) {
    atomicOr(&moving, 1u);
  }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u && atomicLoad(&moving) != 0u) {
    atomicOr(&medianActive[medianActiveOffset], 1u);
  }`}),o(t,{id:`${r}-${u}-check`,operation:L,variant:`median-check`,bindings:[R(`medianActive`,b,`u32`),R(`dispatch`,y.view,`u32`)],invocationCount:1,body:`if (medianActive[medianActiveOffset] == 0u) {
    ${y.disarmWGSL}
  }
  medianActive[medianActiveOffset] = 0u;`}))}H.push(de(e,n))}if(_.directionalMeans&&S){let e=N(`direction-contribution-cosine`,O),t=N(`direction-contribution-sine`,O),n=N(`direction-contribution-length`,O),r=N(`direction-contribution-weight`,O),o=N(`direction-sum-cosine`,i),s=N(`direction-sum-sine`,i),c=N(`direction-sum-length`,i),l=N(`direction-sum-weight`,i),u=`
fn getLineWeight(weight: f32, dx: f32, dy: f32) -> f32 {
  let lengthSquared = dx * dx + dy * dy;
  let isValid = weight > 0.0 && isFiniteValue(dx) && isFiniteValue(dy) && isFiniteValue(lengthSquared) && lengthSquared > 0.0;
  return select(0.0, weight, isValid);
}`,d=e=>[I(`sortedIndices`,T,`u32`),I(`positions`,v,`f32`),I(`lineEnds`,S,`f32`),I(`rowWeights`,a,`f32`),...e],f=`let row = sortedIndices[sortedIndicesOffset + index];
  let dx = lineEnds[lineEndsOffset + row * 2u] - positions[positionsOffset + row * 2u];
  let dy = lineEnds[lineEndsOffset + row * 2u + 1u] - positions[positionsOffset + row * 2u + 1u];
  let weight = getLineWeight(rowWeights[rowWeightsOffset + row], dx, dy);`;H.push(B(`direction-angles`,O,d([I(`parameters`,C,`f32`),R(`contributionCosine`,e),R(`contributionSine`,t)]),`${f}
  var cosine = 0.0;
  var sine = 0.0;
  if (weight > 0.0) {
    let lengthSquared = dx * dx + dy * dy;
    if (parameters[parametersOffset + 4u] > 0.5) {
      cosine = getSpatialAnalysisQuotient(dx * dx - dy * dy,lengthSquared);
      sine = getSpatialAnalysisQuotient(2.0 * dx * dy,lengthSquared);
    } else {
      let lineLength = sqrt(lengthSquared);
      cosine = dx / lineLength;
      sine = dy / lineLength;
    }
  }
  contributionCosine[contributionCosineOffset + index] = weight * cosine;
  contributionSine[contributionSineOffset + index] = weight * sine;`,u),B(`direction-lengths`,O,d([R(`contributionLength`,n),R(`contributionWeight`,r)]),`${f}
  var weightedLength = 0.0;
  if (weight > 0.0) { weightedLength = weight * sqrt(dx * dx + dy * dy); }
  contributionLength[contributionLengthOffset + index] = weightedLength;
  contributionWeight[contributionWeightOffset + index] = weight;`,u),D(`direction-cosine`,e,o),D(`direction-sine`,t,s),D(`direction-length`,n,c),D(`direction-weight`,r,l),fe(o,s,c,l))}}if(_.counts||_.weightSums||_.meanCenters){let e=[I(`groupCounts`,W,`u32`),I(`weightSums`,G,`f32`),I(`mean`,K,`f32`),I(`parameters`,C,`f32`)];_.counts&&e.push(R(`countsOut`,_.counts,`u32`)),_.weightSums&&e.push(R(`weightSumsOut`,_.weightSums)),_.meanCenters&&e.push(R(`meanCentersOut`,_.meanCenters)),H.push(B(`publish`,i,e,`${_.counts?`countsOut[countsOutOffset + index] = groupCounts[groupCountsOffset + index];`:``}
  ${_.weightSums?`weightSumsOut[weightSumsOutOffset + index] = weightSums[weightSumsOffset + index];`:``}
  ${_.meanCenters?`meanCentersOut[meanCentersOutOffset + index * 2u] = mean[meanOffset + index * 2u] + parameters[parametersOffset];
  meanCentersOut[meanCentersOutOffset + index * 2u + 1u] = mean[meanOffset + index * 2u + 1u] + parameters[parametersOffset + 1u];`:``}`))}let me=`const VERTEX_COUNT: u32 = ${g}u;`;return _.ellipseVertices&&X&&H.push(B(`ellipse-vertices`,i*g,[I(`ellipses`,X,`f32`),I(`mean`,K,`f32`),I(`parameters`,C,`f32`),R(`vertices`,_.ellipseVertices)],`let group = index / VERTEX_COUNT;
  let t = TWO_PI * f32(index % VERTEX_COUNT) / f32(VERTEX_COUNT);
  let angle = ellipses[ellipsesOffset + group * 3u];
  let localX = ellipses[ellipsesOffset + group * 3u + 1u] * cos(t);
  let localY = ellipses[ellipsesOffset + group * 3u + 2u] * sin(t);
  vertices[verticesOffset + index * 2u] = mean[meanOffset + group * 2u] + parameters[parametersOffset] + localX * cos(angle) - localY * sin(angle);
  vertices[verticesOffset + index * 2u + 1u] = mean[meanOffset + group * 2u + 1u] + parameters[parametersOffset + 1u] + localX * sin(angle) + localY * cos(angle);`,me)),_.circleVertices&&Y&&H.push(B(`circle-vertices`,i*g,[I(`standardDistances`,Y,`f32`),I(`mean`,K,`f32`),I(`parameters`,C,`f32`),R(`vertices`,_.circleVertices)],`let group = index / VERTEX_COUNT;
  let t = TWO_PI * f32(index % VERTEX_COUNT) / f32(VERTEX_COUNT);
  let radius = standardDistances[standardDistancesOffset + group];
  vertices[verticesOffset + index * 2u] = mean[meanOffset + group * 2u] + parameters[parametersOffset] + radius * cos(t);
  vertices[verticesOffset + index * 2u + 1u] = mean[meanOffset + group * 2u + 1u] + parameters[parametersOffset + 1u] + radius * sin(t);`,me)),H.flat()}};function q(e,a){let o=e.reduction??`auto`;if(![`auto`,`chunked`,`sorted`].includes(o))throw Error(`${e.id??`geographic-distribution`} reduction must be auto, chunked or sorted; received ${o}`);let s=e.positions.length,c=e.groupCount??1,l=o===`auto`?c<=64?`chunked`:`sorted`:o,u=!!(e.output.medianCenters||e.output.medianConverged),d=!!(e.output.ellipseVertices||e.output.circleVertices),f=e.maximumMedianIterations??W,p=N[0],m=[i(p,c),i({...p,name:`domain-rows`,kind:`hard-limit`,quantity:`positions.length`,unit:`rows`,maximum:F,minimum:1,appliesWhen:`all routes`},s),i({...p,name:`domain-groups`,kind:`hard-limit`,quantity:`groupCount`,maximum:F,minimum:1,appliesWhen:`all routes`},c)];m.push(r(p,`groupCount must be 1 without groupIds`,!!e.groupIds||c===1)),m.push(r(p,`directionalMeans requires lineEnds`,!e.output.directionalMeans||!!e.lineEnds));for(let[t,n,i]of[[`counts`,e.output.counts,c],[`weightSums`,e.output.weightSums,c],[`meanCenters`,e.output.meanCenters,c],[`medianCenters`,e.output.medianCenters,c],[`medianConverged`,e.output.medianConverged,c],[`standardDistances`,e.output.standardDistances,c],[`ellipses`,e.output.ellipses,c*3],[`directionalMeans`,e.output.directionalMeans,c*3],[`ellipseVertices`,e.output.ellipseVertices,c*(e.polygonVertexCount??G)],[`circleVertices`,e.output.circleVertices,c*(e.polygonVertexCount??G)]])n&&m.push(r(p,`output.${t} must hold at least ${i} rows`,n.length>=i));m.push(r(p,`at least one output is required`,Object.values(e.output).some(Boolean)));for(let[t,n]of[[`weights`,e.weights],[`groupIds`,e.groupIds],[`mask`,e.mask],[`lineEnds`,e.lineEnds]])n&&m.push(i({...p,name:`${t}.length`,quantity:`${t}.length`,kind:`hard-limit`,unit:`rows`,scope:`domain`,minimum:s,maximum:s,appliesWhen:`view supplied`},n.length));m.push(i({...p,name:`parameters.length`,quantity:`parameters.length`,kind:`hard-limit`,unit:`elements`,scope:`binding`,minimum:8,maximum:void 0,appliesWhen:`all routes`},e.parameters.length)),l===`chunked`&&m.push(i({...p,name:`chunked-groups`,kind:`hard-limit`,maximum:256,appliesWhen:`reduction chunked`},c)),u&&m.push(i({...p,name:`median-budget`,kind:`hard-limit`,quantity:`maximumMedianIterations`,maximum:B,minimum:1,appliesWhen:`medianCenters or medianConverged requested`},f)),d&&m.push(i({...p,name:`vertex-product`,kind:`hard-limit`,quantity:`groupCount * polygonVertexCount`,maximum:V,appliesWhen:`ellipseVertices or circleVertices requested`},c*(e.polygonVertexCount??G)));let h={"group mean scratch":c*8,"group offsets scratch":(c+1)*4};l===`sorted`?h[`row scratch`]=s*4:h[`grouped partial sums scratch`]=(e.output.directionalMeans||u?4:3)*c*Math.min(1024,Math.max(1,Math.ceil(s/256)))*4,(e.output.ellipses||e.output.ellipseVertices)&&(h[`ellipse scratch`]=c*12,h[`ellipse projection scratch`]=c*20),u&&(h[`median records scratch`]=(4*c+1)*4,h[`median dispatch scratch`]=36);for(let[n,r]of Object.entries({positions:e.positions,weights:e.weights,groupIds:e.groupIds,mask:e.mask,lineEnds:e.output.directionalMeans?e.lineEnds:void 0,parameters:e.parameters,...e.output}))r&&(h[n]=t(r));return n(l,m,H+(u?f*U:0),h,a,p)}export{I as n,K as t};