import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,O as n,_ as r,j as i,s as a,v as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as c}from"./interpolation-construction-snapshot-DqTGU9hp.js";import{n as l,t as u}from"./interpolation-view-validation-C5WhSIZb.js";import{d}from"./construction-snapshot-DoJVhTks.js";import{t as f}from"./gpu-grid-index-_DhdjU3a.js";import{s as p,t as m,u as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as g}from"./wgsl-common-BKrfDSni.js";import{r as _}from"./dense-solve-wgsl-TACaV1qx.js";import{t as v}from"./graph-chunk-groups-Dy8Uitqd.js";import{a as y}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as b}from"./status-MPS6789t.js";import{a as x}from"./raster-grid-metadata-DO6MhI3g.js";import{n as S}from"./gpu-inverse-distance-weighting-C8h2qhfi.js";import{n as C,r as w,t as T}from"./grid-neighbor-scan-DEOcrzJA.js";import{n as E,t as D}from"./separation-wgsl-RXvOl1pe.js";import{t as O}from"./kriging-parameters-CqcIK9RL.js";import{r as k}from"./variogram-model-DN5u-RtI.js";function A(e,t,n){let r=Math.min(t.invocationCount,n??t.invocationCount),i=[];for(let n=0;n<t.invocationCount;n+=r)i.push(v(e,{id:r>=t.invocationCount?t.id:`${t.id}-tile-${n}`,pipelineId:t.id,operation:t.operation,variant:t.variant,bindings:t.bindings,workgroupSize:t.workgroupSize??64,invocationCount:Math.min(r,t.invocationCount-n),rowBase:n,totalLength:t.invocationCount,declarations:t.declarations,body:`let interpolationRow = getChunkParameter(0u) + index;\n${t.body.replace(/\bindex\b/g,`interpolationRow`)}`}));return i}var j=`GPUKriging`,M=16,N=17,P=2048,F=1e-6,I=1e-4,L=0,R=1,z=2,B=class{id;props;spatialContext;separation;cellCount;maximumNeighborCount;estimatedCommandNodeCount;constructor(t){this.id=t.id??`kriging`,this.props=t=c(t,[`grid`,`id`,`indexBounds`,`indexGridSize`,`invocationTileSize`,`mask`,`maximumNeighborCount`,`output`,`parameters`,`positions`,`spatialContext`,`longitudeSearch`,`values`],[`values`,`variance`,`crossValidationPrediction`,`crossValidationVariance`,`status`],[`invalidCount`,`unresolvedCount`]);let{id:n}=this;e(n,t.longitudeSearch===void 0||t.longitudeSearch===`clipped`||t.longitudeSearch===`wrapped`,`longitudeSearch must be clipped or wrapped`),this.separation=E(n,t.spatialContext,t.longitudeSearch),this.spatialContext=this.separation.context,this.cellCount=x(n,t.grid),e(n,t.grid.affine[1]===0&&t.grid.affine[3]===0,`needs an axis-aligned grid`);for(let[e,i]of[[`indexGridSize[0]`,t.indexGridSize[0]],[`indexGridSize[1]`,t.indexGridSize[1]]])r(n,e,i,1,2**53-1);let[a,d,f,p]=t.indexBounds;e(n,!this.separation.wrappedLongitude||a>=-180&&f<=180,`longitudeSearch wrapped needs indexBounds longitudes in [-180, 180]`),e(n,!(t.indexBounds.length!==4||!t.indexBounds.every(Number.isFinite)||a>f||d>p),`indexBounds must be finite and ordered`);for(let[e,r]of t.indexBounds.entries())s(n,`indexBounds[${e}]`,r);t.invocationTileSize!==void 0&&r(n,`invocationTileSize`,t.invocationTileSize),u(n,{values:t.output.values,variance:t.output.variance,crossValidationPrediction:t.output.crossValidationPrediction,crossValidationVariance:t.output.crossValidationVariance,...t.output.status},[{write:{values:t.output.values,variance:t.output.variance}},{write:{prediction:t.output.crossValidationPrediction,variance:t.output.crossValidationVariance}},{write:{invalidCount:t.output.status?.invalidCount,unresolvedCount:t.output.status?.unresolvedCount}}]),this.maximumNeighborCount=t.maximumNeighborCount??M,r(n,`maximumNeighborCount`,this.maximumNeighborCount,1,M);let{output:m}=t;i(t.positions,[`float32x2`],`${n} positions`),i(t.values,[`float32`],`${n} values`);let h=t.values.length;if(e(n,!(h<1),`needs at least one sample`),e(n,t.positions.length===h,`positions length must equal values length`),t.mask&&(i(t.mask,[`uint32`],`${n} mask`),e(n,t.mask.length===h,`mask length must equal values length`)),i(t.parameters,[`float32`],`${n} parameters`),e(n,!(t.parameters.length<12),`parameters must hold 12 float32 values`),i(m.values,[`float32`],`${n} output.values`),e(n,!(m.values.length<this.cellCount),`output.values must hold grid.width * grid.height rows`),m.variance&&(i(m.variance,[`float32`],`${n} output.variance`),e(n,!(m.variance.length<this.cellCount),`output.variance must hold grid.width * grid.height rows`)),e(n,!(m.crossValidationVariance&&!m.crossValidationPrediction),`output.crossValidationVariance needs output.crossValidationPrediction`),m.crossValidationPrediction)for(let[t,r]of[[`crossValidationPrediction`,m.crossValidationPrediction],[`crossValidationVariance`,m.crossValidationVariance]])r&&(i(r,[`float32`],`${n} output.${t}`),e(n,!(r.length<h),`output.${t} must hold one row per sample`));b(n,{invalidCount:m.status?.invalidCount,unresolvedCount:m.status?.unresolvedCount}),l(n,[m.values,m.variance,m.crossValidationPrediction,m.crossValidationVariance,m.status?.invalidCount,m.status?.unresolvedCount],[t.positions,t.values,t.mask,t.parameters]),this.estimatedCommandNodeCount=P+Math.ceil(this.cellCount/(t.invocationTileSize??this.cellCount))+(m.crossValidationPrediction?Math.ceil(h/(t.invocationTileSize??h)):0),o(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:r,props:i,cellCount:o,maximumNeighborCount:s}=this,{output:c,grid:l,indexGridSize:u,indexBounds:_}=i,{width:v,height:b}=l;y(e,r,{positions:i.positions,values:i.values,mask:i.mask,parameters:i.parameters,outputValues:c.values,variance:c.variance,crossValidationPrediction:c.crossValidationPrediction,crossValidationVariance:c.crossValidationVariance,...c.status}),n(r,`indexGridSize cells`,u[0]*u[1],a(e.device));let x=i.values.length,C=u[0]*u[1];for(let[n,a]of Object.entries({cellOffsets:C+1,objectIds:x,indexStatus:1,maskedValues:i.mask?x:0,cellStatus:c.status?.invalidCount||c.status?.unresolvedCount?o:0}))t(e.device,r,n,a*4,`reduce indexGridSize, sample count or grid size`);let w=d(e,`${r}-cell-offsets`,`uint32`,C+1),T=d(e,`${r}-object-ids`,`uint32`,x),E=d(e,`${r}-index-count`,`uint32`,1),D=d(e,`${r}-index-overflow`,`uint32`,1),k=[...new f({id:`${r}-index`,positions:i.positions,gridSize:u,bounds:_,cellOffsets:w,objectIds:T,count:E,overflow:D}).getCommandNodes(e)],M=i.values;i.mask&&(M=d(e,`${r}-masked-values`,`float32`,x),k.push(p(e,{id:`${r}-apply-mask`,operation:j,variant:`apply-mask`,bindings:[{name:`rawValues`,view:i.values,type:`f32`,access:`read`},{name:`sampleMask`,view:i.mask,type:`u32`,access:`read`},{name:`maskedValues`,view:M,type:`f32`,access:`read_write`}],invocationCount:x,declarations:g,body:`maskedValues[maskedValuesOffset + index] = select(getNaN(), rawValues[rawValuesOffset + index], sampleMask[sampleMaskOffset + index] != 0u);`})));let P=[{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`sampleValues`,view:M,type:`f32`,access:`read`},{name:`params`,view:i.parameters,type:`f32`,access:`read`},{name:`cellOffsets`,view:w,type:`u32`,access:`read`},{name:`sortedIds`,view:T,type:`u32`,access:`read`}],B=`const INDEX_WIDTH: u32 = ${u[0]}u;
const INDEX_HEIGHT: u32 = ${u[1]}u;
const MAX_NEIGHBORS: u32 = ${s}u;
const SYSTEM_STRIDE: u32 = ${N}u;
const DOMAIN_MIN: vec2f = vec2f(${h(_[0])}, ${h(_[1])});
const DOMAIN_MAX: vec2f = vec2f(${h(_[2])}, ${h(_[3])});
const RELATIVE_PIVOT_TOLERANCE: f32 = ${h(F)};
const PIVOT_RATIO_TOLERANCE: f32 = ${h(O)};
const NEGATIVE_VARIANCE_TOLERANCE: f32 = ${h(I)};
const STATUS_OK: u32 = ${L}u;
const STATUS_INVALID: u32 = ${R}u;
const STATUS_UNCERTAIN: u32 = ${z}u;
const ORIGIN: vec2f = ${this.separation.geographic?`vec2f(0.0)`:`DOMAIN_MIN`};
${S}
${V(this.separation)}`,H=c.status?.invalidCount||c.status?.unresolvedCount?d(e,`${r}-cell-status`,`uint32`,o):void 0;if(k.push(...A(e,{id:`${r}-solve`,operation:j,variant:`local-ordinary`,bindings:[...P,{name:`valuesOut`,view:c.values,type:`f32`,access:`read_write`},...c.variance?[{name:`varianceOut`,view:c.variance,type:`f32`,access:`read_write`}]:[],...H?[{name:`cellStatus`,view:H,type:`u32`,access:`read_write`}]:[]],invocationCount:o,workgroupSize:64,declarations:`const WIDTH: u32 = ${v}u;
const HEIGHT: u32 = ${b}u;
${B}`,body:`let column = index % WIDTH;
  let rasterRow = index / WIDTH;
  let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let cellSize = (gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  // Planar offsets from the grid start corner stay small whatever the absolute coordinates are;
  // great-circle distances take absolute lon/lat, so the origin is zero.
  let origin = ${this.separation.geographic?`vec2f(0.0)`:`gridStart`};
  let cellOffset = (vec2f(f32(column), f32(rasterRow)) + vec2f(0.5)) * cellSize;
  let center = gridStart + cellOffset;
  let estimate = estimateKriging(center, ${this.separation.geographic?`center`:`cellOffset`}, origin, 0xffffffffu);
  valuesOut[valuesOutOffset + index] = estimate.value;
  ${c.variance?`varianceOut[varianceOutOffset + index] = estimate.variance;`:``}
  ${H?`cellStatus[cellStatusOffset + index] = estimate.status;`:``}`},i.invocationTileSize)),c.crossValidationPrediction){let{crossValidationPrediction:t,crossValidationVariance:n}=c;k.push(...A(e,{id:`${r}-cross-validation`,operation:j,variant:`leave-one-out`,bindings:[...P,{name:`predictionOut`,view:t,type:`f32`,access:`read_write`},...n?[{name:`predictionVarianceOut`,view:n,type:`f32`,access:`read_write`}]:[]],invocationCount:x,workgroupSize:64,declarations:B,body:`let value = sampleValues[sampleValuesOffset + index];
  let position = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  var prediction = getNaN();
  var predictionVariance = getNaN();
  if (!isNanBits(value) && isFiniteValue(position.x) && isFiniteValue(position.y)) {
    // Kriged from every OTHER sample: the row itself is excluded from the neighbor search.
    let estimate = estimateKriging(position, position - ORIGIN, ORIGIN, index);
    prediction = estimate.value;
    predictionVariance = estimate.variance;
  }
  predictionOut[predictionOutOffset + index] = prediction;
  ${n?`predictionVarianceOut[predictionVarianceOutOffset + index] = predictionVariance;`:``}`},i.invocationTileSize))}if(H){for(let[t,n]of[[`invalid`,c.status?.invalidCount],[`uncertain`,c.status?.unresolvedCount]])n&&k.push(m(e,{id:`${r}-clear-${t}`,operation:j,view:n,type:`u32`,value:`0u`,componentCount:n.length}));k.push(p(e,{id:`${r}-count-status`,operation:j,variant:`count-status`,bindings:[{name:`cellStatus`,view:H,type:`u32`,access:`read`},...c.status?.invalidCount?[{name:`invalidCountOut`,view:c.status?.invalidCount,type:`atomic<u32>`,access:`read_write`}]:[],...c.status?.unresolvedCount?[{name:`uncertainCountOut`,view:c.status?.unresolvedCount,type:`atomic<u32>`,access:`read_write`}]:[]],invocationCount:o,declarations:`const STATUS_INVALID: u32 = ${R}u;
const STATUS_UNCERTAIN: u32 = ${z}u;`,body:`let status = cellStatus[cellStatusOffset + index];
  ${c.status?.invalidCount?`if (status == STATUS_INVALID) { atomicAdd(&invalidCountOut[invalidCountOutOffset], 1u); }`:``}
  ${c.status?.unresolvedCount?`if (status == STATUS_UNCERTAIN) { atomicAdd(&uncertainCountOut[uncertainCountOutOffset], 1u); }`:``}`}))}return k}};function V(e){let t=e.geographic?e.wrappedLongitude?w:T:C;return`
${D(e)}
struct KrigingEstimate {
  value: f32,
  variance: f32,
  status: u32,
}

${k}
// Variogram normalized by its total sill; gamma(0) = 0. The shape is the shared float32
// definition, which keeps its digits at lags that are a small fraction of the range.
fn evaluateVariogram(distance: f32, modelCode: u32, nugget: f32, sill: f32, range: f32) -> f32 {
  if (distance <= 0.0) { return 0.0; }
  let shape = getVariogramModelShape(modelCode, distance / range);
  return (nugget + sill * shape) / (nugget + sill);
}

// The bordered system is solved by the shared LU with partial pivoting of analysis-core
// (factorDenseLU_${N}), without equilibration. It is rejected when a pivot is
// negligible against the largest entry (RELATIVE_PIVOT_TOLERANCE) or the pivot ratio (a condition
// estimate) is below PIVOT_RATIO_TOLERANCE.
${_(N)}
// Ordinary kriging estimate at one query point. center is the absolute position (used only to
// find index cells); localCenter and origin give the same point as an offset from origin, and
// every distance is a difference of offsets. excludeRow removes one sample (leave-one-out).
fn estimateKriging(center: vec2f, localCenter: vec2f, origin: vec2f, excludeRow: u32) -> KrigingEstimate {
  let radius = params[paramsOffset + 4u];
  let neighborLimitValue = params[paramsOffset + 5u];
  let modelCode = u32(clamp(params[paramsOffset + 6u], 0.0, 4.0));
  let nugget = params[paramsOffset + 7u];
  let sill = params[paramsOffset + 8u];
  let range = params[paramsOffset + 9u];
  let minimumNeighborValue = params[paramsOffset + 10u];
  let neighborLimit = u32(clamp(select(0.0, neighborLimitValue, isFiniteValue(neighborLimitValue)), 0.0, f32(MAX_NEIGHBORS)));
  let minimumNeighbors = max(u32(clamp(select(1.0, minimumNeighborValue, isFiniteValue(minimumNeighborValue)), 0.0, 4294967040.0)), 1u);
  let radiusKey = getRadiusKey(radius);
  let queryBox = getQueryBox(center, radius);
  let queryMin = queryBox.minimum;
  let queryMax = queryBox.maximum;
  let variogramValid = nugget >= 0.0 && sill >= 0.0 && nugget + sill > 0.0 && range > 0.0 && isFiniteValue(range);
  let valid = variogramValid && neighborLimit > 0u && isFiniteValue(center.x) && isFiniteValue(center.y) &&
    radius >= 0.0 && all(queryMax >= DOMAIN_MIN) && all(queryMin <= DOMAIN_MAX);
  var estimate = KrigingEstimate(getNaN(), getNaN(), STATUS_INVALID);
  var nearDistances: array<f32, MAX_NEIGHBORS>;
  var nearRows: array<u32, MAX_NEIGHBORS>;
  var nearCount = 0u;
  if (valid) {
    let clampedMin = max(queryMin, DOMAIN_MIN);
    let clampedMax = min(queryMax, DOMAIN_MAX);
    var columnLow = getCoordinate(clampedMin.x, DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH);
    var rowLow = getCoordinate(clampedMin.y, DOMAIN_MIN.y, DOMAIN_MAX.y, INDEX_HEIGHT);
    columnLow = columnLow - min(columnLow, 1u);
    rowLow = rowLow - min(rowLow, 1u);
    let columnHigh = min(getCoordinate(clampedMax.x, DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH) + 1u, INDEX_WIDTH - 1u);
    let rowHigh = min(getCoordinate(clampedMax.y, DOMAIN_MIN.y, DOMAIN_MAX.y, INDEX_HEIGHT) + 1u, INDEX_HEIGHT - 1u);
    ${t(`if (sample == excludeRow) {
          continue;
        }
        let value = sampleValues[sampleValuesOffset + sample];
        if (isNanBits(value)) {
          continue;
        }
        let position = vec2f(positions[positionsOffset + 2u * sample], positions[positionsOffset + 2u * sample + 1u]);
        let distanceSquared = getSeparationKey(position - origin, localCenter);
        if (!(distanceSquared <= radiusKey)) {
          continue;
        }
        let last = neighborLimit - 1u;
        let isFull = nearCount >= neighborLimit;
        if (!isFull || distanceSquared < nearDistances[last] ||
            (distanceSquared == nearDistances[last] && sample < nearRows[last])) {
          var slotPosition = select(nearCount, last, isFull);
          loop {
            if (slotPosition == 0u) { break; }
            let previousDistance = nearDistances[slotPosition - 1u];
            let previousRow = nearRows[slotPosition - 1u];
            if (previousDistance < distanceSquared ||
                (previousDistance == distanceSquared && previousRow < sample)) {
              break;
            }
            nearDistances[slotPosition] = previousDistance;
            nearRows[slotPosition] = previousRow;
            slotPosition -= 1u;
          }
          nearDistances[slotPosition] = distanceSquared;
          nearRows[slotPosition] = sample;
          nearCount = min(nearCount + 1u, neighborLimit);
        }`)}
  }
  if (nearCount == 0u) {
    return estimate;
  }

  // Coalesce samples at identical positions into one kriging point carrying their mean value.
  // Identical positions have identical distances, and the list order is deterministic, so the
  // sums are too.
  var uniqueCount = 0u;
  var uniquePositions: array<vec2f, MAX_NEIGHBORS>;
  var uniqueDistances: array<f32, MAX_NEIGHBORS>;
  var uniqueValueSums: array<f32, MAX_NEIGHBORS>;
  var uniqueMultiplicities: array<f32, MAX_NEIGHBORS>;
  for (var i = 0u; i < nearCount; i++) {
    let row = nearRows[i];
    let localPosition = vec2f(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]) - origin;
    let value = sampleValues[sampleValuesOffset + row];
    var matched = false;
    for (var j = 0u; j < uniqueCount; j++) {
      if (all(uniquePositions[j] == localPosition)) {
        uniqueValueSums[j] += value;
        uniqueMultiplicities[j] += 1.0;
        matched = true;
        break;
      }
    }
    if (!matched) {
      uniquePositions[uniqueCount] = localPosition;
      uniqueDistances[uniqueCount] = nearDistances[i];
      uniqueValueSums[uniqueCount] = value;
      uniqueMultiplicities[uniqueCount] = 1.0;
      uniqueCount += 1u;
    }
  }

  // Distinct degree coordinates can share a zero haversine key at the seam or poles.
  // Check all retained ties for an exact coordinate match before the minimum-neighbor gate.
  for (var exactSite = 0u; exactSite < uniqueCount; exactSite++) {
    if (isExactHit(uniqueDistances[exactSite], uniquePositions[exactSite], localCenter)) {
      return KrigingEstimate(uniqueValueSums[exactSite] / uniqueMultiplicities[exactSite], 0.0, STATUS_OK);
    }
  }
  if (uniqueCount < minimumNeighbors) {
    return estimate;
  }

  let n = uniqueCount + 1u;
  var system: array<f32, 289>;
  // The right-hand side, then the weights and the Lagrange multiplier.
  var solution: array<f32, ${N}>;
  var targetGamma: array<f32, MAX_NEIGHBORS>;
  for (var i = 0u; i < uniqueCount; i++) {
    system[i * SYSTEM_STRIDE + i] = 0.0;
    // The variogram matrix is symmetric: one evaluation fills both triangles.
    for (var j = i + 1u; j < uniqueCount; j++) {
      let gamma = evaluateVariogram(getPairMeters(uniquePositions[i], uniquePositions[j]), modelCode, nugget, sill, range);
      system[i * SYSTEM_STRIDE + j] = gamma;
      system[j * SYSTEM_STRIDE + i] = gamma;
    }
    system[i * SYSTEM_STRIDE + uniqueCount] = 1.0;
    system[uniqueCount * SYSTEM_STRIDE + i] = 1.0;
    targetGamma[i] = evaluateVariogram(getSeparationMeters(uniqueDistances[i]), modelCode, nugget, sill, range);
    solution[i] = targetGamma[i];
  }
  system[uniqueCount * SYSTEM_STRIDE + uniqueCount] = 0.0;
  solution[uniqueCount] = 1.0;
  var factorization = factorDenseLU_${N}(&system, n, 0u, RELATIVE_PIVOT_TOLERANCE, PIVOT_RATIO_TOLERANCE);
  if (factorization.status != 0u) {
    estimate.status = STATUS_UNCERTAIN;
    return estimate;
  }
  solveDenseLU_${N}(&system, &factorization, &solution);
  let baseValue = uniqueValueSums[0] / uniqueMultiplicities[0];
  var prediction = 0.0;
  var predictionVariance = solution[uniqueCount];
  for (var i = 0u; i < uniqueCount; i++) {
    let weight = solution[i];
    prediction += weight * (uniqueValueSums[i] / uniqueMultiplicities[i] - baseValue);
    predictionVariance += weight * targetGamma[i];
  }
  // Variance is in units of the total sill and nonnegative for a valid model. Only f32 rounding
  // is clamped; a materially negative value means the weights are unreliable.
  if (!(predictionVariance >= -NEGATIVE_VARIANCE_TOLERANCE) || !isFiniteValue(prediction)) {
    estimate.status = STATUS_UNCERTAIN;
    return estimate;
  }
  return KrigingEstimate(baseValue + prediction, max(predictionVariance, 0.0) * (nugget + sill), STATUS_OK);
}`}export{B as t};