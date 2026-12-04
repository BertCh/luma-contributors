import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,O as r,_ as i,j as a,s as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as u}from"./interpolation-construction-snapshot-DqTGU9hp.js";import{a as d,i as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as p,t as m}from"./storage-backed-top-k-hHxZD2FB.js";import{d as h}from"./construction-snapshot-DoJVhTks.js";import{t as g}from"./gpu-grid-coordinate-DwQPYH7E.js";import{t as _}from"./gpu-grid-index-_DhdjU3a.js";import{u as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as y,r as b,t as x}from"./grid-neighbor-scan-DEOcrzJA.js";import{t as S}from"./grid-cell-row-order-DEK5hPiD.js";import{a as C}from"./raster-grid-metadata-DO6MhI3g.js";import{n as w}from"./spatial-interpolation-parameters-Bxa57BCx.js";import{m as T,p as E,r as D}from"./wgsl-common-BKrfDSni.js";import{n as O,t as k}from"./separation-wgsl-RXvOl1pe.js";var A=`GPUInverseDistanceWeighting`,j=64,M=16777216,N=4294967295,P=34028234663852886e22,F=1401298464324817e-60,I=1024,L=class{id;props;cellCount;spatialContext;separation;maximumNeighborCount;estimatedCommandNodeCount;constructor(t){this.id=t.id??`inverse-distance-weighting`,this.props=t=u(t,[`grid`,`id`,`indexBounds`,`indexGridSize`,`invocationTileSize`,`mask`,`maximumNeighborCount`,`output`,`parameters`,`positions`,`spatialContext`,`longitudeSearch`,`values`],[`values`,`counts`]);let{id:n}=this;e(n,t.longitudeSearch===void 0||t.longitudeSearch===`clipped`||t.longitudeSearch===`wrapped`,`longitudeSearch must be clipped or wrapped`),this.separation=O(n,t.spatialContext,t.longitudeSearch),this.spatialContext=this.separation.context,this.separation.geographic&&l(n,`spatialContext.sphereRadius`,this.separation.sphereRadius,F,P),this.cellCount=C(n,t.grid),e(n,t.grid.affine[1]===0&&t.grid.affine[3]===0,`needs an axis-aligned grid`);for(let[e,r]of[[`indexGridSize[0]`,t.indexGridSize[0]],[`indexGridSize[1]`,t.indexGridSize[1]]])i(n,e,r,1,N);t.indexBounds.forEach((e,t)=>l(n,`indexBounds[${t}]`,e,-34028234663852886e22,P));let[o,d,p,m]=t.indexBounds;e(n,!this.separation.wrappedLongitude||o>=-180&&p<=180,`longitudeSearch wrapped needs indexBounds longitudes in [-180, 180]`),e(n,!(t.indexBounds.length!==4||!t.indexBounds.every(Number.isFinite)||o>p||d>m),`indexBounds must be finite and ordered`),this.maximumNeighborCount=t.maximumNeighborCount??0,i(n,`maximumNeighborCount`,this.maximumNeighborCount,0,M),r(n,`grid cells`,this.cellCount,N),t.invocationTileSize!==void 0&&i(n,`invocationTileSize`,t.invocationTileSize,1,N);let h=this.maximumNeighborCount>j?2+this.maximumNeighborCount*2:2,g=Math.max(1,Math.floor((t.output.values.buffer.graph.device.limits.maxStorageBufferBindingSize/4-1)/h));this.estimatedCommandNodeCount=I+3*Math.ceil(this.cellCount/Math.min(t.invocationTileSize??this.cellCount,g))+1,s(n,this.estimatedCommandNodeCount),a(t.positions,[`float32x2`],`${n} positions`),a(t.values,[`float32`],`${n} values`);let _=t.values.length;e(n,!(_<1),`needs at least one sample`),e(n,t.positions.length===_,`positions length must equal values length`),t.mask&&(a(t.mask,[`uint32`],`${n} mask`),e(n,t.mask.length===_,`mask length must equal values length`)),a(t.parameters,[`float32`],`${n} parameters`),e(n,!(t.parameters.length<9),`parameters must hold 9 float32 values`),a(t.output.values,[`float32`],`${n} output.values`),e(n,!(t.output.values.length<this.cellCount),`output.values must hold grid.width * grid.height rows`),t.output.counts&&(a(t.output.counts,[`uint32`],`${n} output.counts`),e(n,!(t.output.counts.length<this.cellCount),`output.counts must hold grid.width * grid.height rows`)),f(n,t.output),c(n,[t.output.values,t.output.counts],[t.positions,t.values,t.mask,t.parameters])}getParameterValues(t,n=this.props.grid,r){let a=t.neighborCount??0;return e(this.id,n.width===this.props.grid.width&&n.height===this.props.grid.height,`grid width/height must match construction ${this.props.grid.width} x ${this.props.grid.height}; received ${n.width} x ${n.height}`),i(this.id,`neighborCount`,a,0,this.maximumNeighborCount),w(t,n,r)}getCommandNodes(e){let{id:i,props:a,cellCount:s,maximumNeighborCount:c}=this,{output:l,grid:u,indexGridSize:f,indexBounds:p}=a,{width:g,height:y}=u;n(i,e,[a.positions,a.values,a.mask,a.parameters,l.values,l.counts]),r(i,`indexGridSize cells`,f[0]*f[1],o(e.device));let b=c>j,x=b||(a.invocationTileSize??s)<s,C=b?2+c*2:2,w=Math.floor((e.device.limits.maxStorageBufferBindingSize/4-1)/C),T=Math.min(a.invocationTileSize??s,s,x?Math.max(1,w):s),E=T*C+1;d(e,i,{positions:a.positions,values:a.values,mask:a.mask,parameters:a.parameters,outputValues:l.values,outputCounts:l.counts});for(let[n,r]of[[`cellOffsets`,(f[0]*f[1]+1)*4],[`sample sorting scratch`,a.values.length*8],[`top-k scratch`,x?E*4:0]])t(e.device,i,n,r,`reduce grid cells, sample count or maximumNeighborCount`);let D=a.values.length,O=f[0]*f[1],M=h(e,`${i}-cell-offsets`,`uint32`,O+1),N=h(e,`${i}-object-ids`,`uint32`,D),P=h(e,`${i}-index-count`,`uint32`,1),F=h(e,`${i}-index-overflow`,`uint32`,1),I=[...new _({id:`${i}-index`,positions:a.positions,gridSize:f,bounds:p,cellOffsets:M,objectIds:N,count:P,overflow:F}).getCommandNodes(e)],L=S(e,{id:`${i}-cell-row-order`,operation:A,cellOffsets:M,objectIds:N,indexCount:P,rowCount:D});I.push(...L.nodes);let V=L.sortedRows,H=x?h(e,`${i}-top-k`,`uint32`,E):void 0,U=[{name:`positions`,view:a.positions,type:`f32`,access:`read`},{name:`sampleValues`,view:a.values,type:`f32`,access:`read`},...a.mask?[{name:`sampleMask`,view:a.mask,type:`u32`,access:`read`}]:[],{name:`params`,view:a.parameters,type:`f32`,access:`read`},{name:`cellOffsets`,view:M,type:`u32`,access:`read`},{name:`sortedIds`,view:V,type:`u32`,access:`read`},...H?[{name:`topk`,view:H,type:`u32`,access:`read_write`}]:[{name:`valuesOut`,view:l.values,type:`f32`,access:`read_write`}],...!H&&l.counts?[{name:`countsOut`,view:l.counts,type:`u32`,access:`read_write`}]:[]],W=c>0,G=`const WIDTH: u32 = ${g}u;
const HEIGHT: u32 = ${y}u;
const INDEX_WIDTH: u32 = ${f[0]}u;
const INDEX_HEIGHT: u32 = ${f[1]}u;
const MAX_NEIGHBORS: u32 = ${c}u;
const DOMAIN_MIN: vec2f = vec2f(${v(p[0])}, ${v(p[1])});
const DOMAIN_MAX: vec2f = vec2f(${v(p[2])}, ${v(p[3])});
${R}
${k(this.separation)}
${z}
const CELL_COUNT: u32 = ${s}u;
const SCRATCH_STRIDE: u32 = ${C}u;
const CURSOR_WORD: u32 = ${T*C}u;`,K=B(!!a.mask,!!l.counts,W,this.separation.geographic,!!this.separation.wrappedLongitude,b,!!H);H&&I.push(m(e,{id:`${i}-reset-cursor`,operation:A,variant:`reset-cursor`,bindings:[{name:`topk`,view:H,type:`u32`,access:`read_write`}],invocationCount:1,declarations:G,body:`topk[topkOffset + CURSOR_WORD] = 0u;`}));for(let t=0;t<Math.ceil(s/T);t++)I.push(m(e,{id:`${i}-gather-${t}`,operation:A,variant:W?`gather-nearest`:`gather-radius`,bindings:U,invocationCount:Math.min(T,s-t*T),declarations:G,body:H?`{ let index = index + topk[topkOffset + CURSOR_WORD];
  if (index >= CELL_COUNT) { return; }
  ${K}
}`:K})),H&&I.push(m(e,{id:`${i}-publish-${t}`,operation:A,variant:`publish-storage`,bindings:[{name:`topk`,view:H,type:`u32`,access:`read`},{name:`valuesOut`,view:l.values,type:`f32`,access:`read_write`},...l.counts?[{name:`countsOut`,view:l.counts,type:`u32`,access:`read_write`}]:[]],invocationCount:Math.min(T,s-t*T),declarations:G,body:`let globalRow = topk[topkOffset + CURSOR_WORD] + index;
  if (globalRow >= CELL_COUNT) { return; }
  let base = topkOffset + index * SCRATCH_STRIDE;
  valuesOut[valuesOutOffset + globalRow] = bitcast<f32>(topk[base]);
  ${l.counts?`countsOut[countsOutOffset + globalRow] = topk[base + 1u];`:``}`})),H&&t+1<Math.ceil(s/T)&&I.push(m(e,{id:`${i}-advance-${t}`,operation:A,variant:`advance-cursor`,bindings:[{name:`topk`,view:H,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const CURSOR_WORD: u32 = ${T*C}u;
const TILE_SIZE: u32 = ${T}u;`,body:`topk[topkOffset + CURSOR_WORD] += TILE_SIZE;`}));return I}},R=`
${E}
${T}// WGSL rejects NaN constants, so build one from a runtime bit pattern.
${D}
${g}`,z=`
const IDW_VALUE_UNITS: f32 = ${v(2**34)};
const IDW_VALUE_SCALE: f32 = 1.0 / IDW_VALUE_UNITS;
const IDW_SCALED_MAXIMUM: f32 = ${v(P)} * IDW_VALUE_SCALE;

struct WeightAccumulator {
  maximumLogWeight: f32,
  weightSum: f32,
  weightedSum: f32,
  valueScale: f32,
  isEmpty: bool,
}

fn scaleIDWValue(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 255u;
  // A bitwise exponent change keeps fast math from moving the scale after an overflowing sum.
  if (exponent > 34u && exponent < 255u) { return bitcast<f32>(bits - (34u << 23u)); }
  return value * IDW_VALUE_SCALE;
}

fn restoreIDWValue(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  if ((bits & 0x7f800000u) != 0u) { return bitcast<f32>(bits + (34u << 23u)); }
  return value * IDW_VALUE_UNITS;
}

fn updateWeightedSum(accumulator: ptr<function, WeightAccumulator>, previousWeight: f32, weight: f32, value: f32) {
  var previousSum = (*accumulator).weightedSum;
  var previousFactor = previousWeight;
  if ((*accumulator).valueScale != 1.0) {
    let reweighted = previousSum * previousWeight;
    // Recover unscaled units before adding the sample if the old contribution fits again.
    // A zero weight must discard a finite previous sum even if restoring it would overflow.
    if (abs(reweighted) <= IDW_SCALED_MAXIMUM) {
      previousSum = restoreIDWValue(reweighted);
      previousFactor = 1.0;
      (*accumulator).valueScale = 1.0;
    }
  }
  var scaledValue = value;
  if ((*accumulator).valueScale != 1.0) {
    scaledValue = scaleIDWValue(value);
  }
  var sum = previousSum * previousFactor + weight * scaledValue;
  if ((*accumulator).valueScale == 1.0 && !isFiniteValue(sum) &&
      isFiniteValue(previousSum) && isFiniteValue(value) && isFiniteValue(previousFactor) && isFiniteValue(weight)) {
    // Each relative weight is at most one and the grid index has fewer than 2^32 rows.
    sum = scaleIDWValue(previousSum) * previousFactor + weight * scaleIDWValue(value);
    (*accumulator).valueScale = IDW_VALUE_SCALE;
  }
  (*accumulator).weightedSum = sum;
}

fn addWeightedSample(accumulator: ptr<function, WeightAccumulator>, power: f32, radius: f32, useTaper: bool, distanceSquared: f32, value: f32) {
  if (distanceSquared == 0.0) {
    return;
  }
  var logWeight = -0.5 * power * log2(distanceSquared);
  if (useTaper) {
    // Franke-Nielson: w = ((R - d) / (R d))^p, zero at and beyond R.
    let distance = sqrt(distanceSquared);
    if (!(distance < radius)) {
      return;
    }
    // Leave a factor of two of headroom for rounding in the overflow guard.
    var logDenominator: f32;
    if (distance > 1.0 && radius > ${v(2**127)} / distance) {
      logDenominator = log2(radius) + log2(distance);
    } else {
      logDenominator = log2(radius * distance);
    }
    logWeight = power * (log2(radius - distance) - logDenominator);
  }
  if ((*accumulator).isEmpty) {
    (*accumulator).maximumLogWeight = logWeight;
    (*accumulator).weightSum = 1.0;
    (*accumulator).weightedSum = value;
    (*accumulator).isEmpty = false;
  } else if (logWeight > (*accumulator).maximumLogWeight) {
    let scale = exp2((*accumulator).maximumLogWeight - logWeight);
    (*accumulator).weightSum = (*accumulator).weightSum * scale + 1.0;
    updateWeightedSum(accumulator, scale, 1.0, value);
    (*accumulator).maximumLogWeight = logWeight;
  } else {
    let weight = exp2(logWeight - (*accumulator).maximumLogWeight);
    (*accumulator).weightSum += weight;
    updateWeightedSum(accumulator, 1.0, weight, value);
  }
}`;function B(e,t,n,r,i,a,o){let s=p(`topk`,`topkOffset + scratchIndex * SCRATCH_STRIDE + 2u`),c=e=>a?s.readRow(e):`nearRows[${e}]`,l=e=>a?s.readDistance(e):`nearDistances[${e}]`,u=(e,t)=>a?s.writeRow(e,t):`nearRows[${e}] = ${t};`,d=(e,t)=>a?s.writeDistance(e,t):`nearDistances[${e}] = ${t};`,f=n?`${a?``:`var nearDistances: array<f32, MAX_NEIGHBORS>;
  var nearRows: array<u32, MAX_NEIGHBORS>;`}
  var nearCount = 0u;`:``,m=n?`if (neighborLimit == 0u) {
          count += 1u;
          addWeightedSample(&accumulator, power, radius, useTaper, getSquaredMeters(distanceSquared), value);
        } else {
          let last = neighborLimit - 1u;
          let isFull = nearCount >= neighborLimit;
          if (!isFull || distanceSquared < ${l(`last`)} ||
              (distanceSquared == ${l(`last`)} && sample < ${c(`last`)})) {
            var position = select(nearCount, last, isFull);
            loop {
              if (position == 0u) { break; }
              let previousDistance = ${l(`position - 1u`)};
              let previousRow = ${c(`position - 1u`)};
              if (previousDistance < distanceSquared ||
                  (previousDistance == distanceSquared && previousRow < sample)) {
                break;
              }
              ${d(`position`,`previousDistance`)}
              ${u(`position`,`previousRow`)}
              position -= 1u;
            }
            ${d(`position`,`distanceSquared`)}
            ${u(`position`,`sample`)}
            nearCount = min(nearCount + 1u, neighborLimit);
          }
        }`:`count += 1u;
        addWeightedSample(&accumulator, power, radius, useTaper, getSquaredMeters(distanceSquared), value);`,h=n?`if (neighborLimit > 0u) {
    count = nearCount;
    for (var near = 0u; near < nearCount; near++) {
      let row = ${c(`near`)};
      addWeightedSample(&accumulator, power, radius, useTaper, getSquaredMeters(${l(`near`)}), sampleValues[sampleValuesOffset + row]);
    }
  }`:``,g=`let value = sampleValues[sampleValuesOffset + sample];
        if (isNanBits(value)) {
          continue;
        }
        ${e?`if (sampleMask[sampleMaskOffset + sample] == 0u) {
          continue;
        }`:``}
        let position = vec2f(positions[positionsOffset + 2u * sample], positions[positionsOffset + 2u * sample + 1u]);
        let distanceSquared = getSeparationKey(position - origin, localCenter);
        if (!(distanceSquared <= radiusSquared)) {
          continue;
        }
        if (distanceSquared == 0.0 && sample < exactRow) {
          exactRow = sample;
          exactValue = value;
        }
        ${m}`;return`${o?`let scratchIndex = index - topk[topkOffset + CURSOR_WORD];`:``}
  let column = index % WIDTH;
  let rasterRow = index / WIDTH;
  let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let radius = params[paramsOffset + 4u];
  let power = params[paramsOffset + 5u];
  let neighborLimitValue = params[paramsOffset + 6u];
  let minimumNeighborValue = params[paramsOffset + 7u];
  let neighborLimit = u32(clamp(select(0.0, neighborLimitValue, isFiniteValue(neighborLimitValue)), 0.0, f32(MAX_NEIGHBORS)));
  let minimumNeighbors = max(u32(clamp(select(1.0, minimumNeighborValue, isFiniteValue(minimumNeighborValue)), 0.0, 4294967040.0)), 1u);
  // Use the same positive offsets for either row order. Computing southward offsets from the
  // opposite corner can round a coincident sample away from zero, averaging duplicate hits and
  // applying the minimum-neighbor gate instead of the exact-hit rule.
  let gridMinimum = min(gridStart, gridEnd);
  let cellSize = abs(gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  let sampleColumn = select(column, WIDTH - 1u - column, gridEnd.x < gridStart.x);
  let sampleRow = select(rasterRow, HEIGHT - 1u - rasterRow, gridEnd.y < gridStart.y);
  let cellOffset = (vec2f(f32(sampleColumn), f32(sampleRow)) + vec2f(0.5)) * cellSize;
  let center = gridMinimum + cellOffset;
  // Great-circle distances take absolute lon/lat, so the origin is zero there.
  let origin = ${r?`vec2f(0.0)`:`gridMinimum`};
  let localCenter = ${r?`center`:`cellOffset`};
  let useTaper = params[paramsOffset + 8u] > 0.5;
  let radiusSquared = getRadiusKey(radius);
  let queryBox = getQueryBox(center, radius);
  let queryMin = queryBox.minimum;
  let queryMax = queryBox.maximum;
  let valid = isFiniteValue(center.x) && isFiniteValue(center.y) && radius >= 0.0 &&
    isFiniteValue(power) && power >= 0.0 && (!useTaper || isFiniteValue(radius)) &&
    all(queryMax >= DOMAIN_MIN) && all(queryMin <= DOMAIN_MAX);
  var accumulator = WeightAccumulator(0.0, 0.0, 0.0, 1.0, true);
  var count = 0u;
  var exactRow = 0xffffffffu;
  var exactValue = 0.0;
  ${f}
  if (valid) {
    let clampedMin = max(queryMin, DOMAIN_MIN);
    let clampedMax = min(queryMax, DOMAIN_MAX);
    // Widen by one index cell per side to absorb f32 rounding in the binning pass; the exact
    // distance test rejects the extra candidates.
    var columnLow = getCoordinate(clampedMin.x, DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH);
    var rowLow = getCoordinate(clampedMin.y, DOMAIN_MIN.y, DOMAIN_MAX.y, INDEX_HEIGHT);
    columnLow = columnLow - min(columnLow, 1u);
    rowLow = rowLow - min(rowLow, 1u);
    let columnHigh = min(getCoordinate(clampedMax.x, DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH) + 1u, INDEX_WIDTH - 1u);
    let rowHigh = min(getCoordinate(clampedMax.y, DOMAIN_MIN.y, DOMAIN_MAX.y, INDEX_HEIGHT) + 1u, INDEX_HEIGHT - 1u);
    // With a per-frame k, the k nearest are order independent (total order (d^2, row)), so an
    // expanding-ring walk may stop early. Radius-only sums depend on the visiting order, so they
    // keep the fixed sorted row-major sweep.
    ${n&&!r?`if (neighborLimit > 0u) {
      ${y(g).replaceAll(`nearDistances[neighborLimit - 1u]`,l(`neighborLimit - 1u`))}
    } else {
      ${x(g)}
    }`:i?b(g):x(g)}
  }
  ${h}
  var result = getNaN();
  if (exactRow != 0xffffffffu) {
    result = exactValue;
  } else if (count >= minimumNeighbors && !accumulator.isEmpty) {
    result = accumulator.weightedSum / accumulator.weightSum;
    if (accumulator.valueScale != 1.0 && isFiniteValue(result)) {
      // A weighted mean of finite values cannot exceed the finite input range.
      result = restoreIDWValue(clamp(result, -IDW_SCALED_MAXIMUM, IDW_SCALED_MAXIMUM));
    }
  }
  ${o?`let resultBase = topkOffset + scratchIndex * SCRATCH_STRIDE;
  topk[resultBase] = bitcast<u32>(result);
  topk[resultBase + 1u] = count;`:`valuesOut[valuesOutOffset + index] = result;
  ${t?`countsOut[countsOutOffset + index] = count;`:``}`}`}export{R as n,L as t};