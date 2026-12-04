import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{S as r,b as i,c as a,d as o,u as s}from"./raster-band-utils-CSuUYOxG.js";import{i as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as l,N as u,O as d,_ as f,i as p,j as m,v as h,w as g,x as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{m as v,s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as ee,n as te}from"./raster-grid-metadata-DO6MhI3g.js";import{o as b}from"./raster-algebra-input-BHpCKD9G.js";import{c as x}from"./raster-algebra-utils-Dg4-pR1C.js";import{r as S}from"./raster-storage-preflight-7PdhsIKy.js";import{t as C}from"./representation-error-exact-wgsl-DsBlr1-6.js";var w=`representation-error-report`,T=67108863,E=2**-126,D=34028234663852886e22;function O(t,n=new Float32Array(2)){let r=w,{dataRange:i,tolerance:a=0}=t;e(r,n.length>=2,`target must hold at least 2 float32 words`),_(r,`tolerance`,a,0,D);let o=Math.fround(a);return e(r,o===0||o>=E,`tolerance must encode as zero or a normal float32 at least ${E}`),_(r,`dataRange`,i,E,D),n[0]=a,n[1]=i,n}function k(e,t,n,r){f(e,`tileSize`,r,1,64);let i=Math.ceil(t/r),a=Math.ceil(n/r),o=i*a;return d(e,`tileCount`,o,T,`GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_COUNT`),{tileColumnCount:i,tileRowCount:a,tileCount:o}}var A=26,j=`
${C}
const PARTIAL_WORD_COUNT: u32 = ${A}u;

struct ErrorPartial {
  maximumError: f32,
  scaledSquareSum: f32,
  pairedCount: u32,
  aboveToleranceCount: u32,
  bothNoDataCount: u32,
  referenceOnlyCount: u32,
  reconstructedOnlyCount: u32,
  numericFailureCount: u32,
  signedErrorSum: ExactErrorWords,
}

fn getRelativeErrorScale(scale: f32, maximumError: f32) -> f32 {
  if (scale == maximumError) { return 1.0; }
  // Keep the division's denominator within the WGSL accuracy range [2^-126, 2^126].
  // Subtracting two from the stored exponent divides a large normal float by four.
  let maximumBits = bitcast<u32>(maximumError);
  if (maximumBits > 0x7e800000u) {
    return (scale * 0.25) / bitcast<f32>(maximumBits - 0x01000000u);
  }
  return scale / maximumError;
}

fn mergeErrorPartials(first: ErrorPartial, second: ErrorPartial) -> ErrorPartial {
  let maximumError = max(first.maximumError, second.maximumError);
  var scaledSquareSum = 0.0;
  if (maximumError > 0.0) {
    let firstRatio = getRelativeErrorScale(first.maximumError, maximumError);
    let secondRatio = getRelativeErrorScale(second.maximumError, maximumError);
    scaledSquareSum = first.scaledSquareSum * firstRatio * firstRatio +
      second.scaledSquareSum * secondRatio * secondRatio;
  }
  return ErrorPartial(
    maximumError, scaledSquareSum,
    first.pairedCount + second.pairedCount,
    first.aboveToleranceCount + second.aboveToleranceCount,
    first.bothNoDataCount + second.bothNoDataCount,
    first.referenceOnlyCount + second.referenceOnlyCount,
    first.reconstructedOnlyCount + second.reconstructedOnlyCount,
    first.numericFailureCount + second.numericFailureCount,
    addExactWords(first.signedErrorSum, second.signedErrorSum)
  );
}
`,M=`
var<workgroup> workgroupPartials: array<ErrorPartial, 64>;

fn reduceErrorWorkgroup(lane: u32, partial: ErrorPartial) -> ErrorPartial {
  workgroupPartials[lane] = partial;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      workgroupPartials[lane] = mergeErrorPartials(
        workgroupPartials[lane], workgroupPartials[lane + stride]
      );
    }
    workgroupBarrier();
  }
  return workgroupPartials[0u];
}

fn storePartial(row: u32, partial: ErrorPartial) {
  let word = partialOutputOffset + row * PARTIAL_WORD_COUNT;
  partialOutput[word] = bitcast<u32>(partial.maximumError);
  partialOutput[word + 1u] = bitcast<u32>(partial.scaledSquareSum);
  partialOutput[word + 2u] = partial.pairedCount;
  partialOutput[word + 3u] = partial.aboveToleranceCount;
  partialOutput[word + 4u] = partial.bothNoDataCount;
  partialOutput[word + 5u] = partial.referenceOnlyCount;
  partialOutput[word + 6u] = partial.reconstructedOnlyCount;
  partialOutput[word + 7u] = partial.numericFailureCount;
  for (var component = 0u; component < EXACT_WORD_COUNT; component++) {
    partialOutput[word + 8u + component] = partial.signedErrorSum[component];
  }
}
`,N=`
fn loadPartial(row: u32) -> ErrorPartial {
  let word = partialInputOffset + row * PARTIAL_WORD_COUNT;
  var signedErrorSum: ExactErrorWords;
  for (var component = 0u; component < EXACT_WORD_COUNT; component++) {
    signedErrorSum[component] = partialInput[word + 8u + component];
  }
  return ErrorPartial(
    bitcast<f32>(partialInput[word]), bitcast<f32>(partialInput[word + 1u]),
    partialInput[word + 2u], partialInput[word + 3u], partialInput[word + 4u],
    partialInput[word + 5u], partialInput[word + 6u], partialInput[word + 7u], signedErrorSum
  );
}
`,P=`
fn isPositiveNormalFloat(bits: u32) -> bool {
  return bits >= FLOAT32_MINIMUM_NORMAL_BITS && bits < FLOAT32_INFINITY_BITS;
}

fn isValidTolerance(bits: u32) -> bool {
  return (bits & FLOAT32_MAGNITUDE) == 0u || isPositiveNormalFloat(bits);
}
`,F=`
fn log2NormalRatio(numeratorWord: u32, denominatorWord: u32) -> f32 {
  let exponentDifference = i32(numeratorWord >> 23u) - i32(denominatorWord >> 23u);
  let numeratorFraction = numeratorWord & FLOAT32_FRACTION;
  let denominator = bitcast<f32>((denominatorWord & FLOAT32_FRACTION) | 0x3f800000u);
  if (abs(exponentDifference) <= 1) {
    let scaledNumerator = bitcast<f32>(numeratorFraction | (u32(127 + exponentDifference) << 23u));
    let relativeDifference = (scaledNumerator - denominator) / denominator;
    if (abs(relativeDifference) <= 0.0009765625) {
      // Two terms of log2(1 + x) keep the signed difference through float32 rounding.
      return relativeDifference * (1.0 - 0.5 * relativeDifference) * 1.4426950408889634;
    }
    return log2(scaledNumerator / denominator);
  }
  let numerator = bitcast<f32>(numeratorFraction | 0x3f800000u);
  return f32(exponentDifference) + log2(numerator / denominator);
}
`;function I(e){return new Uint32Array(Float32Array.of(e).buffer)[0]}function L(e,t){let n=e===`reference`?`getReferenceSample`:`getReconstructedSample`,r=I(t.scale??1),i=I(t.offset??0),a=t.noDataValue,o=t.format===`float32`,s=o?I(a??NaN):(a??0)>>>0,c=a!==void 0&&Number.isFinite(a),l=o&&!(s&2147483647),u=r!==1065353216||!!(i&2147483647);return`
fn ${n}(cell: u32) -> ReportSample {
  ${t.validity?`if (${e}Validity[${e}ValidityOffset + cell] == 0u) { return ReportSample(); }`:``}
  let rawWord = ${e}Values[${e}ValuesOffset + cell];
  if (${o} && (rawWord & FLOAT32_MAGNITUDE) >= FLOAT32_INFINITY_BITS) {
    return ReportSample();
  }
  let isNoData = select(rawWord == ${s}u, (rawWord & FLOAT32_MAGNITUDE) == 0u,
    ${l});
  if (${c} && isNoData) { return ReportSample(); }
  var sample: BinarySample;
  if (${o}) {
    sample = decodeFloatSample(rawWord);
  } else {
    sample = decodeIntegerSample(rawWord, ${Number(t.format===`sint32`)}u);
  }
  let calibrated = calibrateExactSample(sample, ${r}u, ${i}u);
  if (${u} && !calibratedSampleFits(calibrated)) { return ReportSample(); }
  return ReportSample(true, calibrated);
}
`}function R(e,t,n,r,i,a,o){let s=[{name:`referenceValues`,view:r.values,type:`u32`,access:`read`},{name:`reconstructedValues`,view:i.values,type:`u32`,access:`read`},{name:`parameters`,view:a,type:`u32`,access:`read`},{name:`partialOutput`,view:o,type:`u32`,access:`read_write`}];return r.validity&&s.push({name:`referenceValidity`,view:r.validity,type:`u32`,access:`read`}),i.validity&&s.push({name:`reconstructedValidity`,view:i.validity,type:`u32`,access:`read`}),y(e,{id:`${t}-tile-partials`,operation:t,variant:`tile-partials`,bindings:s,invocationCount:n.tileCount*64,workgroupSize:64,guardIndex:!1,constants:{WIDTH:n.width,HEIGHT:n.height,TILE_SIZE:n.tileSize,TILE_COLUMN_COUNT:n.tileColumnCount},declarations:`
override WIDTH: u32;
override HEIGHT: u32;
override TILE_SIZE: u32;
override TILE_COLUMN_COUNT: u32;
${j}
${M}
${P}

struct ReportSample {
  valid: bool,
  value: ExactErrorWords,
}
${L(`reference`,r)}
${L(`reconstructed`,i)}

fn compareCell(cell: u32, toleranceWord: u32, toleranceIsValid: bool) -> ErrorPartial {
  var result = ErrorPartial();
  let reference = getReferenceSample(cell);
  let reconstructed = getReconstructedSample(cell);
  if (!reference.valid || !reconstructed.valid) {
    result.bothNoDataCount = u32(!reference.valid && !reconstructed.valid);
    result.referenceOnlyCount = u32(reference.valid);
    result.reconstructedOnlyCount = u32(reconstructed.valid);
    return result;
  }

  result.pairedCount = 1u;
  let signedError = addExactWords(reconstructed.value, negateExactWords(reference.value));
  var exactMagnitude = signedError;
  if (exactIsNegative(signedError)) { exactMagnitude = negateExactWords(signedError); }
  let highestBit = findHighestExactBit(exactMagnitude);
  if (highestBit < 0) { return result; }
  if (highestBit < i32(EXACT_MINIMUM_NORMAL_BIT)) {
    result.numericFailureCount = 1u;
    result.aboveToleranceCount = u32(toleranceIsValid && toleranceWord == 0u);
    return result;
  }

  let magnitudeWord = roundExactMagnitude(exactMagnitude, highestBit, false);
  if (magnitudeWord >= FLOAT32_INFINITY_BITS) {
    result.numericFailureCount = 1u;
    result.aboveToleranceCount = u32(toleranceIsValid);
    return result;
  }
  if (toleranceIsValid) {
    // Monotonic rounding preserves order away from equality. Compare exact operands only at
    // the rounded threshold, where a strict decision can otherwise lose a low bit.
    result.aboveToleranceCount = u32(magnitudeWord > toleranceWord);
    if (magnitudeWord == toleranceWord) {
      result.aboveToleranceCount = u32(exactMagnitudeIsAbove(
        exactMagnitude, placeExactSample(decodeFloatSample(toleranceWord))
      ));
    }
  }
  result.maximumError = bitcast<f32>(magnitudeWord);
  result.scaledSquareSum = 1.0;
  result.signedErrorSum = signedError;
  return result;
}
`,body:`
  // A uniform guard covers any padding in the bounded multidimensional dispatch.
  if (workgroupIndex >= INVOCATION_COUNT / 64u) { return; }
  let firstColumn = (workgroupIndex % TILE_COLUMN_COUNT) * TILE_SIZE;
  let firstRow = (workgroupIndex / TILE_COLUMN_COUNT) * TILE_SIZE;
  let toleranceBits = parameters[parametersOffset];
  let toleranceWord = toleranceBits & FLOAT32_MAGNITUDE;
  let toleranceIsValid = isValidTolerance(toleranceBits);
  var partial = ErrorPartial();
  // TILE_SIZE <= 64 at construction, so each lane processes at most 64 cells.
  for (var cellInTile = localInvocationIndex; cellInTile < TILE_SIZE * TILE_SIZE;
       cellInTile += 64u) {
    let columnInTile = cellInTile % TILE_SIZE;
    let rowInTile = cellInTile / TILE_SIZE;
    if (columnInTile < WIDTH - firstColumn && rowInTile < HEIGHT - firstRow) {
      let cell = (firstRow + rowInTile) * WIDTH + firstColumn + columnInTile;
      partial = mergeErrorPartials(partial, compareCell(cell, toleranceWord, toleranceIsValid));
    }
  }
  let reduced = reduceErrorWorkgroup(localInvocationIndex, partial);
  if (localInvocationIndex == 0u) { storePartial(workgroupIndex, reduced); }`})}function z(e,t,n,r,i,a){return y(e,{id:`${t}-merge-${n}`,operation:t,variant:`merge-partials`,bindings:[{name:`partialInput`,view:i,type:`u32`,access:`read`},{name:`partialOutput`,view:a,type:`u32`,access:`read_write`}],invocationCount:Math.ceil(r/64)*64,workgroupSize:64,guardIndex:!1,constants:{INPUT_COUNT:r},declarations:`
override INPUT_COUNT: u32;
${j}
${M}
${N}`,body:`
  if (workgroupIndex >= INVOCATION_COUNT / 64u) { return; }
  var partial = ErrorPartial();
  if (index < INPUT_COUNT) { partial = loadPartial(index); }
  let reduced = reduceErrorWorkgroup(localInvocationIndex, partial);
  if (localInvocationIndex == 0u) { storePartial(workgroupIndex, reduced); }`})}function B(e,t,n,r,i,a,o){let s=[{name:`partialInput`,view:r,type:`u32`,access:`read`},{name:`parameters`,view:i,type:`u32`,access:`read`},{name:`metrics`,view:a.metrics,type:`u32`,access:`read_write`},{name:`counts`,view:a.counts,type:`u32`,access:`read_write`},{name:`diagnostics`,view:a.diagnostics,type:`u32`,access:`read_write`}];return o&&s.push({name:`validity`,view:o.validity,type:`u32`,access:`read_write`},{name:`complete`,view:o.complete,type:`u32`,access:`read_write`},{name:`invalidCount`,view:o.invalidCount,type:`u32`,access:`read_write`}),y(e,{id:`${t}-publish-${o?`global`:`tiles`}`,operation:t,variant:o?`publish-global`:`publish-tiles`,bindings:s,invocationCount:n,workgroupSize:64,declarations:`
${j}
${N}
${P}
${F}`,body:`
  let partial = loadPartial(index);
  let dataRangeWord = parameters[parametersOffset + 1u];
  let parametersValid = isValidTolerance(parameters[parametersOffset]) &&
    isPositiveNormalFloat(dataRangeWord);
  let reportComplete = parametersValid && partial.numericFailureCount == 0u;
  let reportValid = reportComplete && partial.pairedCount > 0u;
  let psnrInfinite = reportValid && partial.maximumError == 0.0;
  // Write the IEEE words directly so WGSL never evaluates nonfinite constants or expressions.
  var maximumError = 0x7fc00000u;
  var rootMeanSquareError = 0x7fc00000u;
  var peakSignalToNoiseRatio = 0x7fc00000u;
  var meanBias = 0x7fc00000u;
  if (psnrInfinite) {
    maximumError = 0u;
    rootMeanSquareError = 0u;
    peakSignalToNoiseRatio = 0x7f800000u;
    meanBias = 0u;
  } else if (reportValid) {
    let pairedCount = f32(partial.pairedCount);
    let meanScaledSquare = min(partial.scaledSquareSum / pairedCount, 1.0);
    let scale = partial.maximumError;
    let scaleWord = bitcast<u32>(scale);
    // Combine the exponents separately to keep the ratio finite and precise near unity.
    let decibels = (20.0 * log2NormalRatio(dataRangeWord, scaleWord) -
      10.0 * log2(meanScaledSquare)) * 0.3010299956639812;
    maximumError = scaleWord;
    rootMeanSquareError = encodeScaledRootMeanSquare(scale, meanScaledSquare);
    peakSignalToNoiseRatio = bitcast<u32>(decibels);
    meanBias = encodeExactMean(partial.signedErrorSum, partial.pairedCount);
  }
  let metricsWord = metricsOffset + index * 4u;
  metrics[metricsWord] = maximumError;
  metrics[metricsWord + 1u] = rootMeanSquareError;
  metrics[metricsWord + 2u] = peakSignalToNoiseRatio;
  metrics[metricsWord + 3u] = meanBias;
  let countsWord = countsOffset + index * 4u;
  counts[countsWord] = partial.pairedCount;
  counts[countsWord + 1u] = partial.bothNoDataCount;
  counts[countsWord + 2u] = partial.referenceOnlyCount;
  counts[countsWord + 3u] = partial.reconstructedOnlyCount;
  let diagnosticsWord = diagnosticsOffset + index * 4u;
  diagnostics[diagnosticsWord] = partial.aboveToleranceCount;
  diagnostics[diagnosticsWord + 1u] = u32(psnrInfinite);
  diagnostics[diagnosticsWord + 2u] = u32(reportValid);
  diagnostics[diagnosticsWord + 3u] = partial.numericFailureCount;
  ${o?`validity[validityOffset] = u32(reportValid);
  complete[completeOffset] = u32(reportComplete);
  invalidCount[invalidCountOffset] = partial.bothNoDataCount + partial.referenceOnlyCount +
    partial.reconstructedOnlyCount + partial.numericFailureCount;`:``}`})}var V={contributor:`GPURepresentationErrorReport`},H=8,U=4294967232,W=class{id;tileColumnCount;tileRowCount;tileCount;estimatedCommandNodeCount;props;inputs;outputs;mergeRowCounts;constructor(t){let r=n(t,[`id`,`grid`,`reference`,`reconstructed`,`tileSize`,`parameters`,`output`]);this.id=r.id??`representation-error-report`;let a=this.id,{parameters:o,tileSize:l}=r,d=G(a,r.grid),f=d.width*d.height;({tileColumnCount:this.tileColumnCount,tileRowCount:this.tileRowCount,tileCount:this.tileCount}=k(a,d.width,d.height,l));let p=K(a,`reference`,r.reference),_=K(a,`reconstructed`,r.reconstructed),v=J(a,r.output);this.props=Object.freeze({grid:d,reference:p,reconstructed:_,tileSize:l,parameters:o,output:v});for(let[t,n]of[[`reference`,p],[`reconstructed`,_]])n.storage.kind===`buffer`?(q(a,t,n),s(n,d,`${a} ${t}`),m(n.storage.values,[n.format],`${a} ${t}.storage.values`),x(a,`${t}.validity`,n.validity,`uint32`,f),e(a,!n.validity||n.validity.buffer.graph===n.storage.values.buffer.graph,`${t}.validity must belong to the same graph as ${t}.storage`),u(a,`${t}.storage.values`,n.storage.values,f)):(b(a,t,n,d),i(`${a} ${t}`,n,d)),n.validity&&u(a,`${t}.validity`,n.validity,f);Q(a,`parameters`,o,`float32`,2),Z(a,`output.tiles`,v.tiles,this.tileCount),Z(a,`output.global`,v.global,1);for(let e of[`validity`,`complete`,`invalidCount`])Q(a,`output.status.${e}`,v.status[e],`uint32`,1);this.inputs=Object.freeze({"reference.storage.values":p.storage.kind===`buffer`?p.storage.values:void 0,"reference.validity":p.validity,"reconstructed.storage.values":_.storage.kind===`buffer`?_.storage.values:void 0,"reconstructed.validity":_.validity,parameters:o}),this.outputs=Object.freeze({"output.tiles.metrics":v.tiles.metrics,"output.tiles.counts":v.tiles.counts,"output.tiles.diagnostics":v.tiles.diagnostics,"output.global.metrics":v.global.metrics,"output.global.counts":v.global.counts,"output.global.diagnostics":v.global.diagnostics,"output.status.validity":v.status.validity,"output.status.complete":v.status.complete,"output.status.invalidCount":v.status.invalidCount}),g(a,this.outputs,this.inputs),c(a,this.outputs);let y=[];for(let e=this.tileCount;e>1;e=Math.ceil(e/64))y.push(Math.ceil(e/64));this.mergeRowCounts=Object.freeze(y),this.estimatedCommandNodeCount=3+y.length+Number(p.storage.kind===`texture`)+Number(_.storage.kind===`texture`),h(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,tileCount:r,tileColumnCount:i}=this,{grid:a,tileSize:o,parameters:s,output:c}=this.props;this.preflight(e);let l=$(e,`${n}-reference`,this.props.reference,a),u=$(e,`${n}-reconstructed`,this.props.reconstructed,a),d=t(e,`${n}-tile-partial-rows`,`uint32`,r*A),f=[...l.nodes,...u.nodes,R(e,n,{width:a.width,height:a.height,tileSize:o,tileColumnCount:i,tileCount:r},l.band,u.band,s,d),B(e,n,r,d,s,c.tiles)],p=d,m=r;for(let[r,i]of this.mergeRowCounts.entries()){let a=t(e,`${n}-merged-partial-rows-${r}`,`uint32`,i*A);f.push(z(e,n,r,m,p,a)),p=a,m=i}return f.push(B(e,n,1,p,s,c.global,c.status)),f}preflight(e){let{id:t,tileCount:n}=this,{grid:r,reference:i,reconstructed:a}=this.props,{limits:s}=e.device;l(t,e,[...Object.values(this.inputs),...Object.values(this.outputs)]);for(let n of[i,a])o(t,e,n,[]);v(e,{id:t,operation:t,bindings:[],invocationCount:n*64,workgroupSize:64}),d(t,`workgroup partial bytes`,64*A*4,s.maxComputeWorkgroupStorageSize,`maxComputeWorkgroupStorageSize`),d(t,`global publication storage bindings`,8,s.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let c=i.storage.kind===`texture`||a.storage.kind===`texture`;c&&(d(t,`band conversion grid.width workgroups`,Math.ceil(r.width/H),s.maxComputeWorkgroupsPerDimension,`maxComputeWorkgroupsPerDimension`),d(t,`band conversion grid.height workgroups`,Math.ceil(r.height/H),s.maxComputeWorkgroupsPerDimension,`maxComputeWorkgroupsPerDimension`),d(t,`band conversion workgroup height`,H,s.maxComputeWorkgroupSizeY,`maxComputeWorkgroupSizeY`)),S(e,t,[...Object.values(this.inputs),...Object.values(this.outputs)],{"tile partials":n*A*Uint32Array.BYTES_PER_ELEMENT,"native texture band plane":c?r.width*r.height*Float32Array.BYTES_PER_ELEMENT:0})}};function G(t,r){e(t,!!r,`grid must be raster metadata`);let i=n(r,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(t,Array.isArray(i.affine),`grid affine must be six finite values`);let a=i.levelZeroOrigin;e(t,a===void 0||Array.isArray(a)&&a.length===2&&a.every(Number.isFinite),`grid.levelZeroOrigin must contain two finite coordinates`);let o=te(i);ee(t,o);let[s,c,,l,u]=o.affine,p=s*u-c*l;return e(t,Number.isFinite(p)&&p!==0,`grid.affine must be invertible`),o.level!==void 0&&f(t,`grid.level`,o.level,0,2**53-1),d(t,`grid cell count`,o.width*o.height,U),e(t,o.pixelInterpretation===`area`||o.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`),o}function K(t,r,i){e(t,!!i,`${r} must be a raster band`);let o=n(i,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);e(t,!!o.storage,`${r}.storage must be a raster buffer or texture`);let s=a(o),{storage:c}=s;return e(t,c.kind===`buffer`&&!!c.values||c.kind===`texture`&&!!c.view,`${r}.storage must supply a buffer values view or texture view`),s}function q(t,n,r){let{format:i,noDataValue:a,scale:o=1,offset:s=0}=r;e(t,i===`float32`||i===`uint32`||i===`sint32`,`${n}.format must be float32, uint32 or sint32`);let c=D;_(t,`${n}.scale`,o,-c,c),_(t,`${n}.offset`,s,-c,c),a!==void 0&&(i===`float32`?Number.isNaN(a)||_(t,`${n}.noDataValue`,a,-c,c):f(t,`${n}.noDataValue`,a,i===`uint32`?0:-(2**31),i===`uint32`?2**32-1:2**31-1))}function J(t,r){e(t,!!r,`output must supply tiles, global and status`);let{tiles:i,global:a,status:o}=n(r,[`tiles`,`global`,`status`]);return e(t,!!i,`output.tiles must supply metrics, counts and diagnostics`),e(t,!!a,`output.global must supply metrics, counts and diagnostics`),Object.freeze({tiles:n(i,[`metrics`,`counts`,`diagnostics`]),global:n(a,[`metrics`,`counts`,`diagnostics`]),status:X(t,o)})}var Y=[`validity`,`complete`,`invalidCount`];function X(t,r){e(t,!!r,`output.status must supply validity, complete and invalidCount`);for(let n=r;n&&n!==Object.prototype;n=Object.getPrototypeOf(n))for(let i of Reflect.ownKeys(n))(n===r||i!==`constructor`)&&e(t,Y.some(e=>i===e),`output.status.${String(i)} is unsupported; expected validity, complete and invalidCount`);return n(r,Y)}function Z(e,t,n,r){Q(e,`${t}.metrics`,n.metrics,`float32x4`,r),Q(e,`${t}.counts`,n.counts,`uint32x4`,r),Q(e,`${t}.diagnostics`,n.diagnostics,`uint32x4`,r)}function Q(e,t,n,r,i){m(n,[r],{id:e,...V},t),u(e,t,n,i)}function $(e,n,i,a){let{format:o,noDataValue:s,scale:c,offset:l,validity:u,storage:d}=i,f={format:o,noDataValue:s,scale:c,offset:l};if(d.kind===`buffer`)return{band:{...f,values:d.values,validity:u},nodes:[]};let m=a.width*a.height,h=t(e,`${n}-native-values`,o,m),g=t(e,`${n}-native-validity`,`uint32`,m),_=p(e,()=>new r({id:`${n}-native-texture`,input:{...i,noDataValue:void 0},output:h,outputValidity:g,applyCalibration:!1}).addToGraph(e));return{band:{...f,values:h,validity:g},nodes:_}}export{A as n,O as r,W as t};