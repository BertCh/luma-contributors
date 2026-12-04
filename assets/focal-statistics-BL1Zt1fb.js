import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./spatial-interpolation-parameters-Bxa57BCx.js";import{_ as n,j as r,x as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as a}from"./interpolation-construction-snapshot-DqTGU9hp.js";import{a as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as s,t as c}from"./interpolation-view-validation-C5WhSIZb.js";import{s as l,u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as d}from"./raster-grid-metadata-DO6MhI3g.js";import{t as f}from"./exact-float32-product-wgsl-xcsNQi7t.js";import{n as p}from"./uint64-wgsl-j3I60ZlC.js";import{p as m,r as h}from"./wgsl-common-BKrfDSni.js";import{n as g}from"./define-run-CmSjKmXo.js";import{i as _,p as v}from"./inputs-whB07slW.js";import{B as y,V as b,l as x,s as S,u as C}from"./pointer-overlay-BrluZLp7.js";import{bm as w}from"./entry-preview-BpX85BBF.js";import{t as T}from"./grid-B-XGTu83.js";var E=10,D=`
${p}
${f(E)}

const FOCAL_SUM_WORD_COUNT: u32 = ${E}u;
alias FocalSumWords = array<u32, ${E}>;

// Check the exact range before adding finite operands. An overflowing WGSL runtime addition
// may return an indeterminate value, so inspecting its result cannot reliably detect overflow.
fn exceedsFocalSumRange(first: f32, second: f32) -> bool {
  let firstWord = bitcast<u32>(first);
  let secondWord = bitcast<u32>(second);
  if (((firstWord ^ secondWord) & 0x80000000u) != 0u) { return false; }
  let firstMagnitude = firstWord & 0x7fffffffu;
  let secondMagnitude = secondWord & 0x7fffffffu;
  let largerMagnitude = max(firstMagnitude, secondMagnitude);
  if (largerMagnitude < 0x7f000000u) { return false; }
  let smallerMagnitude = min(firstMagnitude, secondMagnitude);
  // The larger operand and the finite endpoint share the 2^104 spacing. Encode the
  // exact gap to the endpoint so even an addend smaller than one endpoint ULP is tested.
  let headroom = 0x7f7fffffu - largerMagnitude;
  if (headroom == 0u) { return smallerMagnitude != 0u; }
  let leadingBit = firstLeadingBit(headroom);
  let headroomExponent = 231u + leadingBit;
  let headroomFraction = (headroom << (23u - leadingBit)) & 0x7fffffu;
  return smallerMagnitude > ((headroomExponent << 23u) | headroomFraction);
}

fn accumulateFocalValue(accumulator: ptr<function, FocalSumWords>, value: f32) {
  let bits = bitcast<u32>(value);
  let significand = getExactFloat32Significand(bits);
  if (significand != 0u) {
    addExactShiftedMagnitude(accumulator, vec3u(significand, 0u, 0u),
      getExactFloat32Shift(bits), (bits & 0x80000000u) != 0u);
  }
}

// Make the local sum an unsigned magnitude and return its binary32 sign bit.
fn makeFocalSumMagnitude(accumulator: ptr<function, FocalSumWords>) -> u32 {
  let sign = (*accumulator)[FOCAL_SUM_WORD_COUNT - 1u] & 0x80000000u;
  if (sign != 0u) {
    var carry = 1u;
    // contract-allow: single-invocation two's-complement negation over ten accumulator words.
    for (var wordIndex = 0u; wordIndex < FOCAL_SUM_WORD_COUNT; wordIndex++) {
      let word = (*accumulator)[wordIndex];
      let magnitude = ~word + carry;
      carry = u32(word == 0u && carry != 0u);
      (*accumulator)[wordIndex] = magnitude;
    }
  }
  return sign;
}

// Long division in base 2^16. The incoming remainder is below the valid-cell
// count (at most 16,641), so each dividend fits in a u32.
fn divideFocalSumMagnitude(magnitude: ptr<function, FocalSumWords>, divisor: u32) -> u32 {
  var remainder = 0u;
  // contract-allow: single-invocation division over ten accumulator words.
  for (var wordLimit = FOCAL_SUM_WORD_COUNT; wordLimit > 0u; wordLimit--) {
    let wordIndex = wordLimit - 1u;
    let word = (*magnitude)[wordIndex];
    let upperDividend = (remainder << 16u) | (word >> 16u);
    let upperQuotient = upperDividend / divisor;
    let lowerDividend = ((upperDividend % divisor) << 16u) | (word & 0xffffu);
    let lowerQuotient = lowerDividend / divisor;
    (*magnitude)[wordIndex] = (upperQuotient << 16u) | lowerQuotient;
    remainder = lowerDividend % divisor;
  }
  return remainder;
}

// Round the magnitude plus remainder/divisor in units of 2^-149, ties to even.
fn roundFocalSumBits(
  magnitude: ptr<function, FocalSumWords>, sign: u32, remainder: u32, divisor: u32
) -> u32 {
  var highestBit = 0u;
  // contract-allow: single-invocation leading-bit search over ten accumulator words.
  for (var wordLimit = FOCAL_SUM_WORD_COUNT; wordLimit > 0u; wordLimit--) {
    let wordIndex = wordLimit - 1u;
    let word = (*magnitude)[wordIndex];
    if (word != 0u) {
      highestBit = 32u * wordIndex + firstLeadingBit(word);
      break;
    }
  }

  if (highestBit <= 23u) {
    // The subnormals and the first normal binade share the 2^-149 spacing.
    // Their encodings are exactly the integer magnitude in those units.
    let units = (*magnitude)[0u];
    let twiceRemainder = 2u * remainder;
    let increment = u32(twiceRemainder > divisor ||
      (twiceRemainder == divisor && (units & 1u) != 0u));
    return sign | (units + increment);
  }
  if (highestBit >= 277u) {
    return sign | 0x7f800000u;
  }

  let discardedBits = highestBit - 23u;
  let firstWord = discardedBits / 32u;
  let retainedWords = vec2u((*magnitude)[firstWord + 1u], (*magnitude)[firstWord]);
  let significand = shiftRightUint64(retainedWords, discardedBits % 32u).y;
  let guardPosition = discardedBits - 1u;
  let guardWord = guardPosition / 32u;
  let guardMask = 1u << (guardPosition % 32u);
  let guard = ((*magnitude)[guardWord] & guardMask) != 0u;
  var sticky = remainder != 0u || ((*magnitude)[guardWord] & (guardMask - 1u)) != 0u;
  // contract-allow: single-invocation sticky-bit search over at most ten accumulator words.
  for (var wordIndex = 0u; wordIndex < guardWord; wordIndex++) {
    sticky = sticky || (*magnitude)[wordIndex] != 0u;
  }
  let increment = u32(guard && (sticky || (significand & 1u) != 0u));
  // Adding the increment to the packed magnitude also carries into the exponent,
  // including the transition from the largest finite encoding to infinity.
  let exponent = highestBit - 22u;
  return sign | (((exponent << 23u) | (significand & 0x7fffffu)) + increment);
}
`,O=`GPUFocalStatistics`,k=64,A=class{id;props;requiredHalo;cellCount;constructor(t){this.id=t.id??`focal-statistics`,this.props=t=a(t,[`grid`,`id`,`maximumRadius`,`noDataValue`,`output`,`parameters`,`validity`,`values`],[`mean`,`sum`,`min`,`max`,`range`,`standardDeviation`,`counts`]);let{id:o}=this;this.cellCount=d(o,t.grid),n(o,`maximumRadius`,t.maximumRadius,0,k),this.requiredHalo=t.maximumRadius,e(o,!(t.noDataValue!==void 0&&!Number.isFinite(t.noDataValue)),`noDataValue must be finite (NaN cells are always nodata)`);let{output:l}=t,u=j(l);e(o,u.length!==0,`needs at least one output`),r(t.values,[`float32`],`${o} values`),e(o,!(t.values.length<this.cellCount),`values must hold grid.width * grid.height rows`),t.validity&&(r(t.validity,[`uint32`],`${o} validity`),e(o,!(t.validity.length<this.cellCount),`validity must hold grid.width * grid.height rows`)),r(t.parameters,[`float32`],`${o} parameters`),e(o,!(t.parameters.length<4),`parameters must hold 4 float32 values`);for(let[t,n]of u)t===`counts`?r(n,[`uint32`],`${o} output.counts`):r(n,[`float32`],`${o} output.${t}`),e(o,!(n.length<this.cellCount),`output.${t} must hold grid.width * grid.height rows`);t.noDataValue!==void 0&&i(o,`noDataValue`,t.noDataValue),c(o,l,[{write:{mean:l.mean,sum:l.sum,standardDeviation:l.standardDeviation,counts:l.counts}},{write:{min:l.min,max:l.max,range:l.range}}]),s(o,u.map(([,e])=>e),[t.values,t.validity,t.parameters])}getCommandNodes(e){let{id:t,props:n,cellCount:r}=this,{output:i}=n;o(e,t,{values:n.values,validity:n.validity,parameters:n.parameters,...i});let a=[{name:`raster`,view:n.values,type:`f32`,access:`read`},...n.validity?[{name:`validity`,view:n.validity,type:`u32`,access:`read`}]:[],{name:`params`,view:n.parameters,type:`f32`,access:`read`}],s=`const WIDTH: u32 = ${n.grid.width}u;
const HEIGHT: u32 = ${n.grid.height}u;
const MAXIMUM_RADIUS: i32 = ${n.maximumRadius};
${M(!!n.validity,n.noDataValue)}`,c=[],u=(e,t,n=`f32`)=>t?[{name:e,view:t,type:n,access:`read_write`}]:[];return(i.sum||i.mean||i.standardDeviation||i.counts)&&c.push(l(e,{id:`${t}-moments`,operation:O,variant:`moments`,bindings:[...a,...u(`sumOut`,i.sum,`u32`),...u(`meanOut`,i.mean,`u32`),...u(`deviationOut`,i.standardDeviation),...u(`countOut`,i.counts,`u32`)],invocationCount:r,workgroupSize:64,declarations:`${s}
${D}
${P}`,body:`${N}
  var count = 0u;
  var sum = 0.0;
  var needsSumReplay = false;
  ${F(`count += 1u;
      if (!needsSumReplay) {
        needsSumReplay = exceedsFocalSumRange(sum, value);
        if (!needsSumReplay) {
          sum += value;
        }
      }`)}
  let isDefined = count >= minimumCount && (!propagateCenterNoData || centerValid);
  let nan = getNaN();
  let divisor = f32(max(count, 1u));
  var mean = 0.0;
  var sumWord = 0u;
  var meanWord = 0u;
  if (isDefined && needsSumReplay) {
    var accumulator: FocalSumWords;
    ${F(`accumulateFocalValue(&accumulator, value);`)}
    let sign = makeFocalSumMagnitude(&accumulator);
    sumWord = roundFocalSumBits(&accumulator, sign, 0u, 1u);
    // Divide the exact sum before rounding the mean. isDefined implies count >= 1.
    let remainder = divideFocalSumMagnitude(&accumulator, count);
    meanWord = roundFocalSumBits(&accumulator, sign, remainder, count);
    mean = bitcast<f32>(meanWord);
  } else {
    mean = sum / divisor;
    sumWord = bitcast<u32>(sum);
    meanWord = bitcast<u32>(mean);
  }
  ${i.sum?`sumOut[sumOutOffset + index] = select(0x7fc00000u, sumWord, isDefined);`:``}
  ${i.mean?`meanOut[meanOutOffset + index] = select(0x7fc00000u, meanWord, isDefined);`:``}
  ${i.counts?`countOut[countOutOffset + index] = count;`:``}
  ${i.standardDeviation?`var squaredDeviationSum = 0.0;
  var scaledDownDeviation = needsSumReplay;
  var scaledUpDeviation = false;
  if (isDefined) {
    if (!scaledDownDeviation) {
      var hasDeviation = false;
      ${F(`let deviation = value - mean;
      hasDeviation = hasDeviation || (bitcast<u32>(deviation) & 0x7fffffffu) != 0u;
      squaredDeviationSum += deviation * deviation;`)}
      scaledDownDeviation = !isFiniteValue(squaredDeviationSum);
      // Division can underflow even when the sum of squares is normal.
      scaledUpDeviation = hasDeviation && squaredDeviationSum / divisor < 1.1754943508222875e-38;
    }
    if (scaledDownDeviation) {
      let scaledMean = scaleFocalValue(mean);
      squaredDeviationSum = 0.0;
      ${F(`let deviation = scaleFocalValue(value) - scaledMean;
      squaredDeviationSum += deviation * deviation;`)}
    } else if (scaledUpDeviation) {
      squaredDeviationSum = 0.0;
      ${F(`let deviation = scaleUpFocalDeviation(value - mean);
      squaredDeviationSum += deviation * deviation;`)}
    }
  }
  let deviation = sqrt(squaredDeviationSum / divisor);
  let publishedDeviation = select(
    restoreFocalMoment(deviation, scaledDownDeviation),
    deviation * FOCAL_SMALL_DEVIATION_UNITS,
    scaledUpDeviation
  );
  deviationOut[deviationOutOffset + index] = select(nan, publishedDeviation, isDefined);`:``}`})),(i.min||i.max||i.range)&&c.push(l(e,{id:`${t}-extremes`,operation:O,variant:`extremes`,bindings:[...a,...u(`minOut`,i.min),...u(`maxOut`,i.max),...u(`rangeOut`,i.range)],invocationCount:r,workgroupSize:64,declarations:s,body:`${N}
  var count = 0u;
  var minimum = 0.0;
  var maximum = 0.0;
  ${F(`if (count == 0u) {
        minimum = value;
        maximum = value;
      } else {
        minimum = min(minimum, value);
        maximum = max(maximum, value);
      }
      count += 1u;`)}
  let isDefined = count >= minimumCount && (!propagateCenterNoData || centerValid);
  let nan = getNaN();
  ${i.min?`minOut[minOutOffset + index] = select(nan, minimum, isDefined);`:``}
  ${i.max?`maxOut[maxOutOffset + index] = select(nan, maximum, isDefined);`:``}
  ${i.range?`rangeOut[rangeOutOffset + index] = select(nan, maximum - minimum, isDefined);`:``}`})),c}};function j(e){return[`mean`,`sum`,`min`,`max`,`range`,`standardDeviation`,`counts`].flatMap(t=>{let n=e[t];return n?[[t,n]]:[]})}function M(e,t){return`
// WGSL rejects NaN constants, so build one from a runtime bit pattern.
${h}
${m}
fn readCell(cell: u32, value: ptr<function, f32>) -> bool {
  let sample = raster[rasterOffset + cell];
  *value = sample;
  // Compare bits: every non-finite sample (NaN or an infinity) is nodata, the published band rule.
  var isValid = isFiniteValue(sample);
  ${t===void 0?``:`isValid = isValid && sample != ${u(t)};`}
  ${e?`isValid = isValid && validity[validityOffset + cell] != 0u;`:``}
  return isValid;
}`}var N=`let column = i32(index % WIDTH);
  let row = i32(index / WIDTH);
  let radiusValue = params[paramsOffset];
  let isCircle = params[paramsOffset + 1u] == 1.0;
  let minimumCountValue = params[paramsOffset + 2u];
  let propagateCenterNoData = params[paramsOffset + 3u] != 0.0;
  let minimumCount = max(u32(clamp(select(1.0, minimumCountValue, isFiniteValue(minimumCountValue)), 0.0, 4294967040.0)), 1u);
  // NaN or negative radii give an empty window.
  let hasWindow = radiusValue >= 0.0;
  let radius = min(select(0.0, radiusValue, hasWindow), f32(MAXIMUM_RADIUS));
  let windowRadius = select(-1, i32(floor(radius)), hasWindow);
  let radiusSquared = radius * radius;
  var centerValue = 0.0;
  let centerValid = readCell(index, &centerValue);`,P=`
const FOCAL_MOMENT_UNITS: f32 = ${u(2**74)};
const FOCAL_MOMENT_SCALE: f32 = 1.0 / FOCAL_MOMENT_UNITS;
const FOCAL_SCALED_MAXIMUM: f32 = 3.4028234663852886e38 * FOCAL_MOMENT_SCALE;
const FOCAL_SMALL_DEVIATION_UNITS: f32 = ${u(2**-96)};

fn scaleFocalValue(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 255u;
  // Edit normal exponents so fast math cannot move the scale past an overflowing subtraction.
  if (exponent > 74u) { return bitcast<f32>(bits - (74u << 23u)); }
  return value * FOCAL_MOMENT_SCALE;
}

fn scaleUpFocalDeviation(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  // Raising the exponent by 96 makes the square normal even for a subnormal deviation.
  // A subnormal variance bounds every scaled deviation well below the overflow limit.
  if ((bits & 0x7f800000u) == 0u) {
    let sign = select(1.0, -1.0, (bits & 0x80000000u) != 0u);
    return sign * f32(bits & 0x7fffffu) * ${u(2**-53)};
  }
  return bitcast<f32>(bits + (96u << 23u));
}

fn restoreFocalMoment(value: f32, scaled: bool) -> f32 {
  if (scaled) {
    // The population deviation is bounded by the maximum finite magnitude.
    // Clamp in scaled units so rounding near that bound cannot overflow on restoration.
    return clamp(value, -FOCAL_SCALED_MAXIMUM, FOCAL_SCALED_MAXIMUM) * FOCAL_MOMENT_UNITS;
  }
  return value;
}`;function F(e){return`for (var dy = -windowRadius; dy <= windowRadius; dy++) {
    let sampleRow = row + dy;
    if (sampleRow < 0 || sampleRow >= i32(HEIGHT)) {
      continue;
    }
    for (var dx = -windowRadius; dx <= windowRadius; dx++) {
      let sampleColumn = column + dx;
      if (sampleColumn < 0 || sampleColumn >= i32(WIDTH)) {
        continue;
      }
      if (isCircle && f32(dx * dx + dy * dy) > radiusSquared) {
        continue;
      }
      var value = 0.0;
      if (!readCell(u32(sampleRow) * WIDTH + u32(sampleColumn), &value)) {
        continue;
      }
      ${e}
    }
  }`}var I=[[0,1],[0,1],[0,1],[0,.5],[0,.2]];function L(e,t){return[e.mean,e.min,e.max,e.range,e.standardDeviation][t]}var R=g({parameters:w,caption:`Window statistic of a terrain-like raster; the muted raster is the input.`,createInputs:async e=>{let{world:t}=e,n=v(e,65536,180),r=T(t,n),i=await _(t,n);return{grid:r,raster:i,windowCells:new Float32Array(r.columns*r.rows),rasterRange:[Math.min(...i.values),Math.max(...i.values)]}},build(e,{grid:n,raster:r}){let i=n.columns*n.rows,a=e.upload(`input`,`float32`,r.values),o=e.allocate(`parameters`,`float32`,8),s={mean:e.allocate(`mean`,`float32`,i),min:e.allocate(`min`,`float32`,i),max:e.allocate(`max`,`float32`,i),range:e.allocate(`range`,`float32`,i),standardDeviation:e.allocate(`standard-deviation`,`float32`,i)};return e.graph.add(new A({values:a.view,grid:n.grid,maximumRadius:8,parameters:o.view,output:{mean:s.mean.view,min:s.min.view,max:s.max.view,range:s.range.view,standardDeviation:s.standardDeviation.view}})),{outputs:{input:a,...s,window:e.upload(`window`,`float32`,new Float32Array(i).fill(NaN))},update:e=>o.write(t({radius:e.radius,shape:e.shape===0?`square`:`circle`}))}},interaction:{kind:`window`,hint:`move and size the window`,rest:[.5,1-x(S(w,`radius`),S(w,`radius`).default)],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let{grid:a}=t,o=C(S(w,`radius`),1-e.unitY),s=y(a.columns,a.rows,a.window,e.x,e.y),c=b(a.columns,a.rows,a.window,s.column,s.row),l=(o+.5)*a.cellSize;z(t,s,o,r.shape===0,t.windowCells),n.window.write(t.windowCells);let u=i(L(n,r.statistic))?.[s.index],d=String(w[2].options?.[r.statistic]);return{values:{radius:o},glyphs:r.shape===0?[{shape:`box`,minimum:[c[0]-l,c[1]-l],maximum:[c[0]+l,c[1]+l]}]:[{shape:`ring`,at:c,radius:l}],readout:`radius ${o} cells · ${d} ${u===void 0?`...`:u.toFixed(2)}`}}},draw:({inputs:e,outputs:t,values:n})=>{let r=L(t,n.statistic);return[{layer:`raster`,context:!0,values:t.input,columns:e.grid.columns,rows:e.grid.rows},{layer:`raster`,values:r,columns:e.grid.columns,rows:e.grid.rows,range:I[n.statistic]},{layer:`raster`,values:t.window,columns:e.grid.columns,rows:e.grid.rows,ramp:`grey`,range:e.rasterRange}]}});function z(e,t,n,r,i){let{columns:a,rows:o}=e.grid;i.fill(NaN);for(let s=Math.max(0,t.row-n);s<=Math.min(o-1,t.row+n);s++)for(let o=Math.max(0,t.column-n);o<=Math.min(a-1,t.column+n);o++)(r||Math.hypot(o-t.column,s-t.row)<=n+.5)&&(i[s*a+o]=e.raster.values[s*a+o])}export{R as default};