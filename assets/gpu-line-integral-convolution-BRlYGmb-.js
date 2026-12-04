import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,v as r,y as i}from"./construction-snapshot-DoJVhTks.js";import{n as a}from"./uint64-wgsl-j3I60ZlC.js";import{a as o,n as s}from"./raster-grid-metadata-DO6MhI3g.js";import{r as c}from"./raster-storage-preflight-7PdhsIKy.js";import{t as l}from"./gpu-raster-buffer-to-texture-C6NRWGHC.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as d,_ as f,i as p,k as m,w as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as _}from"./vector-field-sampling-KzXxZj8z.js";import{n as v,t as y}from"./flow-raster-placement--EOQUyg6.js";import{n as b,t as x}from"./philox-random-CF1QEW4n.js";var S=2**-12,C=x.lineIntegralConvolutionNoise.id;function w(t,n,r){e(t,n.affine.length===6&&n.affine.every(Number.isFinite),`grid.affine must contain six finite values`),e(t,n.pixelInterpretation===`area`||n.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let[i,a,o,s,c,l]=n.affine,[u,d,f,p,m,h]=Float32Array.of(o-r[0],l-r[1],i,a,s,c);e(t,[u,d,f,p,m,h].every(Number.isFinite),`grid.affine relative to localOrigin must be finite in float32`);let g=Math.max(Math.abs(f),Math.abs(p),Math.abs(m),Math.abs(h)),_=2**-Math.floor(Math.log2(g||1)),v=f*_*(h*_),y=p*_*(m*_),b=v-y,x=Math.abs(v)+Math.abs(y),C=x===0?0:Math.abs(b)/x,w=S;e(t,C>=w,`grid.affine packed normalized determinant must be at least GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT (${w})`,{code:`REQUIREMENT`,path:`grid.affine`,received:C,expected:{minimum:w}}),e(t,i*c!==a*s,`grid.affine must be invertible before float32 conversion`);let T=b/(_*_),E=Math.fround(T),D=g>2**60||g/Math.abs(T)>2**60||!Number.isFinite(E)||E===0;return{originX:u,originY:d,columnX:f,rowX:p,columnY:m,rowY:h,determinant:D?Math.sign(T):E,scaledInverse:Number(D)}}function T(e,t,n=new Float32Array(16)){if(n.length<16)throw Error(`Line integral convolution parameter target must hold 16 elements`);let[r,i,a,o]=v(`GPULineIntegralConvolution`,e,`fieldPlacement`);m(`GPULineIntegralConvolution`,`fieldPlacement cellWidth`,a),m(`GPULineIntegralConvolution`,`fieldPlacement cellHeight`,o);let s=y(`GPULineIntegralConvolution`,e.localOrigin),c=r-s[0],l=i-s[1];g(`GPULineIntegralConvolution`,`fieldPlacement originX - localOrigin`,c),g(`GPULineIntegralConvolution`,`fieldPlacement originY - localOrigin`,l);let u=`GPULineIntegralConvolution`;f(u,`grid.width`,t.width,1),f(u,`grid.height`,t.height,1),f(u,`grid cells`,t.width*t.height,1);let{originX:d,originY:p,columnX:h,rowX:_,columnY:b,rowY:x,determinant:S,scaledInverse:C}=w(u,t,s);return n.set([c,l,a,o,d,p,h,x,e.stepLength??.5,e.minimumSpeed??0,e.phase??0,e.period??0,_,b,S,C]),n}function E(e={},t=new Uint32Array(4)){if(t.length<4)throw Error(`Line integral convolution uint32 parameter target must hold 4 elements`);let n=e.seed??0;if(!Number.isInteger(n)||n<0||n>4294967295)throw Error(`Line integral convolution seed must be a uint32 integer`);return t.set([n,0,0,0]),t}var D=`GPULineIntegralConvolution`,O=256,k=class{id;stepCount;props;constructor(e){let t=n(e,[`id`,`velocities`,`fieldWidth`,`fieldHeight`,`grid`,`stepCount`,`parameters`,`uint32Parameters`,`output`]),a=Object.freeze({...t,grid:s(t.grid),output:n(t.output,[`values`,`speeds`,`texture`])}),c=a.id??`line-integral-convolution`;for(let[e,t]of[[`fieldWidth`,a.fieldWidth],[`fieldHeight`,a.fieldHeight],[`grid width`,a.grid.width],[`grid height`,a.grid.height]])if(!Number.isInteger(t)||t<1||t>65535)throw Error(`${c} ${e} must be an integer in [1, 65535]`);let l=a.stepCount??20;if(!Number.isInteger(l)||l<0||l>O)throw Error(`${c} stepCount must be an integer in [0, ${O}]`);if(i(a.velocities,[`float32x2`],`${c} velocities`),a.velocities.length!==a.fieldWidth*a.fieldHeight)throw Error(`${c} velocities must have fieldWidth * fieldHeight rows`);if(i(a.parameters,[`float32`],`${c} parameters`),a.parameters.length<16)throw Error(`${c} parameters must contain 16 float32 rows`);if(r(a.uint32Parameters,`${c} uint32Parameters`),a.uint32Parameters.length<4)throw Error(`${c} uint32Parameters must contain 4 uint32 rows`);let u=o(c,a.grid);w(c,a.grid,[a.grid.affine[2],a.grid.affine[5]]);let{output:d}=a;if(i(d.values,[`float32`],`${c} output.values`),d.values.length!==u)throw Error(`${c} output.values must have grid width * height rows`);if(d.speeds&&(i(d.speeds,[`float32`],`${c} output.speeds`),d.speeds.length!==u))throw Error(`${c} output.speeds must have grid width * height rows`);if(d.texture&&(d.texture.format!==`r32float`||d.texture.width!==a.grid.width||d.texture.height!==a.grid.height))throw Error(`${c} output.texture must be r32float with width x height`);h(c,[d.values,d.speeds],[a.velocities,a.parameters,a.uint32Parameters]),this.id=c,this.stepCount=l,this.props=a}getCommandNodes(e){let n=this.props,r=n.grid.width*n.grid.height;c(e,this.id,[n.velocities,n.parameters,n.uint32Parameters,n.output.values,n.output.speeds],{"noise plane":r*4});let{id:i,props:o,stepCount:s}=this,{output:f}=o,{width:m,height:h}=o.grid;if(d(i,e,[o.velocities,o.parameters,o.uint32Parameters,f.values,f.speeds]),f.texture&&f.texture.texture.graph!==e)throw Error(`${i} views must belong to the target graph`);let g=m*h,v=t(e,`${i}-noise`,`float32`,g),y=[];y.push(u(e,{id:`${i}-noise`,operation:D,variant:`noise`,bindings:[{name:`words`,view:o.uint32Parameters,type:`u32`,access:`read`},{name:`noise`,view:v,type:`f32`,access:`read_write`}],invocationCount:g,declarations:`${b}
const WIDTH: u32 = ${m}u;`,body:`let seed = words[wordsOffset];
  let counter = vec4<u32>(index % WIDTH, index / WIDTH, 0u, 0u);
  noise[noiseOffset + index] = philoxUnitFloat(
    philox4x32(counter, vec2<u32>(seed, ${C}u)).x
  );`}));let x=[{name:`velocities`,view:o.velocities,type:`f32`,access:`read`},{name:`parameters`,view:o.parameters,type:`f32`,access:`read`},{name:`noise`,view:v,type:`f32`,access:`read`},{name:`values`,view:f.values,type:`f32`,access:`read_write`}];if(f.speeds&&x.push({name:`speeds`,view:f.speeds,type:`u32`,access:`read_write`}),y.push(u(e,{id:`${i}-convolve`,operation:D,variant:`convolve`,bindings:x,invocationCount:g,declarations:`${_(`velocities`,o.fieldWidth,o.fieldHeight)}
${a}
const WIDTH: u32 = ${m}u;
const HEIGHT: u32 = ${h}u;
const STEP_COUNT: u32 = ${s}u;
const PI: f32 = 3.14159265358979;
fn readParameter(slot: u32) -> f32 { return parameters[parametersOffset + slot]; }
fn getWeight(signedStep: f32, phase: f32, period: f32) -> f32 {
  let window = 0.5 * (1.0 + cos(PI * signedStep / f32(STEP_COUNT + 1u)));
  var ripple = 1.0;
  if (period > 0.0) {
    ripple = 0.5 * (1.0 + cos(2.0 * PI * (signedStep / period - phase)));
  }
  return window * ripple;
}
fn sampleOutputPixel(position: vec2<f32>, fieldExtent: vec4<f32>) -> vec3<f32> {
  let pixel = ${o.grid.pixelInterpretation===`point`?`position - vec2<f32>(0.5)`:`position`};
  let diagonal = vec2<f32>(readParameter(6u), readParameter(7u));
  let offDiagonal = vec2<f32>(readParameter(12u), readParameter(13u));
  let origin = vec2<f32>(readParameter(4u), readParameter(5u));
  let worldOffset = pixel * diagonal + pixel.yx * offDiagonal;
  return sampleField(worldOffset, vec4<f32>(fieldExtent.xy - origin, fieldExtent.zw));
}
struct DirectionComponent {
  fraction: f32,
  exponent: i32,
}
fn getDirectionComponent(value: f32, exponent: i32) -> DirectionComponent {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  // Zero must rank below any nonzero product or quotient of float32 components.
  if (magnitude == 0u) { return DirectionComponent(0.0, -512i); }
  if (magnitude < 0x00800000u) {
    // Decode the subnormal before floating-point arithmetic can flush it.
    let parts = frexp(f32(magnitude));
    let fraction = bitcast<f32>(bitcast<u32>(parts.fract) | (bits & 0x80000000u));
    return DirectionComponent(fraction, exponent + parts.exp - 149i);
  }
  let parts = frexp(value);
  return DirectionComponent(parts.fract, exponent + parts.exp);
}
const LIC_POSITIVE_INFINITY_BITS: u32 = 0x7f800000u;
// 2^-63 squares to the smallest normal float32. The upper bound is the greatest float32
// below sqrt(maxFloat32 / 2), leaving room to add both squares.
const LIC_MINIMUM_UNSCALED_COMPONENT_BITS: u32 = 0x20000000u;
const LIC_MAXIMUM_UNSCALED_COMPONENT_BITS: u32 = 0x5f3504f2u;
const LIC_UNSCALED_SQUARE_OVERFLOW_BITS: u32 = 0x5f800000u; // 2^64
const LIC_UNDERFLOW_EXPONENT_GAP_BITS: u32 = 13u << 23u;
fn needsScaledLICSpeed(velocity: vec2<f32>) -> bool {
  let magnitudeX = bitcast<u32>(velocity.x) & 0x7fffffffu;
  let magnitudeY = bitcast<u32>(velocity.y) & 0x7fffffffu;
  let largest = max(magnitudeX, magnitudeY);
  if (largest == 0u || largest >= LIC_POSITIVE_INFINITY_BITS) { return false; }
  if (largest < LIC_MINIMUM_UNSCALED_COMPONENT_BITS) { return true; }
  let smallest = min(magnitudeX, magnitudeY);
  // A smaller square can still matter below 2^-126. Beyond a factor of 2^13 its
  // contribution is below 2^-26 of the larger square.
  if (smallest != 0u && smallest < LIC_MINIMUM_UNSCALED_COMPONENT_BITS &&
      largest - smallest <= LIC_UNDERFLOW_EXPONENT_GAP_BITS) { return true; }
  if (largest <= LIC_MAXIMUM_UNSCALED_COMPONENT_BITS) { return false; }
  if (largest >= LIC_UNSCALED_SQUARE_OVERFLOW_BITS) { return true; }
  // Near the upper boundary both components matter. Test the squared sum in units of
  // 2^128, leaving four float32 steps below 1 for rounding in the guard and ordinary dot.
  // Shift the input exponents before squaring. Components below 2^-63 are immaterial here.
  let exponentShift = 64u << 23u;
  let boundedVelocity = vec2<f32>(
    bitcast<f32>(max(magnitudeX, exponentShift) - exponentShift),
    bitcast<f32>(max(magnitudeY, exponentShift) - exponentShift)
  );
  return dot(boundedVelocity, boundedVelocity) > (1.0 - 1.0 / 4194304.0);
}
fn getLICSpeedBits(velocity: vec2<f32>) -> u32 {
  if (!needsScaledLICSpeed(velocity)) { return bitcast<u32>(length(velocity)); }
  let worldX = getDirectionComponent(velocity.x, 0i);
  let worldY = getDirectionComponent(velocity.y, 0i);
  // On an axis, the absolute component is the exact norm, including at threshold equality.
  if (worldX.fraction == 0.0) { return bitcast<u32>(velocity.y) & 0x7fffffffu; }
  if (worldY.fraction == 0.0) { return bitcast<u32>(velocity.x) & 0x7fffffffu; }
  // A common power of two puts the largest component in [0.5, 1).
  let commonExponent = max(worldX.exponent, worldY.exponent);
  let scaledSpeed = length(vec2<f32>(
    ldexp(worldX.fraction, worldX.exponent - commonExponent),
    ldexp(worldY.fraction, worldY.exponent - commonExponent)
  ));
  let speed = getDirectionComponent(scaledSpeed, commonExponent);
  if (speed.exponent > 128i) { return LIC_POSITIVE_INFINITY_BITS; }
  if (speed.exponent >= -125i) {
    // Restore the normal result by replacing the fraction's exponent bits. The fraction
    // is in [0.5, 1), so its implicit leading bit represents 2^(speed.exponent - 1).
    return (bitcast<u32>(speed.fraction) & 0x007fffffu) | (u32(speed.exponent + 126i) << 23u);
  }
  return bitcast<u32>(ldexp(speed.fraction, speed.exponent));
}
// Signed world velocity and its positive speed, or (0, 0, 0) where the trace must stop.
// An overflowing speed uses a positive marker on the scaled step path, which needs only xy.
fn getDirection(position: vec2<f32>, fieldExtent: vec4<f32>, directionSign: f32, minimumSpeed: f32) -> vec3<f32> {
  let fieldSample = sampleOutputPixel(position, fieldExtent);
  if (fieldSample.z == 0.0) {
    return vec3<f32>(0.0);
  }
  let speedBits = getLICSpeedBits(fieldSample.xy);
  if (speedBits == LIC_POSITIVE_INFINITY_BITS && needsScaledLICSpeed(fieldSample.xy)) {
    return vec3<f32>(directionSign * fieldSample.xy, 1.0);
  }
  let speed = bitcast<f32>(speedBits);
  if (!(speed > 0.0) || speed < minimumSpeed) {
    return vec3<f32>(0.0);
  }
  return vec3<f32>(directionSign * fieldSample.xy, speed);
}
fn divideDirectionComponent(flow: DirectionComponent, axis: DirectionComponent) -> DirectionComponent {
  return getDirectionComponent(flow.fraction / axis.fraction, flow.exponent - axis.exponent);
}
fn hasDirectionCancellation(first: f32, second: f32) -> bool {
  // Products within a few float32 ulps can lose most or all of the difference.
  return first != 0.0 && second != 0.0 && ((first < 0.0) == (second < 0.0)) &&
    abs(first - second) <= abs(first) * (1.0 / 1048576.0);
}
fn getDirectionSignificand(fraction: f32) -> u32 {
  return (bitcast<u32>(fraction) & 0x007fffffu) | 0x00800000u;
}
fn subtractAdjugateProducts(
  firstFlow: DirectionComponent, firstAxis: DirectionComponent,
  secondFlow: DirectionComponent, secondAxis: DirectionComponent
) -> DirectionComponent {
  let firstExponent = firstFlow.exponent + firstAxis.exponent;
  let secondExponent = secondFlow.exponent + secondAxis.exponent;
  let commonExponent = min(firstExponent, secondExponent);
  // The normalized operands have 24-bit significands in units of 2^-24. Products near
  // cancellation share a sign and their base exponents differ by at most two, so both
  // 48-bit products fit exactly after alignment to units of 2^(commonExponent - 48).
  let first = shiftLeftUint64(
    multiplyUint32Wide(getDirectionSignificand(firstFlow.fraction), getDirectionSignificand(firstAxis.fraction)),
    u32(firstExponent - commonExponent)
  );
  let second = shiftLeftUint64(
    multiplyUint32Wide(getDirectionSignificand(secondFlow.fraction), getDirectionSignificand(secondAxis.fraction)),
    u32(secondExponent - commonExponent)
  );
  let firstIsSmaller = isLessUint64(first, second);
  var magnitude = subtractUint64(first, second);
  if (firstIsSmaller) { magnitude = subtractUint64(second, first); }
  let firstIsNegative = (firstFlow.fraction < 0.0) != (firstAxis.fraction < 0.0);
  let directionSign = select(1.0, -1.0, firstIsNegative != firstIsSmaller);
  return getDirectionComponent(directionSign * uint64ToFloat(magnitude), commonExponent - 48i);
}
fn getAdjugateComponent(
  firstFlow: DirectionComponent, firstAxis: DirectionComponent,
  secondFlow: DirectionComponent, secondAxis: DirectionComponent
) -> DirectionComponent {
  let first = getDirectionComponent(firstFlow.fraction * firstAxis.fraction, firstFlow.exponent + firstAxis.exponent);
  let second = getDirectionComponent(secondFlow.fraction * secondAxis.fraction, secondFlow.exponent + secondAxis.exponent);
  let exponent = max(first.exponent, second.exponent);
  let alignedFirst = ldexp(first.fraction, first.exponent - exponent);
  let alignedSecond = ldexp(second.fraction, second.exponent - exponent);
  if (hasDirectionCancellation(alignedFirst, alignedSecond)) {
    return subtractAdjugateProducts(firstFlow, firstAxis, secondFlow, secondAxis);
  }
  return getDirectionComponent(alignedFirst - alignedSecond, exponent);
}
struct PixelAdjugate {
  column: DirectionComponent,
  row: DirectionComponent,
}
fn getPixelAdjugate(
  direction: vec2<f32>, diagonal: vec2<f32>, offDiagonal: vec2<f32>
) -> PixelAdjugate {
  let flowX = getDirectionComponent(direction.x, 0i);
  let flowY = getDirectionComponent(direction.y, 0i);
  let columnX = getDirectionComponent(diagonal.x, 0i);
  let rowY = getDirectionComponent(diagonal.y, 0i);
  return PixelAdjugate(
    getAdjugateComponent(flowX, rowY, flowY, getDirectionComponent(offDiagonal.x, 0i)),
    getAdjugateComponent(flowY, columnX, flowX, getDirectionComponent(offDiagonal.y, 0i))
  );
}
fn normalizeScaledStep(
  column: DirectionComponent, row: DirectionComponent, orientation: f32, stepLength: f32
) -> vec2<f32> {
  if (column.fraction == 0.0 && row.fraction == 0.0) { return vec2<f32>(0.0); }
  // Reconstruct both components in a common scale so the largest is in [0.5, 1).
  let exponent = max(column.exponent, row.exponent);
  let pixelDirection = orientation * vec2<f32>(
    ldexp(column.fraction, column.exponent - exponent),
    ldexp(row.fraction, row.exponent - exponent)
  );
  return pixelDirection * (stepLength / length(pixelDirection));
}
fn getScaledStepVector(
  direction: vec2<f32>, diagonal: vec2<f32>, offDiagonal: vec2<f32>,
  determinantSign: f32, stepLength: f32
) -> vec2<f32> {
  let offDiagonalBits = bitcast<u32>(offDiagonal.x) | bitcast<u32>(offDiagonal.y);
  if ((offDiagonalBits & 0x7fffffffu) == 0u) {
    let column = divideDirectionComponent(getDirectionComponent(direction.x, 0i), getDirectionComponent(diagonal.x, 0i));
    let row = divideDirectionComponent(getDirectionComponent(direction.y, 0i), getDirectionComponent(diagonal.y, 0i));
    return normalizeScaledStep(column, row, 1.0, stepLength);
  }
  let adjugate = getPixelAdjugate(direction, diagonal, offDiagonal);
  return normalizeScaledStep(adjugate.column, adjugate.row, determinantSign, stepLength);
}
// Keep the ordinary inverse and normalization in their original evaluation order.
fn getOrdinaryStepVector(direction: vec2<f32>, stepLength: f32) -> vec2<f32> {
  let diagonal = vec2<f32>(readParameter(6u), readParameter(7u));
  let offDiagonal = vec2<f32>(readParameter(12u), readParameter(13u));
  var pixelDirection: vec2<f32>;
  if (offDiagonal.x == 0.0 && offDiagonal.y == 0.0) {
    pixelDirection = direction / diagonal;
  } else {
    pixelDirection = (direction * diagonal.yx - direction.yx * offDiagonal) / readParameter(14u);
  }
  return pixelDirection * (stepLength / length(pixelDirection));
}
fn getStepVector(flow: vec3<f32>, stepLength: f32) -> vec2<f32> {
  let diagonal = vec2<f32>(readParameter(6u), readParameter(7u));
  let offDiagonal = vec2<f32>(readParameter(12u), readParameter(13u));
  let determinant = readParameter(14u);
  if (readParameter(15u) != 0.0) {
    return getScaledStepVector(flow.xy, diagonal, offDiagonal, determinant, stepLength);
  }
  if (needsScaledLICSpeed(flow.xy)) {
    // Keep both original components until the inverse affine has been applied. A common
    // velocity scale could erase the smaller component on an anisotropic grid.
    return getScaledStepVector(flow.xy, diagonal, offDiagonal, sign(determinant), stepLength);
  }
  // Normalize by the length of the sampled velocity, as before the speed guard: a speed
  // carried through the vec3 changes how the adapter rounds this division by one ulp.
  let ordinaryStep = getOrdinaryStepVector(flow.xy / length(flow.xy), stepLength);
  if (offDiagonal.x != 0.0 || offDiagonal.y != 0.0) {
    // Probe the world products in a common binary scale. Reusing the ordinary products
    // in the guard can change how the compiler contracts the frozen affine expression.
    let probe = flow.xy / flow.z;
    let first = probe * diagonal.yx;
    let second = probe.yx * offDiagonal;
    // A small component can still cross a pixel boundary over a long step.
    let columnSuspect = hasDirectionCancellation(first.x, second.x);
    let rowSuspect = hasDirectionCancellation(first.y, second.y);
    if (columnSuspect || rowSuspect) {
      let adjugate = getPixelAdjugate(flow.xy, diagonal, offDiagonal);
      // Keep the ordinary normalization when both computations give zero on each suspect axis.
      let correctColumn = columnSuspect && (ordinaryStep.x != 0.0 || adjugate.column.fraction != 0.0);
      let correctRow = rowSuspect && (ordinaryStep.y != 0.0 || adjugate.row.fraction != 0.0);
      if (correctColumn || correctRow) {
        return normalizeScaledStep(adjugate.column, adjugate.row, sign(determinant), stepLength);
      }
    }
  }
  return ordinaryStep;
}`,body:`
  let fieldExtent = vec4<f32>(readParameter(0u), readParameter(1u), readParameter(2u), readParameter(3u));
  let stepLength = readParameter(8u);
  let minimumSpeed = readParameter(9u);
  let phase = readParameter(10u);
  let period = readParameter(11u);
  let column = index % WIDTH;
  let row = index / WIDTH;
  // Pixel boundaries are integers for noise lookup in both pixel interpretations.
  let centre = vec2<f32>(f32(column), f32(row)) + vec2<f32>(0.5);
  let centreSample = sampleOutputPixel(centre, fieldExtent);
  if (centreSample.z == 0.0) {
    var nanBits = 0x7fc00000u;
    values[valuesOffset + index] = bitcast<f32>(nanBits);
    ${f.speeds?`speeds[speedsOffset + index] = nanBits;`:``}
    return;
  }
  ${f.speeds?`speeds[speedsOffset + index] = getLICSpeedBits(centreSample.xy);`:``}
  var weightSum = getWeight(0.0, phase, period);
  var sum = weightSum * noise[noiseOffset + index];
  for (var direction = 0u; direction < 2u; direction = direction + 1u) {
    let directionSign = select(1.0, -1.0, direction == 1u);
    var position = centre;
    for (var stepIndex = 1u; stepIndex <= STEP_COUNT; stepIndex = stepIndex + 1u) {
      let first = getDirection(position, fieldExtent, directionSign, minimumSpeed);
      if (first.z == 0.0) {
        break;
      }
      let middle = getDirection(position + 0.5 * getStepVector(first, stepLength), fieldExtent, directionSign, minimumSpeed);
      if (middle.z == 0.0) {
        break;
      }
      position = position + getStepVector(middle, stepLength);
      if (getDirection(position, fieldExtent, directionSign, minimumSpeed).z == 0.0) {
        break;
      }
      let pixel = floor(position);
      if (pixel.x < 0.0 || pixel.y < 0.0 || pixel.x >= f32(WIDTH) || pixel.y >= f32(HEIGHT)) {
        break;
      }
      let weight = getWeight(directionSign * f32(stepIndex), phase, period);
      sum = sum + weight * noise[noiseOffset + u32(pixel.y) * WIDTH + u32(pixel.x)];
      weightSum = weightSum + weight;
    }
  }
  values[valuesOffset + index] = select(noise[noiseOffset + index], sum / weightSum, weightSum > 0.0);`})),f.texture){let t=f.texture;y.push(...p(e,()=>new l({id:`${i}-texture`,input:{id:`${i}-texture-band`,format:`float32`,storage:{kind:`buffer`,values:f.values}},output:t}).addToGraph(e)))}return y}};export{T as n,E as r,k as t};