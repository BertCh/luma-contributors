import{s as e,u as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as n,O as r,f as i,j as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as o,f as s,i as c,r as l}from"./raster-band-utils-CSuUYOxG.js";import{a as u}from"./raster-grid-metadata-DO6MhI3g.js";import{a as d,i as f,r as p,t as m}from"./terrain-summed-area-table-H0dnmMU8.js";function h(e){return i(e,4)}var g=class{id;props;requiredHalo;constructor(e){this.id=e.id??`terrain-topographic-position`,this.props=e;let{id:t}=this,{output:n}=e,r=u(t,e.grid),{scales:i}=e;if(!Array.isArray(i)||i.length<1||i.length>64)throw Error(`${t} scales must contain 1 to 64 entries`);for(let e of i){let n=e.innerRadius??0;if(!Number.isSafeInteger(e.radius)||e.radius<1||!Number.isSafeInteger(n)||n<0||n>=e.radius)throw Error(`${t} scales need integer radius >= 1 and 0 <= innerRadius < radius`)}let o=e.quantum??.00390625;if(!(o>0)||!Number.isFinite(o)||2**Math.round(Math.log2(o))!==o)throw Error(`${t} quantum must be a positive power of two`);if(this.requiredHalo=Math.max(...i.map(e=>e.radius)),!n.topographicPositionIndex&&!n.deviationFromMean&&!n.maximumDeviation&&!n.maximumDeviationRadius&&!n.validity)throw Error(`${t} requires at least one output`);for(let[e,o,s]of[[`topographicPositionIndex`,n.topographicPositionIndex,r*i.length],[`deviationFromMean`,n.deviationFromMean,r*i.length],[`maximumDeviation`,n.maximumDeviation,r]])if(o&&(a(o,[`float32`],`${t} output.${e}`),o.length!==s))throw Error(`${t} output.${e} must contain ${s} values`);for(let[e,i]of[[`maximumDeviationRadius`,n.maximumDeviationRadius],[`validity`,n.validity]])if(i&&(a(i,[`uint32`],`${t} output.${e}`),i.length!==r))throw Error(`${t} output.${e} must contain one value per pixel`);s(t,[n.topographicPositionIndex,n.deviationFromMean,n.maximumDeviation,n.maximumDeviationRadius,n.validity],l(e.elevation))}getCommandNodes(i){let{id:a,props:s}=this,{output:l,scales:u}=s,{width:g,height:_}=s.grid;o(a,i,s.elevation,[]),n(a,i,[l.topographicPositionIndex,l.deviationFromMean,l.maximumDeviation,l.maximumDeviationRadius,l.validity]);let v=g*_;r(a,`grid cells`,v,d(i.device)),(l.topographicPositionIndex||l.deviationFromMean)&&r(a,`grid cells x scales`,v*s.scales.length,h(i.device));let y=s.quantum??.00390625,b=c(i,a,s.elevation,s.grid,!0),x=f(i,{id:a,width:g,height:_,elevation:b.band,quantum:y}),S=[{name:`lowTable`,view:x.lowTable,type:`u32`,access:`read`},{name:`highTable`,view:x.highTable,type:`u32`,access:`read`}],C=[[`tpiValues`,l.topographicPositionIndex,`f32`],[`deviationValues`,l.deviationFromMean,`f32`],[`maximumDeviationValues`,l.maximumDeviation,`f32`],[`maximumRadiusValues`,l.maximumDeviationRadius,`u32`],[`validityValues`,l.validity,`u32`]];for(let[e,t,n]of C)t&&S.push({name:e,view:t,type:n,access:`read_write`});let w=u.map(e=>`vec2<i32>(${e.radius}i, ${e.innerRadius??0}i)`).join(`, `),T=e(i,{id:`${a}-evaluate`,operation:`GPUTerrainTopographicPosition`,variant:`evaluate`,bindings:S,invocationCount:v,declarations:`const WIDTH: u32 = ${g}u;
const HEIGHT: u32 = ${_}u;
const PIXEL_COUNT: u32 = ${v}u;
const SCALE_COUNT: u32 = ${u.length}u;
const QUANTUM: f32 = ${t(y)};
const INVERSE_QUANTUM: f32 = ${t(1/y)};
const SCALES = array<vec2<i32>, ${u.length}>(${w});
${p}
${m}
fn readClippedBox(column: i32, row: i32, radius: i32) -> TerrainBoxSums {
  return readBoxSums(
    max(column - radius, 0i),
    min(column + radius, i32(WIDTH) - 1i),
    max(row - radius, 0i),
    min(row + radius, i32(HEIGHT) - 1i)
  );
}
// Σ(q - q_c) over a box, exact modulo 2^64.
fn getCentredSum(box: TerrainBoxSums, magnitude: u32, isNegative: bool) -> vec2<u32> {
  var centreTotal = multiply64By32(vec2<u32>(box.count, 0u), magnitude);
  if (isNegative) {
    centreTotal = negate64(centreTotal);
  }
  return subtract64(box.sum, centreTotal);
}`,body:`let column = i32(index % WIDTH);
  let row = i32(index / WIDTH);
  // A single-cell box returns the centre's quantized elevation and validity exactly.
  let centre = readBoxSums(column, column, row, row);
  let isValid = centre.count == 1u;
  let invalidValue = bitcast<f32>(0x7fc00000u | (index & 0u));
  let quantized = bitcast<i32>(centre.sum.x);
  let magnitude = u32(abs(quantized));
  let isNegative = quantized < 0i;
  let centreSquare = multiplyWide32(magnitude, magnitude);
  var maximumDeviation = invalidValue;
  var maximumAbsolute = -1.0;
  var maximumRadius = 0u;
  for (var scaleIndex = 0u; scaleIndex < SCALE_COUNT; scaleIndex++) {
    let scale = SCALES[scaleIndex];
    let outer = readClippedBox(column, row, scale.x);
    // Population statistics relative to the centre: d1 = Σ(q - q_c), d2 = Σ(q - q_c)².
    let centredSum = getCentredSum(outer, magnitude, isNegative);
    var twiceCentreSum = multiply64By32(outer.sum, magnitude);
    twiceCentreSum = add64(twiceCentreSum, twiceCentreSum);
    if (isNegative) {
      twiceCentreSum = negate64(twiceCentreSum);
    }
    let centredSquare = add64(
      subtract64(outer.square, twiceCentreSum),
      multiply64By32(centreSquare, outer.count)
    );
    let count = f32(outer.count);
    let meanOffset = signed64ToFloat(centredSum) / count;
    // Review C-16: d2 / n - (d1 / n)^2 in f32 cancels when the centre is far from the window mean.
    // Re-centre exactly on the integer s nearest that mean: sum (d - s)^2 = d2 - 2 s d1 + n s^2 in
    // modular 64-bit integers, so only the residual mean (|r| about 0.5 quanta) is squared in f32.
    let shiftValue = round(meanOffset);
    let shiftMagnitude = u32(abs(shiftValue));
    let shiftNegative = shiftValue < 0.0;
    var shiftedCross = multiply64By32(centredSum, shiftMagnitude);
    shiftedCross = add64(shiftedCross, shiftedCross);
    var shiftTotal = multiply64By32(vec2<u32>(outer.count, 0u), shiftMagnitude);
    if (shiftNegative) {
      shiftedCross = negate64(shiftedCross);
      shiftTotal = negate64(shiftTotal);
    }
    let shiftedSquare = add64(
      subtract64(centredSquare, shiftedCross),
      multiply64By32(multiplyWide32(shiftMagnitude, shiftMagnitude), outer.count)
    );
    let residualMean = signed64ToFloat(subtract64(centredSum, shiftTotal)) / count;
    let variance = unsigned64ToFloat(shiftedSquare) / count - residualMean * residualMean;
    var deviation = 0.0;
    if (variance > 0.0) {
      deviation = -meanOffset / sqrt(variance);
    }
    if (!isValid) {
      deviation = invalidValue;
    }
    ${l.deviationFromMean?`deviationValues[deviationValuesOffset + scaleIndex * PIXEL_COUNT + index] = deviation;`:``}
    if (isValid && abs(deviation) > maximumAbsolute) {
      maximumAbsolute = abs(deviation);
      maximumDeviation = deviation;
      maximumRadius = u32(scale.x);
    }
    ${l.topographicPositionIndex?`let inner = readClippedBox(column, row, scale.y);
    let annulus = TerrainBoxSums(
      subtract64(outer.sum, inner.sum),
      subtract64(outer.square, inner.square),
      outer.count - inner.count
    );
    var tpi = invalidValue;
    if (isValid && annulus.count > 0u) {
      tpi = -signed64ToFloat(getCentredSum(annulus, magnitude, isNegative)) / f32(annulus.count) * QUANTUM;
    }
    tpiValues[tpiValuesOffset + scaleIndex * PIXEL_COUNT + index] = tpi;`:``}
  }
  ${l.maximumDeviation?`maximumDeviationValues[maximumDeviationValuesOffset + index] = maximumDeviation;`:``}
  ${l.maximumDeviationRadius?`maximumRadiusValues[maximumRadiusValuesOffset + index] = maximumRadius;`:``}
  ${l.validity?`validityValues[validityValuesOffset + index] = select(0u, 1u, isValid);`:``}`});return[...b.nodes,...x.nodes,T]}};export{g as t};