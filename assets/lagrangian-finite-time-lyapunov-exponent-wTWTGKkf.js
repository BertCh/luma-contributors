import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,_ as i,j as a,k as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{c,n as l}from"./construction-snapshot-DoJVhTks.js";import{r as u}from"./wgsl-common-BKrfDSni.js";import{s as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{f}from"./raster-band-utils-CSuUYOxG.js";import{a as p,i as m,o as h,t as g}from"./gpu-lagrangian-flow-map-D2Lh3XhS.js";import{n as _}from"./define-run-CmSjKmXo.js";import{a as v}from"./pointer-overlay-BrluZLp7.js";import{i as y}from"./kernels-CfsKFNuW.js";import{t as b}from"./wind-QdrFOCm4.js";import{fs as x}from"./entry-preview-BpX85BBF.js";var S=65535,C=`GPUFiniteTimeLyapunovExponent`;function w(e,t=new Float32Array(4)){if(t.length<4)throw Error(`${C} parameter target must hold 4 elements`);let{seedSpacingX:n,seedSpacingY:r,integrationTime:i}=e;return s(C,`seedSpacingX`,n,Number.MIN_VALUE),s(C,`seedSpacingY`,r,Number.MIN_VALUE),o(C,`integrationTime`,i),t.set([n,r,i,0]),t}var T=class{id;props;constructor(t){let n=l(t,[`id`,`spatialContext`,`validity`,`positions`,`seedWidth`,`seedHeight`,`parameters`,`output`]),o=Object.freeze({...n,spatialContext:n.spatialContext&&c(n.spatialContext),output:l(n.output,[`ftle`,`validity`])}),s=o.id??`finite-time-lyapunov-exponent`;h(s,o.spatialContext),i(s,`seedWidth`,o.seedWidth,2,S),i(s,`seedHeight`,o.seedHeight,2,S),a(o.positions,[`float32x2`],`${s} positions`),r(s,`positions`,o.positions,o.seedWidth*o.seedHeight),a(o.parameters,[`float32`],`${s} parameters`),e(s,o.parameters.length>=4,`parameters must contain 4 float32 rows`),a(o.output.ftle,[`float32`],`${s} output.ftle`),r(s,`output.ftle`,o.output.ftle,o.seedWidth*o.seedHeight);for(let[e,t]of[[`validity`,o.validity],[`output.validity`,o.output.validity]])t&&(a(t,[`uint32`],`${s} ${e}`),r(s,e,t,o.seedWidth*o.seedHeight));f(s,[o.output.ftle,o.output.validity],[o.positions,o.parameters,o.validity]),this.id=s,this.props=o}getCommandNodes(e){let{id:r,props:i}=this,{seedWidth:a,seedHeight:o}=i;n(r,e,[i.positions,i.validity,i.output.validity,i.parameters,i.output.ftle]),t(e.device,r,`positions`,a*o*8,`use a smaller seed grid`);let s=i.spatialContext?.coordinateSpace===`longitude-latitude`?p(e,r):void 0;return[...s?.nodes??[],d(e,{id:`${r}-exponent`,operation:C,invocationCount:a*o,bindings:[{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`ftle`,view:i.output.ftle,type:`f32`,access:`read_write`},...i.validity?[{name:`validity`,view:i.validity,type:`u32`,access:`read`}]:[],...i.output.validity?[{name:`outputValidity`,view:i.output.validity,type:`u32`,access:`read_write`}]:[],...s?[s.binding]:[]],modules:s?.modules,defines:s?.defines,declarations:`${u}
${s?.declarations??``}
const SEED_WIDTH: u32 = ${a}u;
const SEED_HEIGHT: u32 = ${o}u;
// Keep the dominant fourth-power terms in range even for strongly anisotropic maps.
const MAXIMUM_UNSCALED_GRADIENT: f32 = 1073741824.0;
const MINIMUM_UNSCALED_GRADIENT: f32 = 9.313225746154785e-10;
// Capping the divisor at 2^126 keeps its reciprocal normal.
const MAXIMUM_GRADIENT_SCALE: f32 = 8.507059173023462e37;
fn readPosition(column: u32, row: u32) -> vec2<f32> {
  let base = positionsOffset + 2u * (row * SEED_WIDTH + column);
  ${i.validity?`if (validity[validityOffset + row * SEED_WIDTH + column] == 0u) { return vec2<f32>(getNaN()); }`:``}
  let position = vec2<f32>(positions[base], positions[base + 1u]);
  ${s?`let projected = ${s.forward}(position, 1u);
  if (projected.valid == 0u) { return vec2<f32>(getNaN()); }
  return projected.position;`:`return position;`}
}
fn isNanPosition(value: vec2<f32>) -> bool {
  return (bitcast<u32>(value.x) & 0x7fffffffu) >= 0x7f800000u ||
    (bitcast<u32>(value.y) & 0x7fffffffu) >= 0x7f800000u;
}
fn getLargestTensorEigenvalue(gradientX: vec2<f32>, gradientY: vec2<f32>) -> f32 {
  let columnSquare = dot(gradientX, gradientX);
  let crossProduct = dot(gradientX, gradientY);
  let rowSquare = dot(gradientY, gradientY);
  let difference = columnSquare - rowSquare;
  return 0.5 * (columnSquare + rowSquare) +
    sqrt(0.25 * difference * difference + crossProduct * crossProduct);
}`,body:`
  let column = index % SEED_WIDTH;
  let row = index / SEED_WIDTH;
  let column0 = select(column, column - 1u, column > 0u);
  let column1 = select(column, column + 1u, column + 1u < SEED_WIDTH);
  let row0 = select(row, row - 1u, row > 0u);
  let row1 = select(row, row + 1u, row + 1u < SEED_HEIGHT);
  let west = readPosition(column0, row);
  let east = readPosition(column1, row);
  let south = readPosition(column, row0);
  let north = readPosition(column, row1);
  let center = readPosition(column, row);
  var exponent = getNaN();
  if (!(isNanPosition(center) || isNanPosition(west) || isNanPosition(east) || isNanPosition(south) || isNanPosition(north))) {
    let spacingX = parameters[parametersOffset];
    let spacingY = parameters[parametersOffset + 1u];
    let time = abs(parameters[parametersOffset + 2u]);
    let gradientX = (east - west) / (f32(column1 - column0) * spacingX);
    let gradientY = (north - south) / (f32(row1 - row0) * spacingY);
    let gradientMagnitudes = max(abs(gradientX), abs(gradientY));
    let maximumGradient = max(gradientMagnitudes.x, gradientMagnitudes.y);
    if (maximumGradient > MAXIMUM_UNSCALED_GRADIENT) {
      let scale = min(maximumGradient, MAXIMUM_GRADIENT_SCALE);
      let largest = getLargestTensorEigenvalue(gradientX / scale, gradientY / scale);
      exponent = (0.5 * log(largest) + log(scale)) / time;
    } else if (maximumGradient > 0.0 && maximumGradient < MINIMUM_UNSCALED_GRADIENT) {
      let scale = ldexp(1.0, min(-frexp(maximumGradient).exp, 126i));
      let largest = getLargestTensorEigenvalue(gradientX * scale, gradientY * scale);
      exponent = (0.5 * log(largest) - log(scale)) / time;
    } else {
      let largest = getLargestTensorEigenvalue(gradientX, gradientY);
      exponent = 0.5 * log(largest) / time;
    }
  }
  ftle[ftleOffset + index] = exponent;
  ${i.output.validity?`outputValidity[outputValidityOffset + index] = select(1u, 0u, (bitcast<u32>(exponent) & 0x7fffffffu) >= 0x7f800000u);`:``}`})]}},E=64,D=64,O=.1,k=[0,1.2],A=_({parameters:x,caption:`FTLE of the Helene wind: left of centre integrates backward (attracting ridges), right forward (repelling). Steady wind; time units are uncalibrated (1 m/s = 0.01 field heights per unit).`,createInputs:async({aspect:e})=>{let t=await b(e),n=t.columns*t.cellSize,r=Math.round(E*n),i=Float32Array.from({length:r*E*2},(e,t)=>{let i=t>>1;return t&1?(Math.floor(i/r)+.5)/E:(i%r+.5)*n/r});return{...t,width:n,seeds:i,seedColumns:r,seedCount:r*E}},build(e,t){let n=e.upload(`velocities`,`float32x2`,t.velocities),r=e.allocate(`flow-parameters`,`float32`,8),i=e.allocate(`ftle-parameters`,`float32`,4),a=e.allocate(`positions`,`float32x2`,t.seedCount),o=e.allocate(`ftle`,`float32`,t.seedCount);e.graph.add(new g({seeds:e.upload(`seeds`,`float32x2`,t.seeds).view,velocitiesStart:n.view,velocitiesEnd:n.view,fieldWidth:t.columns,fieldHeight:t.rows,stepCount:D,parameters:r.view,output:{positions:a.view}})),e.graph.add(new T({positions:a.view,seedWidth:t.seedColumns,seedHeight:E,parameters:i.view,output:{ftle:o.view}}));let s=e.allocate(`picture`,`float32`,t.seedCount);return y(e,`ftle-flip`,o,t.seedColumns,s),{outputs:{picture:s},update:e=>{let n=Math.sign(e.integrationTime||1)*Math.max(O,Math.abs(e.integrationTime));r.write(m({fieldPlacement:{origin:[0,0],cellSize:[t.cellSize,t.cellSize]},startTime:0,timeStep:n/D,sliceStartTime:0,sliceEndTime:1})),i.write(w({seedSpacingX:t.width/t.seedColumns,seedSpacingY:1/E,integrationTime:n}))}}},interaction:v(x,{kind:`time`,hint:`scrub integration time`,x:`integrationTime`,decorate:e=>({readout:`integrationTime ${e.integrationTime.toFixed(2)} · ${j(e.integrationTime)}`})}),draw:({inputs:e,outputs:t})=>[{layer:`raster`,values:t.picture,columns:e.seedColumns,rows:E,ramp:`sequential`,range:k,smoothing:!0}]});function j(e){return e===0?`instantaneous strain (no direction)`:e<0?`backward · attracting ridges`:`forward · repelling ridges`}export{A as default};