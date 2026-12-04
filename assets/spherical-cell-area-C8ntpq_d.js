import{y as e}from"./construction-snapshot-DoJVhTks.js";import{p as t}from"./wgsl-common-BKrfDSni.js";import{s as n,u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";var i=4;function a(t,n){if(!n)throw Error(`${t} longitude-latitude rasters need parameters`);if(e(n,[`float32`],`${t} parameters`),n.length<i)throw Error(`${t} parameters must contain at least ${i} values`)}function o(e){return`
const SPHERE_RADIUS: f32 = ${r(e)};
const DEGREES_TO_RADIANS: f32 = 0.017453292519943295;
fn getCellAreaOfHeight(row: u32, cellHeight: f32) -> f32 {
  let cellWidth = extent[extentOffset + 2u];
  let middle = (extent[extentOffset + 1u] + (f32(row) + 0.5) * cellHeight) * DEGREES_TO_RADIANS;
  // R^2 dLon (sin(top) - sin(bottom)) = 2 R^2 dLon cos(middle) sin(dLat / 2).
  return 2.0 * SPHERE_RADIUS * SPHERE_RADIUS * (cellWidth * DEGREES_TO_RADIANS) * cos(middle) *
    sin(0.5 * cellHeight * DEGREES_TO_RADIANS);
}
fn getCellArea(row: u32) -> f32 {
  return getCellAreaOfHeight(row, extent[extentOffset + 3u]);
}`}function s(e){return`${o(e)}
fn getPlacedCellArea(row: u32) -> f32 {
  let signedCellHeight = extent[extentOffset + 3u];
  let countedRow = select(row, HEIGHT - 1u - row, signedCellHeight < 0.0);
  return getCellAreaOfHeight(countedRow, abs(signedCellHeight));
}`}function c(e,r){return n(e,{id:r.id,operation:r.operation,variant:`spherical-cell-weights${r.cellWeights?`-masked`:``}`,bindings:[{name:`extent`,view:r.extent,type:`f32`,access:`read`},...r.cellWeights?[{name:`cellWeights`,view:r.cellWeights,type:`f32`,access:`read`}]:[],{name:`output`,view:r.output,type:`f32`,access:`read_write`}],invocationCount:r.cellCount,declarations:`const WIDTH: u32 = ${r.width}u;
const HEIGHT: u32 = ${r.height}u;
${s(r.radius)}
${t}`,body:`var weight = ${r.cellWeights?`cellWeights[cellWeightsOffset + index]`:`1.0`};
  weight = weight * getPlacedCellArea(index / WIDTH);
  // Non-finite (NaN or infinity) and non-positive weights carry no area.
  if (!isFiniteValue(weight) || !(weight > 0.0)) {
    weight = 0.0;
  }
  output[outputOffset + index] = weight;`})}export{a as i,s as n,o as r,c as t};