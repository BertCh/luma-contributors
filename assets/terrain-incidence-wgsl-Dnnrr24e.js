var e=`
fn getTerrainIncidenceCosine(slopeDirection: vec2f, solarDirection: vec2f, bearingCosine: f32) -> f32 {
  return slopeDirection.y * solarDirection.x + slopeDirection.x * solarDirection.y * bearingCosine;
}
`;export{e as t};