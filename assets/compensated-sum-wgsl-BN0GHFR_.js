import{t as e}from"./addition-rounding-error-wgsl-JFCqC7qh.js";var t=`${e}
fn addCompensatedValue(accumulator: vec2<f32>, value: f32) -> vec2<f32> {
  let previous = accumulator.x;
  let total = previous + value;
  let correction = accumulator.y + getAdditionRoundingError(previous, value, total);
  return vec2<f32>(total, correction);
}

fn addCompensated(accumulator: ptr<function, vec2<f32>>, value: f32) {
  *accumulator = addCompensatedValue(*accumulator, value);
}

fn getCompensated(accumulator: vec2<f32>) -> f32 {
  return accumulator.x + accumulator.y;
}
`;export{t};