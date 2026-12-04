var e=`
fn getExponentialGradePenalty(grade: f32, sensitivity: f32, preferredGrade: f32) -> f32 {
  if (sensitivity == 0.0) { return 0.0; }
  return sensitivity * abs(grade - preferredGrade);
}`,t=`
${e}
fn getToblerTransitionEnergy(groundDistance: f32, grade: f32) -> f32 {
  let penalty = getExponentialGradePenalty(grade, 3.5, -0.05);
  let energy = groundDistance * 0.6 * exp(penalty);
  if (!isFiniteValue(energy) && isFiniteValue(groundDistance) &&
      groundDistance > 0.0 && isFiniteValue(penalty)) {
    return exp(log(groundDistance) + (log(0.6) + penalty));
  }
  return energy;
}`;export{t as n,e as t};