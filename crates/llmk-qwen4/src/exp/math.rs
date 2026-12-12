pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

pub fn l2_norm(x: &mut [f32], eps: f32) {
    let mut sum_sq = 0.0f32;
    for v in x.iter() {
        sum_sq += v * v;
    }
    let inv = 1.0 / (sum_sq + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}
