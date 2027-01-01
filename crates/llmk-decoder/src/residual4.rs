//! Bốn nhánh song song + residual (mốc 6a).

#[derive(Debug)]
pub enum Residual4Error {
    Shape,
}

impl std::fmt::Display for Residual4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape => f.write_str(llmk_env::tr!(
                "residual4: chiều hidden không khớp",
                "residual4: hidden dimension mismatch"
            )),
        }
    }
}

impl std::error::Error for Residual4Error {}

/// Trộn bốn nhánh thành một hidden: `out = Σ_k gate[k] * branch[k]`.
pub fn branch_mix(
    gates: &[f32; 4],
    branches: [&[f32]; 4],
    out: &mut [f32],
) -> Result<(), Residual4Error> {
    let hidden = out.len();
    if branches.iter().any(|b| b.len() != hidden) {
        return Err(Residual4Error::Shape);
    }
    out.fill(0.0);
    for (gate, branch) in gates.iter().zip(branches) {
        for i in 0..hidden {
            out[i] += gate * branch[i];
        }
    }
    Ok(())
}

/// Rải đầu ra khối vào bốn nhánh: `branch[k] += gate[k] * delta`.
pub fn branch_scatter(
    gates: &[f32; 4],
    delta: &[f32],
    branches: [&mut [f32]; 4],
) -> Result<(), Residual4Error> {
    let hidden = delta.len();
    if branches.iter().any(|b| b.len() != hidden) {
        return Err(Residual4Error::Shape);
    }
    for (gate, branch) in gates.iter().zip(branches) {
        for i in 0..hidden {
            branch[i] += gate * delta[i];
        }
    }
    Ok(())
}

/// `out[i] = base[i] + Σ_k branches[k][i]`.
pub fn residual4_add(
    base: &[f32],
    branches: [&[f32]; 4],
    out: &mut [f32],
) -> Result<(), Residual4Error> {
    let hidden = base.len();
    if out.len() != hidden || branches.iter().any(|b| b.len() != hidden) {
        return Err(Residual4Error::Shape);
    }
    for i in 0..hidden {
        out[i] = base[i] + branches[0][i] + branches[1][i] + branches[2][i] + branches[3][i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_four_streams_on_base() {
        let base = [1.0, 0.0];
        let a = [0.5, 0.5];
        let b = [0.25, 0.0];
        let c = [0.0, 0.25];
        let d = [0.25, 0.25];
        let mut out = [0.0; 2];
        residual4_add(&base, [&a, &b, &c, &d], &mut out).unwrap();
        assert_eq!(out, [2.0, 1.0]);
    }
}
