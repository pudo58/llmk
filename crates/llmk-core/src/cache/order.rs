/// Cộng theo expert id tăng dần. Thứ tự đưa vào không đổi kết quả bit của tổng các số nguyên chính xác.
pub fn sum_in_id_order(items: &[(u32, f32)]) -> f32 {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| items[i].0);
    let mut acc = 0f32;
    for i in order {
        acc += items[i].1;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_ignores_arrival_order() {
        let shuffled = [(2u32, 1f32), (0, 4f32), (1, 2f32)];
        let sorted = [(0u32, 4f32), (1, 2f32), (2, 1f32)];
        assert_eq!(
            sum_in_id_order(&shuffled).to_bits(),
            sum_in_id_order(&sorted).to_bits()
        );
        assert_eq!(sum_in_id_order(&shuffled), 7.0);
    }
}
