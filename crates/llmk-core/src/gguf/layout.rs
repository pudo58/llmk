use super::error::GgufError;
use super::index::{MetaValue, TensorInfo};

pub(crate) fn alignment_of(metadata: &[(String, MetaValue)]) -> Result<u64, GgufError> {
    let Some((_, value)) = metadata.iter().find(|(key, _)| key == "general.alignment") else {
        return Ok(32);
    };
    let align = value.as_u64().ok_or(GgufError::Alignment(0))?;
    if align == 0 || !align.is_power_of_two() || align > 4096 {
        return Err(GgufError::Alignment(align));
    }
    Ok(align)
}

pub(crate) fn align_up(value: u64, align: u64) -> Option<u64> {
    let mask = align - 1;
    Some(value.checked_add(mask)? & !mask)
}

pub(crate) fn validate_ranges(
    file_len: u64,
    data_start: u64,
    tensors: &[TensorInfo],
) -> Result<(), GgufError> {
    let mut names = std::collections::HashSet::new();
    let mut ranges = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        if !names.insert(tensor.name.clone()) {
            return Err(GgufError::Duplicate(tensor.name.clone()));
        }
        let start = data_start
            .checked_add(tensor.offset)
            .ok_or(GgufError::Overflow)?;
        let end = start
            .checked_add(tensor.nbytes)
            .ok_or(GgufError::Overflow)?;
        if end > file_len {
            return Err(GgufError::OutOfFile {
                name: tensor.name.clone(),
            });
        }
        ranges.push((start, end, tensor.name.clone()));
    }
    ranges.sort_by_key(|(start, _, name)| (*start, name.clone()));
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(GgufError::Overlap {
                a: pair[0].2.clone(),
                b: pair[1].2.clone(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, TensorClass};

    #[test]
    fn rejects_overlapping_ranges() {
        let mut ranges = vec![
            TensorInfo {
                name: "a".into(),
                dims: vec![1],
                ty: GgmlType::F32,
                offset: 0,
                nbytes: 8,
                class: TensorClass::Resident,
            },
            TensorInfo {
                name: "b".into(),
                dims: vec![1],
                ty: GgmlType::F32,
                offset: 4,
                nbytes: 4,
                class: TensorClass::Resident,
            },
        ];
        let err = validate_ranges(64, 32, &ranges).unwrap_err();
        assert!(matches!(err, GgufError::Overlap { .. }));
        ranges[1].offset = 8;
        assert!(validate_ranges(64, 32, &ranges).is_ok());
    }
}
