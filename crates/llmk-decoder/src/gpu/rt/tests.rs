use super::*;

#[test]
pub(super) fn expert_upload_excludes_catalog_padding() {
    use GemvDType::{Q4K, Q6K};
    let mut blob = vec![0u8; 2_039_808];
    blob[1_769_472..].fill(0xa5);
    for (down, len, used) in [(Q4K, 589_824, 1_769_472), (Q6K, 860_160, 2_039_808)] {
        let job = ExpertJob {
            key: ExpertKey {
                layer: 0,
                expert: 0,
            },
            blob: &blob,
            part_lens: &[589_824, 589_824, len],
            types: [Q4K, Q4K, down],
            hidden: 2048,
            intermediate: 512,
        };
        let upload = parts_of(&job).unwrap().unwrap();
        assert_eq!(upload.raw.len(), used);
        assert_eq!(upload.raw.as_ptr(), blob.as_ptr());
        for part in upload.parts {
            let block = if part.kind == 0 { 144 } else { 210 };
            let end = part.offset + part.rows * part.cols / 256 * block;
            assert!(end <= upload.raw.len());
        }
        assert_eq!(upload.parts[2].offset + len, used);
    }
}
