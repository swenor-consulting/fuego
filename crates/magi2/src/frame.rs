use std::io::Read;

pub(crate) enum FrameSize {
    AtMost(usize),
    Exactly(usize),
}

/// Check the declared length before reserving any payload memory or reading the payload.
pub(crate) fn read_frame(
    stream: &mut impl Read,
    label: &str,
    size: FrameSize,
) -> Result<Vec<u8>, String> {
    let mut prefix = [0; 8];
    stream
        .read_exact(&mut prefix)
        .map_err(|e| format!("{label} length: {e}"))?;
    let len = u64::from_le_bytes(prefix);
    match size {
        FrameSize::AtMost(max) if len > max as u64 => {
            return Err(format!("{label} frame length {len} exceeds limit {max}"));
        }
        FrameSize::Exactly(expected) if len != expected as u64 => {
            return Err(format!(
                "{label} frame length {len} does not match expected {expected}"
            ));
        }
        _ => {}
    }
    let mut bytes = vec![0; len as usize];
    stream
        .read_exact(&mut bytes)
        .map_err(|e| format!("{label} body: {e}"))?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_bounds_are_checked_before_reading_payload() {
        let prefix = 9u64.to_le_bytes();
        let mut capped = &prefix[..];
        assert_eq!(
            read_frame(&mut capped, "text", FrameSize::AtMost(8)).unwrap_err(),
            "text frame length 9 exceeds limit 8"
        );
        let mut sized = &prefix[..];
        assert_eq!(
            read_frame(&mut sized, "coords", FrameSize::Exactly(12)).unwrap_err(),
            "coords frame length 9 does not match expected 12"
        );
        let frame = [2, 0, 0, 0, 0, 0, 0, 0, 5, 6];
        assert_eq!(
            read_frame(&mut frame.as_slice(), "text", FrameSize::AtMost(2)).unwrap(),
            [5, 6]
        );
        assert_eq!(
            read_frame(&mut frame.as_slice(), "coords", FrameSize::Exactly(2)).unwrap(),
            [5, 6]
        );
    }
}
