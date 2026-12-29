use fuego_h3::sampler::{Passes, Schedule};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, process::Command};

type Tensor = (String, Vec<usize>, Vec<f32>);

fn trace(change: impl FnOnce(&mut Vec<Tensor>)) -> Vec<u8> {
    trace_with_header(change, |_| {})
}

fn trace_with_header(
    change: impl FnOnce(&mut Vec<Tensor>),
    change_header: impl FnOnce(&mut Map<String, Value>),
) -> Vec<u8> {
    let schedule = Schedule::new(Passes::Eight);
    let levels = schedule.sampler_video().len();
    let mut tensors = vec![
        (
            "sampler_video".into(),
            vec![levels],
            schedule.sampler_video().to_vec(),
        ),
        (
            "model_noise".into(),
            vec![levels, 2],
            schedule
                .model_noise()
                .iter()
                .flat_map(|x| [x.video, x.audio])
                .collect(),
        ),
    ];
    // Zero states and velocities make every phase and both returns exactly +0.
    for i in 0..levels - 1 {
        for stream in ["video", "audio"] {
            for phase in [
                "before",
                "model_input",
                "velocity_raw",
                "velocity",
                "clean",
                "after",
            ] {
                tensors.push((format!("step.{i}.{stream}.{phase}"), vec![1], vec![0.0]));
            }
        }
    }
    for stream in ["video", "audio"] {
        tensors.push((format!("returned.{stream}"), vec![1], vec![0.0]));
    }
    change(&mut tensors);
    let mut header = Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = data.len();
        data.extend(values.into_iter().flat_map(f32::to_le_bytes));
        header.insert(
            name,
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    change_header(&mut header);
    let mut header = serde_json::to_vec(&Value::Object(header)).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(data);
    bytes
}

struct TraceFile(PathBuf);

impl Drop for TraceFile {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn check(bytes: &[u8], case: &str, expected_error: Option<&str>) {
    let tmp = TraceFile(
        std::env::temp_dir().join(format!("h3-sampler-trace-{}-{case}", std::process::id())),
    );
    fs::create_dir(&tmp.0).unwrap();
    let path = tmp.0.join("trace.safetensors");
    fs::write(&path, bytes).unwrap();
    let digest: String = Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let output = Command::new(env!("CARGO_BIN_EXE_h3-sampler-check"))
        .arg(path)
        .args([&digest, "8", "1", "1"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    if let Some(expected) = expected_error {
        assert_eq!(output.status.code(), Some(2), "{case}: {stderr}");
        assert!(stderr.contains(expected), "{case}: {stderr}");
    } else {
        assert!(output.status.success(), "{case}: {stderr}");
    }
}

#[test]
fn rejects_a_one_bit_error_in_independently_returned_audio() {
    check(&trace(|_| {}), "matching", None);
    let bad = trace(|tensors| {
        tensors
            .iter_mut()
            .find(|t| t.0 == "returned.audio")
            .unwrap()
            .2[0] = f32::from_bits(1);
    });
    check(
        &bad,
        "audio-bit",
        Some("sampler free-run output bits mismatch against recorded returned.audio"),
    );
}

#[test]
fn rejects_a_one_bit_error_in_independently_returned_video() {
    let bad = trace(|tensors| {
        tensors
            .iter_mut()
            .find(|t| t.0 == "returned.video")
            .unwrap()
            .2[0] = f32::from_bits(1);
    });
    check(
        &bad,
        "video-bit",
        Some("sampler free-run output bits mismatch against recorded returned.video"),
    );
}

#[test]
fn rejects_missing_or_invalid_recorded_returns() {
    for name in ["returned.video", "returned.audio"] {
        let missing = trace(|tensors| tensors.retain(|t| t.0 != name));
        check(
            &missing,
            &format!("{name}-missing"),
            Some(&format!("missing fixture tensor {name}")),
        );

        let nonfinite = trace(|tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().2[0] = f32::NAN;
        });
        check(
            &nonfinite,
            &format!("{name}-nan"),
            Some(&format!("nonfinite sampler trace recording {name}")),
        );

        for (field, invalid) in [("shape", json!([2])), ("dtype", json!("BF16"))] {
            let bad = trace_with_header(
                |_| {},
                |header| header.get_mut(name).unwrap()[field] = invalid,
            );
            check(
                &bad,
                &format!("{name}-{field}"),
                Some(&format!("expected fixture tensor {name} to be F32 [1]")),
            );
        }
    }

    let overlap = trace_with_header(
        |_| {},
        |header| {
            let video = header["returned.video"]["data_offsets"].clone();
            header.get_mut("returned.audio").unwrap()["data_offsets"] = video;
        },
    );
    check(
        &overlap,
        "overlap",
        Some("snapshot tensors must cover the payload without overlaps or gaps"),
    );
}
