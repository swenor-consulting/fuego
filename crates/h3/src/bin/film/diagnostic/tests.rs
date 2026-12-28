use super::*;
use fuego_h3::sampler::Passes;
use sha2::{Digest, Sha256};

fn synthetic(schedule: &Schedule, field: Option<(&str, f32)>) -> (Vec<u8>, String) {
    let mut entries = serde_json::Map::new();
    let mut bytes = Vec::new();
    let mut push = |name: String, shape: &[usize], data: &[f32]| {
        let start = bytes.len();
        bytes.extend(data.iter().flat_map(|x| x.to_le_bytes()));
        entries.insert(
            name,
            serde_json::json!({"dtype":"F32", "shape":shape, "data_offsets":[start,bytes.len()]}),
        );
    };
    let grid: Vec<f32> = schedule
        .levels()
        .iter()
        .flat_map(|x| [x.video, x.audio])
        .collect();
    push("schedule".into(), &[schedule.levels().len(), 2], &grid);
    for i in 1..schedule.levels().len() {
        for (stream, value) in [("video", 4.0 * i as f32), ("audio", -(i as f32))] {
            let name = format!("step.{i}.{stream}.before");
            let value = match field {
                Some((key, v)) if key == name => v,
                _ => value,
            };
            push(name, &[1], &[value]);
        }
    }
    let header = serde_json::to_vec(&entries).unwrap();
    let mut fixture = (header.len() as u64).to_le_bytes().to_vec();
    fixture.extend(header);
    fixture.extend(bytes);
    let sha = Sha256::digest(&fixture)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    (fixture, sha)
}

struct HistoryTrap(usize);
impl Step for HistoryTrap {
    type Conditioning = ();

    fn predict(
        &mut self,
        input: Streams<&[f32]>,
        _: &(),
        noise: NoiseLevels,
        velocity: Streams<&mut [f32]>,
    ) -> Result<(), String> {
        self.0 += 1;
        let n = self.0 as f32;
        assert_eq!(input.video, [4.0 * n]);
        assert_eq!(input.audio, [-n]);
        assert_eq!(noise, Schedule::new(Passes::Four).levels()[self.0 - 1]);
        velocity.video[0] = 100.0 + n;
        velocity.audio[0] = -100.0 - n;
        Ok(())
    }
}

#[test]
fn replay_uses_pinned_inputs_at_every_pass_and_refuses_a_bad_later_input() {
    let dir = std::env::temp_dir().join(format!(
        "fuego-film-diagnostic-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let file = dir.join("replay.safetensors");
    let schedule = Schedule::new(Passes::Four);
    let shape = Streams {
        video: &[1][..],
        audio: &[1][..],
    };
    let (valid, sha) = synthetic(&schedule, None);
    fs::write(&file, valid).unwrap();
    let limit = replay_budget(&file, 8, &schedule).unwrap();
    assert!(Replay::open(&file, &"0".repeat(64), limit, &shape, &schedule).is_err());
    let replay = Replay::open(&file, &sha, limit, &shape, &schedule).unwrap();
    let mut emitted = Vec::new();
    replay
        .predict(&mut HistoryTrap(0), &shape, |pass, _, v| {
            emitted.push((pass, v.video[0], v.audio[0]));
            Ok(())
        })
        .unwrap();
    assert_eq!(
        emitted,
        [
            (1, 101.0, -101.0),
            (2, 102.0, -102.0),
            (3, 103.0, -103.0),
            (4, 104.0, -104.0)
        ]
    );
    let (bad, sha) = synthetic(&schedule, Some(("step.4.audio.before", f32::NAN)));
    fs::write(&file, bad).unwrap();
    let error = Replay::open(&file, &sha, limit, &shape, &schedule)
        .err()
        .unwrap();
    fs::remove_dir_all(&dir).unwrap();
    assert!(error.contains("nonfinite H3 replay model input in pass 4"));
}
