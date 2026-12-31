//! The model files this crate reads, and the check that they are exactly those. Other content of the
//! right shape would load and speak, only wrong, so nothing is loaded before the check.

use crate::record::{sha256, sha256_file};
use serde_json::Value;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub const MODEL: &str = "fishaudio/drama-3";
pub const REVISION: &str = "9718202c34c295af2c12a665b715f2669797a2c3";

pub(crate) struct Listed<'a> {
    pub name: &'a str,
    pub size: u64,
    pub sha256: &'a str,
}

/// Every file read from the model directory.
const MODEL_FILES: [Listed; 18] = [
    Listed { name: "config.json", size: 5_534, sha256: "aea53f0f2b9a15023fc0f8eb0f42360663671c99814037bada6867d508010111" },
    Listed { name: "tokenizer.json", size: 20_791_070, sha256: "0e9b9db76b2f0389b04b6ef057a2ac3b89100b7e96f2dd7034d19580a09654d6" },
    Listed { name: "model.safetensors.index.json", size: 6_880_196, sha256: "a8e9aca4e9fddca51f03fad63f52c82c470e98e28b6b0b1b1562dbe6456b50bb" },
    Listed { name: "model-00001-of-00015.safetensors", size: 2_862_881_576, sha256: "a1b7af15210d2eda2d75a2cf976295f80e345855b745b109aa3ce49d26a44497" },
    Listed { name: "model-00002-of-00015.safetensors", size: 2_628_610_248, sha256: "a95e113c6f32f8fcb23ecb618cd4384fad6358f3c0ac31cfbf352daf5370db94" },
    Listed { name: "model-00003-of-00015.safetensors", size: 2_628_610_224, sha256: "a34d0952d6369f5c73e6ae06138ef96bc6a3af9bb259c4e41425a33706cf5b68" },
    Listed { name: "model-00004-of-00015.safetensors", size: 2_628_611_792, sha256: "13ac368d87441a18752e424e485b711a115ea1084e3a18ab13276e73eedef8b4" },
    Listed { name: "model-00005-of-00015.safetensors", size: 2_641_525_264, sha256: "c432fa0dac97471f0d625bc67eb94fe084ca2e5ecd8865f457b751479b50e363" },
    Listed { name: "model-00006-of-00015.safetensors", size: 2_628_614_896, sha256: "661a31433747fa9d029632a61350ea9eb105bf7276d013ff0901b6a939fb2dcb" },
    Listed { name: "model-00007-of-00015.safetensors", size: 2_628_614_880, sha256: "4a7574b5c238f424b37aa945a736da1994a26bd38b86bf3ec4abf524c0969cc8" },
    Listed { name: "model-00008-of-00015.safetensors", size: 2_628_614_888, sha256: "7fac6d1e899939eb03c9cf28a33b0bfd9c7a599298662f26d9a59d64c96d007f" },
    Listed { name: "model-00009-of-00015.safetensors", size: 2_641_525_264, sha256: "fcf1313744ea5978e363b2bb49c3b66748d886d79f3ec102f4346a462385de4b" },
    Listed { name: "model-00010-of-00015.safetensors", size: 2_628_614_896, sha256: "6db3f7cd9d49806ae4f17b6f6d17a0c8dd9686aee57728da1b50ec0c6139a629" },
    Listed { name: "model-00011-of-00015.safetensors", size: 2_628_614_880, sha256: "a9027ef4db30bb1875bd2bc93b80bae785c5943807efe63bf09834b66e49fc16" },
    Listed { name: "model-00012-of-00015.safetensors", size: 2_628_614_888, sha256: "c16fea955e973010064ff7bc907a6fa67821956e0de23f74807c31fb48339f3a" },
    Listed { name: "model-00013-of-00015.safetensors", size: 2_641_525_264, sha256: "64861c8e1ee13a0cbb5ec9431f402cee33edcbcbc744ff63091fe3a997f0da19" },
    Listed { name: "model-00014-of-00015.safetensors", size: 3_749_111_392, sha256: "ba5319475a6258984143b69af8380f166df8179af90378f2f4e02694cad87baf" },
    Listed { name: "model-00015-of-00015.safetensors", size: 1_409_461_016, sha256: "1e2ddf01c1be73fb19f3022c28e90d24e730c1bc759e5de78083afb39aab3fb7" },
];

fn refuse(path: &Path, found: &str, f: &Listed) -> String {
    format!("{}: {found}; expected {} bytes with SHA-256 {} for {MODEL} at revision {REVISION}", path.display(), f.size, f.sha256)
}

pub(crate) fn check_size(path: &Path, f: &Listed) -> Result<(), String> {
    match std::fs::metadata(path) {
        Err(e) => Err(refuse(path, &e.to_string(), f)),
        Ok(m) if !m.is_file() => Err(refuse(path, "not a file", f)),
        Ok(m) if m.len() != f.size => Err(refuse(path, &format!("found {} bytes", m.len()), f)),
        Ok(_) => Ok(()),
    }
}

fn is_weights(name: &str) -> bool {
    name.ends_with(".safetensors") || name.ends_with(".safetensors.index.json")
}

/// Refuses `dir` unless it holds every file of the list with its size and content, and no other weights
/// file. An index among them may name listed files only.
pub(crate) fn check(dir: &Path, files: &[Listed]) -> Result<(), String> {
    for f in files {
        check_size(&dir.join(f.name), f)?;
    }
    let fail = |e: std::io::Error| format!("{}: {e}", dir.display());
    for entry in std::fs::read_dir(dir).map_err(fail)? {
        let path = entry.map_err(fail)?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if is_weights(&name) && !files.iter().any(|f| f.name == name) {
            return Err(format!("{}: an unexpected weights file; {MODEL} at revision {REVISION} has none of this name", path.display()));
        }
    }

    let (next, wrong) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(files.len());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| while let Some(f) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                let path = dir.join(f.name);
                match sha256_file(&path) {
                    Ok(hash) if hash == f.sha256 => {}
                    Ok(hash) => wrong.lock().unwrap().push(refuse(&path, &format!("found SHA-256 {hash}"), f)),
                    Err(e) => wrong.lock().unwrap().push(e),
                }
            });
        }
    });
    if let Some(e) = wrong.into_inner().unwrap().into_iter().min() {
        return Err(e);
    }

    for f in files.iter().filter(|f| f.name.ends_with(".index.json")) {
        let path = dir.join(f.name);
        let fail = |e: String| format!("{}: {e}", path.display());
        let index: Value = serde_json::from_slice(&read(dir, f)?).map_err(|e| fail(e.to_string()))?;
        let map = index["weight_map"].as_object().ok_or_else(|| fail("no weight_map".into()))?;
        if let Some(v) = map.values().find(|v| !files.iter().any(|f| f.name.ends_with(".safetensors") && **v == f.name)) {
            return Err(fail(format!("names {v}, which is not a weights file of {MODEL} at revision {REVISION}")));
        }
    }
    Ok(())
}

/// The content of one listed file, from a single read, so that what is used is what was checked.
fn read(dir: &Path, f: &Listed) -> Result<Vec<u8>, String> {
    let path = dir.join(f.name);
    check_size(&path, f)?;
    let bytes = std::fs::read(&path).map_err(|e| refuse(&path, &e.to_string(), f))?;
    let hash = sha256(&bytes);
    if hash != f.sha256 { Err(refuse(&path, &format!("found SHA-256 {hash}"), f)) } else { Ok(bytes) }
}

/// Reads all weights once, with several threads.
pub(crate) fn check_model(model_dir: &str) -> Result<(), String> {
    check(Path::new(model_dir), &MODEL_FILES)
}

/// `config.json` or `tokenizer.json`, checked.
pub fn read_model_file(model_dir: &str, name: &str) -> Result<Vec<u8>, String> {
    let f = MODEL_FILES.iter().find(|f| f.name == name).ok_or_else(|| format!("{name} is not in the list of model files"))?;
    read(Path::new(model_dir), f)
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEX: &str = r#"{"weight_map":{"a":"one.safetensors","b":"two.safetensors"}}"#;

    /// A small model directory with its list; `f` changes the directory before the check.
    fn checked(name: &str, index: &str, f: impl Fn(&Path)) -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("fuego-drama3-files-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let files = [("config.json", "{}"), ("model.safetensors.index.json", index), ("one.safetensors", "first"), ("two.safetensors", "second")];
        let hashes = files.map(|(_, text)| sha256(text.as_bytes()));
        let list: Vec<_> = files.iter().zip(&hashes).map(|((name, text), sha256)| Listed { name, size: text.len() as u64, sha256 }).collect();
        for (name, text) in files {
            std::fs::write(dir.join(name), text).unwrap();
        }
        f(&dir);
        let result = check(&dir, &list);
        std::fs::remove_dir_all(&dir).unwrap();
        result
    }

    fn refused(name: &str, index: &str, f: impl Fn(&Path), wants: &[&str]) {
        let error = checked(name, index, f).unwrap_err();
        for want in wants.iter().chain(&[REVISION]) {
            assert!(error.contains(want), "{name}: {want:?} is not in {error:?}");
        }
    }

    #[test]
    fn the_listed_files_are_accepted() {
        assert_eq!(checked("good", INDEX, |_| {}), Ok(()));
        // Files the program does not read may lie beside them.
        assert_eq!(checked("beside", INDEX, |d| std::fs::write(d.join("README.md"), "x").unwrap()), Ok(()));
    }

    #[test]
    fn missing_cut_changed_and_unlisted_files_are_refused() {
        let hash = sha256(b"second");
        let write = |name: &'static str, text: &'static str| move |d: &Path| std::fs::write(d.join(name), text).unwrap();
        refused("missing", INDEX, |d| std::fs::remove_file(d.join("two.safetensors")).unwrap(), &["two.safetensors", "6 bytes", &hash]);
        refused("cut", INDEX, write("two.safetensors", "sec"), &["two.safetensors: found 3 bytes", "expected 6 bytes", &hash]);
        refused("changed", INDEX, write("two.safetensors", "sEcond"), &["two.safetensors: found SHA-256", "expected 6 bytes", &hash]);
        refused("config", INDEX, write("config.json", "[]"), &["config.json: found SHA-256"]);
        refused("extra", INDEX, write("three.safetensors", "third"), &["three.safetensors: an unexpected weights file"]);
        refused("second-index", INDEX, write("other.safetensors.index.json", "{}"), &["other.safetensors.index.json: an unexpected"]);
    }

    #[test]
    fn a_file_of_another_size_is_refused_before_it_is_read() {
        let huge = |d: &Path| {
            std::fs::File::create(d.join("config.json")).unwrap().set_len(1 << 40).unwrap();
            let error = read(d, &Listed { name: "config.json", size: 2, sha256: "" }).unwrap_err();
            assert!(error.contains("found 1099511627776 bytes"), "{error}");
        };
        refused("huge", INDEX, huge, &["config.json: found 1099511627776 bytes"]);
    }

    #[test]
    fn an_index_names_listed_weights_only() {
        for name in ["../one.safetensors", "/one.safetensors", "three.safetensors", "config.json"] {
            let index = format!(r#"{{"weight_map":{{"a":"one.safetensors","b":"{name}"}}}}"#);
            refused("index", &index, |_| {}, &["model.safetensors.index.json: names", name]);
        }
    }

    #[test]
    fn the_model_list_is_whole() {
        for (i, f) in MODEL_FILES.iter().enumerate() {
            assert!(f.size > 0 && f.sha256.len() == 64 && !MODEL_FILES[..i].iter().any(|g| g.name == f.name || g.sha256 == f.sha256), "{}", f.name);
        }
        for i in 1..=15 {
            let name = format!("model-{i:05}-of-00015.safetensors");
            assert!(MODEL_FILES.iter().any(|f| f.name == name), "{name}");
        }
    }
}
