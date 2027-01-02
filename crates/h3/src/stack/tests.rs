use super::*;
use crate::bundle::{schema, MERGE_FORMULA};
use fuego_bundle::digest_hex;
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    os::unix::fs::symlink,
    process::Command,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

#[test]
fn step_and_stack_indices_refuse_fifos_and_symlinks_without_waiting() {
    struct IndexDir(PathBuf);

    impl Drop for IndexDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    let dir = IndexDir(std::env::temp_dir().join(format!(
        "fuego-h3-index-types-{}",
        std::process::id()
    )));
    fs::create_dir(&dir.0).unwrap();
    let fifo = dir.0.join("fifo");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    let regular = dir.0.join("regular");
    fs::write(&regular, b"{}").unwrap();
    let (done, result) = mpsc::channel();
    let root = dir.0.clone();
    let worker = thread::spawn(move || {
        let pin = sha(b"{}");
        for name in ["stack.json", "step.json"] {
            let path = root.join(name);
            let error = || {
                let opened = match name {
                    "stack.json" => Stack::open(&root, &pin).map(|_| ()),
                    _ => crate::ends::StepBundle::open(&root, &pin).map(|_| ()),
                };
                opened.unwrap_err()
            };
            fs::rename(&fifo, &path).unwrap();
            assert_eq!(error(), format!("H3 {name}: expected a regular file"));
            fs::rename(&path, &fifo).unwrap();
            for target in [&fifo, &regular] {
                symlink(target, &path).unwrap();
                // Linux O_NOFOLLOW rejects the symlink with ELOOP, before reading its target.
                let message = error();
                assert!(message.starts_with(&format!("H3 {name}: ")), "{message}");
                assert!(message.ends_with("(os error 40)"), "{message}");
                fs::remove_file(&path).unwrap();
            }
        }
        done.send(()).unwrap();
    });
    let outcome = result.recv_timeout(Duration::from_secs(2));
    assert_ne!(
        outcome,
        Err(mpsc::RecvTimeoutError::Timeout),
        "index open blocked"
    );
    worker.join().unwrap();
}

fn sha(bytes: &[u8]) -> String {
    String::from_utf8(digest_hex(Sha256::digest(bytes).as_ref()).to_vec()).unwrap()
}

struct Inventory {
    root: PathBuf,
    index: Value,
}

impl Inventory {
    fn new(recipe: Recipe) -> Self {
        Self::with_last_block_adapter(recipe, Some(&"b".repeat(64)))
    }

    fn with_last_block_adapter(recipe: Recipe, last_adapter: Option<&str>) -> Self {
        Self::with_last_block_provenance(recipe, last_adapter, Some(MERGE_FORMULA))
    }

    fn with_last_block_provenance(
        recipe: Recipe,
        last_adapter: Option<&str>,
        last_formula: Option<&str>,
    ) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "fuego-h3-stack-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let revision = "a".repeat(match recipe {
            Recipe::Fl2va => 40,
            Recipe::Singularity => 64,
        });
        let adapter = "b".repeat(64);
        let repository = "local/synthetic";
        let mut size = 0;
        let tensors: Vec<_> = schema(recipe)
            .iter()
            .map(|(name, dtype, shape)| {
                let offset = size;
                let len = shape.iter().product::<usize>() as u64 * 2;
                size += len;
                json!({"file":"weights.bin","tensor":{
                    "name": name, "dtype": format!("{dtype:?}"), "shape": shape, "offset": offset, "size":len
                }})
            })
            .collect();
        let blocks: Vec<_> = (0..BLOCKS).map(|i| {
            let dir = root.join(format!("b{i:02}"));
            fs::create_dir(&dir).unwrap();
            let mut config = json!({"block":i,"mode":"merged"});
            let declared_formula = if i == BLOCKS - 1 { last_formula } else { Some(MERGE_FORMULA) };
            if let Some(formula) = declared_formula {
                config["merge_formula"] = json!(formula);
            }
            let declared_adapter = if i == BLOCKS - 1 {
                last_adapter
            } else {
                Some(adapter.as_str())
            };
            if let Some(digest) = declared_adapter {
                config["adapter_sha256"] = json!(digest);
            }
            let config = config.to_string();
            fs::write(dir.join("LICENSE"), b"x").unwrap();
            fs::write(dir.join("block.json"), &config).unwrap();
            File::create(dir.join("weights.bin")).unwrap().set_len(size).unwrap();
            let manifest = json!({"version":1, "identity":{
                "recipe":"h3", "variant":recipe.variant(), "upstream_repository":repository,
                "upstream_revision":revision, "license":{"name":"test","file":"LICENSE"}},
                "files":[
                    {"path":"LICENSE", "size":1, "sha256":sha(b"x")},
                    {"path":"block.json", "size":config.len(), "sha256":sha(config.as_bytes()),"config":true},
                    {"path":"weights.bin", "size":size, "sha256":"c".repeat(64)}
                ], "tensors":tensors});
            let manifest = serde_json::to_vec(&manifest).unwrap();
            fs::write(dir.join("bundle.json"), &manifest).unwrap();
            json!({"block":i,"bundle_sha256":sha(&manifest)})
        }).collect();
        let index = json!({"version":1,"recipe":recipe.variant(),"mode":"merged", "upstream_repository":repository,
            "upstream_revision":revision,"adapter_sha256":adapter,"merge_formula":MERGE_FORMULA,"blocks":blocks});
        Self { root, index }
    }

    fn write_step(&self, recipe: Recipe, adapter: &str, wrong_rope_dtype: bool) -> String {
        self.write_step_with_formula(recipe, adapter, wrong_rope_dtype, Some(MERGE_FORMULA))
    }

    fn write_step_with_formula(
        &self,
        recipe: Recipe,
        adapter: &str,
        wrong_rope_dtype: bool,
        merge_formula: Option<&str>,
    ) -> String {
        let dir = self.root.join("ends");
        fs::create_dir_all(&dir).unwrap();
        let mut config = json!({"mode":"merged","adapter_sha256":adapter});
        if let Some(formula) = merge_formula {
            config["merge_formula"] = json!(formula);
        }
        let config = serde_json::to_vec(&config).unwrap();
        let mut size = 0;
        let tensors: Vec<_> = crate::ends::schema(recipe)
            .into_iter()
            .map(|(name, dtype, shape)| {
                let offset = size;
                let bytes = shape.iter().product::<usize>()
                    * if dtype == fuego_bundle::Dtype::F32 {
                        4
                    } else {
                        2
                    };
                size += bytes;
                json!({"file":"weights.bin","tensor":{
                    "name": name, "dtype": if wrong_rope_dtype && name == "rope.inv_freq" {
                        "I32".into()
                    } else { format!("{dtype:?}") }, "shape": shape, "offset": offset, "size":bytes
                }})
            })
            .collect();
        fs::write(dir.join("LICENSE"), b"x").unwrap();
        fs::write(dir.join("ends.json"), &config).unwrap();
        File::create(dir.join("weights.bin"))
            .unwrap()
            .set_len(size as u64)
            .unwrap();
        let manifest = serde_json::to_vec(&json!({
            "version":1,"identity":{
                "recipe":"h3","variant":recipe.variant(),"upstream_repository":self.index["upstream_repository"],
                "upstream_revision":self.index["upstream_revision"],"license":{"name":"test","file":"LICENSE"}
            },
            "files":[
                {"path":"LICENSE","size":1,"sha256":sha(b"x")},
                {"path":"ends.json","size":config.len(),"sha256":sha(&config),"config":true},
                {"path":"weights.bin","size":size,"sha256":"c".repeat(64)}
            ],
            "tensors":tensors,
        })).unwrap();
        fs::write(dir.join("bundle.json"), &manifest).unwrap();
        let step = serde_json::to_vec(&json!({
            "version":1,"stack_sha256":self.write_index(),"ends_sha256":sha(&manifest)
        }))
        .unwrap();
        fs::write(self.root.join("step.json"), &step).unwrap();
        sha(&step)
    }

    fn write_index(&self) -> String {
        let bytes = serde_json::to_vec(&self.index).unwrap();
        fs::write(self.root.join("stack.json"), &bytes).unwrap();
        sha(&bytes)
    }
}

impl Drop for Inventory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn preflights_the_last_block_and_refuses_one_byte_short_before_upload() {
    let inventory = Inventory::new(Recipe::Singularity);
    let sha256 = inventory.write_index();
    let stack = Stack::open(&inventory.root, &sha256).unwrap();
    let configs: u64 = (0..BLOCKS)
        .map(|i| {
            fs::metadata(inventory.root.join(format!("b{i:02}/block.json")))
                .unwrap()
                .len()
        })
        .sum();
    assert_eq!(stack.resident_bytes(), 64_557_184_000 + configs);
    let run_bytes = 4_528_653_106;
    let peak = 64_557_184_000 + configs + run_bytes;
    let budget = MemoryBudget {
        capacity_bytes: peak - 1,
        available_bytes: peak,
    };
    assert_eq!(
        stack.load(&mut NoUpload, budget, run_bytes).unwrap_err(),
        format!(
            "bundle needs {peak} bytes, exceeds memory limit {}",
            peak - 1
        )
    );
    fs::remove_file(inventory.root.join("b49/weights.bin")).unwrap();
    let err = Stack::open(&inventory.root, &sha256).err().unwrap();
    assert!(err.starts_with("H3 stack b49:"), "{err}");
    assert!(err.contains("weights.bin"), "{err}");
}

#[test]
fn refuses_base_mode_and_wrong_ordinal_even_when_index_is_pinned() {
    let blocks: Vec<_> = (0..BLOCKS)
        .map(|i| json!({"block":i,"bundle_sha256":"b".repeat(64)}))
        .collect();
    let mut index = json!({"version":1,"recipe":"fl2va","mode":"base", "upstream_repository":"local/synthetic",
        "upstream_revision":"a".repeat(40),"adapter_sha256":"c".repeat(64),"merge_formula":MERGE_FORMULA,"blocks":blocks});
    let parse = |value: &Value| {
        let data = serde_json::to_vec(value).unwrap();
        Index::parse(&data, &sha(&data)).err().unwrap()
    };
    assert_eq!(
        parse(&index),
        "unsupported H3 stack weight mode \"base\"; expected merged"
    );
    index["mode"] = json!("merged");
    index["blocks"][49]["block"] = json!(48);
    assert_eq!(
        parse(&index),
        "H3 stack b49: wrong ordinal or invalid bundle digest"
    );
}

#[test]
fn refuses_missing_or_unsupported_merge_formulas_in_pinned_stack_and_block() {
    for (formula, found) in [
        (None, "<missing>"),
        (Some("fp32_add_then_bf16"), "\"fp32_add_then_bf16\""),
    ] {
        let mut inventory =
            Inventory::with_last_block_provenance(Recipe::Fl2va, Some(&"b".repeat(64)), formula);
        let err = Stack::open(&inventory.root, &inventory.write_index())
            .err()
            .unwrap();
        assert_eq!(
            err,
            format!("H3 stack b49: block.json: expected merge_formula {MERGE_FORMULA:?}, found {found}; export the bundle anew")
        );
        if let Some(formula) = formula {
            inventory.index["merge_formula"] = json!(formula);
        } else {
            inventory
                .index
                .as_object_mut()
                .unwrap()
                .remove("merge_formula");
        }
        let err = Stack::open(&inventory.root, &inventory.write_index())
            .err()
            .unwrap();
        assert_eq!(
            err,
            format!("H3 stack.json: expected merge_formula {MERGE_FORMULA:?}, found {found}; export the bundle anew")
        );
    }
}

#[test]
fn rejects_a_different_adapter_in_a_pinned_block_at_the_correct_ordinal() {
    let other = "c".repeat(64);
    let inventory = Inventory::with_last_block_adapter(Recipe::Fl2va, Some(&other));
    let err = Stack::open(&inventory.root, &inventory.write_index())
        .err()
        .unwrap();
    assert_eq!(
        err,
        format!(
            "H3 stack b49: expected mode \"merged\" and adapter {}, found mode \"merged\" and adapter {other:?}",
            "b".repeat(64)
        )
    );
}

#[test]
fn rejects_a_pinned_stack_block_without_exported_adapter_provenance() {
    let inventory = Inventory::with_last_block_adapter(Recipe::Fl2va, None);
    let err = Stack::open(&inventory.root, &inventory.write_index())
        .err()
        .unwrap();
    assert_eq!(
        err,
        "H3 stack b49: block.json lacks mode or adapter_sha256; export the stack anew"
    );
}

#[test]
fn dry_verification_refuses_same_size_component_tampering() {
    let inventory = Inventory::new(Recipe::Fl2va);
    let sha256 = inventory.write_index();
    fs::write(inventory.root.join("b00/LICENSE"), b"y").unwrap();
    let stack = Stack::open(&inventory.root, &sha256).unwrap();
    assert_eq!(
        stack.verify().unwrap_err(),
        "H3 stack b00: \"LICENSE\": SHA-256 mismatch"
    );
}

#[test]
fn joins_exact_ends_inventory_before_admitting_any_weight_upload() {
    use crate::ends::StepBundle;
    for (recipe, ends_bytes) in [
        (Recipe::Fl2va, 1_602_308_192),
        (Recipe::Singularity, 1_723_246_144),
    ] {
        let inventory = Inventory::new(recipe);
        let adapter = inventory.index["adapter_sha256"].as_str().unwrap();
        let pin = inventory.write_step(recipe, adapter, false);
        let step = StepBundle::open(&inventory.root, &pin).unwrap();
        assert_eq!(step.recipe(), recipe);
        let stack = Stack::open(&inventory.root, &inventory.write_index()).unwrap();
        let ends_config = fs::metadata(inventory.root.join("ends/ends.json"))
            .unwrap()
            .len();
        let expected = stack.resident_bytes() + ends_bytes + ends_config + STAGING_BYTES as u64;
        assert_eq!(step.reservation(0).unwrap().load_peak_bytes, expected);
        let budget = MemoryBudget {
            capacity_bytes: expected - 1,
            available_bytes: expected - 1,
        };
        assert!(step.load(&mut NoUpload, budget, 0).is_err());
        assert!(StepBundle::open(&inventory.root, &"1".repeat(64))
            .err()
            .unwrap()
            .contains("SHA-256"));

        let pin = inventory.write_step(recipe, &"d".repeat(64), false);
        assert!(StepBundle::open(&inventory.root, &pin)
            .err()
            .unwrap()
            .contains("merged adapter"));
        let pin = inventory.write_step(recipe, adapter, true);
        assert!(StepBundle::open(&inventory.root, &pin)
            .err()
            .unwrap()
            .contains("rope.inv_freq"));
    }
}

#[test]
fn refuses_missing_or_unsupported_merge_formulas_in_pinned_ends() {
    use crate::ends::StepBundle;
    let recipe = Recipe::Fl2va;
    let inventory = Inventory::new(recipe);
    let adapter = inventory.index["adapter_sha256"].as_str().unwrap();
    for (formula, found) in [
        (None, "<missing>"),
        (Some("fp32_add_then_bf16"), "\"fp32_add_then_bf16\""),
    ] {
        let pin = inventory.write_step_with_formula(recipe, adapter, false, formula);
        let err = StepBundle::open(&inventory.root, &pin).err().unwrap();
        assert_eq!(
            err,
            format!("H3 ends.json: expected merge_formula {MERGE_FORMULA:?}, found {found}; export the bundle anew")
        );
    }
}

struct NoUpload;
impl Upload for NoUpload {
    type Staging = Vec<u8>;
    type Weight = ();

    fn staging(&mut self, _: usize) -> Result<Self::Staging, String> {
        panic!("a refused stack must not begin upload")
    }
    fn allocate(&mut self, _: usize) -> Result<(), String> {
        unreachable!()
    }
    fn copy(&mut self, _: &mut (), _: usize, _: &[u8]) -> Result<(), String> {
        unreachable!()
    }
}
