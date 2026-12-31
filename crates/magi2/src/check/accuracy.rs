use super::{TAP_COUNT, Tap};
use serde::Deserialize;
use std::sync::OnceLock;

pub(crate) const REL_L2_FACTOR: f64 = 1.10;
pub(crate) const ROW_Q95_FACTOR: f64 = 1.10;
pub(crate) const ROW_MAX_FACTOR: f64 = 1.50;
pub(crate) const HEAD_MAX_FACTOR: f64 = 1.50;
pub(crate) const COHORT_FACTOR: f64 = 1.25;
pub(crate) const COHORT_MIN_ROWS: usize = 8;
pub(crate) const NORM_FLOOR_FRACTION: f64 = 0.01;
pub(crate) const ROUTER_RADIUS_DIVISOR: f64 = 25.0;

pub(super) fn checks_average(layer: usize, tap: Tap) -> bool {
    layer == 0 || (tap as usize <= Tap::MlpSplit as usize)
}

#[derive(Deserialize)]
struct GuardFile {
    bounds: Vec<Bound>,
}

#[derive(Deserialize)]
struct Bound {
    layer: usize,
    tap: String,
    metric: Metric,
    limit: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Metric {
    RelL2,
    MaxAbs,
    SetMismatch,
    MaxSetMismatch,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Guard {
    pub relative: Option<f64>,
    pub maximum: Option<f64>,
}

pub(crate) fn qualify_routed_reference(
    original: &str,
    relative: f64,
    maximum: f64,
) -> Result<(), String> {
    let bound = guard(2, Tap::RoutedOut);
    if relative > bound.relative.unwrap() || maximum > bound.maximum.unwrap() {
        return Err(format!(
            "reference not accepted: {} {original} vs FP32 outside original-only broad guard (rel_l2={relative}, max_abs={maximum})",
            Tap::RoutedOut.name()
        ));
    }
    Ok(())
}

pub(super) fn guard(layer: usize, tap: Tap) -> Guard {
    static GUARDS: OnceLock<[[Guard; TAP_COUNT]; 2]> = OnceLock::new();
    GUARDS.get_or_init(|| {
        let file: GuardFile = serde_json::from_str(include_str!("stage-broad-guard.json"))
            .expect("embedded original-only broad guard is valid");
        let mut guards = [[Guard::default(); TAP_COUNT]; 2];
        for b in file.bounds {
            let layer = match b.layer {
                0 => 0,
                2 => 1,
                _ => panic!("unknown broad guard layer {}", b.layer),
            };
            let tap = Tap::ORDER
                .into_iter()
                .find(|t| t.name() == b.tap)
                .expect("known guard tap");
            assert!(tap.applies(b.layer) && tap.fusion().is_none());
            let bound = &mut guards[layer][tap as usize];
            let field = match b.metric {
                Metric::SetMismatch if tap == Tap::RouterIds => &mut bound.relative,
                Metric::MaxSetMismatch if tap == Tap::RouterIds => &mut bound.maximum,
                Metric::RelL2 if tap != Tap::RouterIds => &mut bound.relative,
                Metric::MaxAbs if tap != Tap::RouterIds => &mut bound.maximum,
                _ => panic!("wrong guard metric for {}", b.tap),
            };
            assert!(b.limit.is_finite() && b.limit >= 0.0 && field.replace(b.limit).is_none());
        }
        for (layer, guards) in [0, 2].into_iter().zip(&mut guards) {
            for tap in Tap::ORDER
                .into_iter()
                .filter(|t| t.applies(layer) && t.fusion().is_none())
            {
                let bound = &mut guards[tap as usize];
                assert!(bound.relative.is_some() && bound.maximum.is_some());
                if checks_average(layer, tap) {
                    bound.relative = None;
                }
            }
        }
        guards
    })[usize::from(layer == 2)][tap as usize]
}
