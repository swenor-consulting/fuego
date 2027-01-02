use std::{env, ffi::c_void, ptr};

const ENV: &str = "FUEGO_MAGI2_CUDA_WAIT";
const CU_CTX_SCHED_MASK: u32 = 0x07;
const CU_CTX_SCHED_BLOCKING_SYNC: u32 = 0x04;

unsafe extern "C" {
    fn cuInit(flags: u32) -> i32;
    fn cuCtxGetCurrent(context: *mut *mut c_void) -> i32;
    fn cuDeviceGet(device: *mut i32, ordinal: i32) -> i32;
    fn cuDevicePrimaryCtxGetState(device: i32, flags: *mut u32, active: *mut i32) -> i32;
    fn cuDevicePrimaryCtxSetFlags_v2(device: i32, flags: u32) -> i32;
}

fn check(rc: i32, operation: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("CUDA wait policy: {operation} failed (CUresult {rc})"))
    }
}

pub(super) fn configure() -> Result<(), String> {
    match env::var(ENV).as_deref() {
        Err(env::VarError::NotPresent) | Ok("auto") => return Ok(()),
        Ok("blocking") => {}
        _ => return Err(format!("{ENV} must be auto or blocking")),
    }

    // Driver initialization and the queries below do not create or retain a context.
    // All MAGI-2 GPU work uses the default (first visible) device on one Spark per rank.
    unsafe {
        check(cuInit(0), "cuInit")?;
        let mut current = ptr::null_mut();
        check(cuCtxGetCurrent(&mut current), "cuCtxGetCurrent")?;
        if !current.is_null() {
            return Err("CUDA wait policy cannot be set: CUDA context is already current at startup".into());
        }
        let mut device = 0;
        check(cuDeviceGet(&mut device, 0), "cuDeviceGet(0)")?;
        let (mut flags, mut active) = (0, 0);
        check(cuDevicePrimaryCtxGetState(device, &mut flags, &mut active), "cuDevicePrimaryCtxGetState")?;
        if active != 0 {
            return Err("CUDA wait policy cannot be set: primary CUDA context is already active at startup".into());
        }
        check(
            cuDevicePrimaryCtxSetFlags_v2(device, (flags & !CU_CTX_SCHED_MASK) | CU_CTX_SCHED_BLOCKING_SYNC),
            "cuDevicePrimaryCtxSetFlags",
        )?;
    }
    eprintln!("CUDA wait policy: blocking (configured before context creation)");
    Ok(())
}
