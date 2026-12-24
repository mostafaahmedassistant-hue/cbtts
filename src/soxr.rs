// libsoxr bound at runtime with dlopen, so the binary still runs (on its own resampler) where
// libsoxr is not installed. NULL io/quality specs select soxr's defaults, which keeps every opaque
// struct on the C side: only create / process / delete cross the boundary.
use std::ffi::c_void;
use std::os::raw::c_char;
use std::sync::OnceLock;

type Create = unsafe extern "C" fn(
    f64,
    f64,
    u32,
    *mut *const c_char,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut *mut c_void,
) -> *const c_char;
type Process = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    usize,
    *mut usize,
    *mut f32,
    usize,
    *mut usize,
) -> *const c_char;
type Delete = unsafe extern "C" fn(*mut c_void);

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

struct Soxr {
    create: Create,
    process: Process,
    delete: Delete,
}

static SOXR: OnceLock<Option<Soxr>> = OnceLock::new();

fn load() -> Option<&'static Soxr> {
    SOXR.get_or_init(|| unsafe {
        let mut h: *mut c_void = std::ptr::null_mut();
        for name in [
            "/usr/lib/x86_64-linux-gnu/libsoxr.so.0",
            "/lib/x86_64-linux-gnu/libsoxr.so.0",
            "/usr/lib/libsoxr.so.0",
            "libsoxr.so.0",
        ] {
            let c = std::ffi::CString::new(name).ok()?;
            h = dlopen(c.as_ptr(), 2 /* RTLD_NOW */);
            if !h.is_null() {
                break;
            }
        }
        if h.is_null() {
            return None;
        }
        let sym = |n: &str| -> *mut c_void {
            let c = std::ffi::CString::new(n).unwrap();
            dlsym(h, c.as_ptr())
        };
        let (c, p, d) = (sym("soxr_create"), sym("soxr_process"), sym("soxr_delete"));
        if c.is_null() || p.is_null() || d.is_null() {
            return None;
        }
        Some(Soxr {
            create: std::mem::transmute::<*mut c_void, Create>(c),
            process: std::mem::transmute::<*mut c_void, Process>(p),
            delete: std::mem::transmute::<*mut c_void, Delete>(d),
        })
    })
    .as_ref()
}

/// Is libsoxr usable in this process?
pub fn available() -> bool {
    load().is_some()
}

/// Resample mono f32 with soxr's default quality. None when libsoxr is missing or errors.
pub fn resample(y: &[f32], from: u32, to: u32) -> Option<Vec<f32>> {
    if from == to {
        return Some(y.to_vec());
    }
    let s = load()?;
    unsafe {
        let mut err: *const c_char = std::ptr::null();
        let mut h: *mut c_void = std::ptr::null_mut();
        let e = (s.create)(
            from as f64,
            to as f64,
            1,
            &mut err,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            &mut h,
        );
        if !e.is_null() || h.is_null() {
            let msg = if e.is_null() {
                "soxr_create returned a null handle".to_string()
            } else {
                std::ffi::CStr::from_ptr(e).to_string_lossy().into_owned()
            };
            eprintln!("soxr: create failed: {msg}");
            return None;
        }
        let cap = (y.len() as f64 * to as f64 / from as f64).ceil() as usize + 64;
        let mut out = vec![0f32; cap];
        let mut idone = 0usize;
        let mut odone = 0usize;
        let e = (s.process)(
            h,
            y.as_ptr(),
            y.len(),
            &mut idone,
            out.as_mut_ptr(),
            cap,
            &mut odone,
        );
        // flush whatever is still inside the filter
        let mut tail = 0usize;
        if e.is_null() && odone < cap {
            let e2 = (s.process)(
                h,
                std::ptr::null(),
                0,
                &mut idone,
                out.as_mut_ptr().add(odone),
                cap - odone,
                &mut tail,
            );
            if !e2.is_null() {
                tail = 0;
            }
        }
        (s.delete)(h);
        if !e.is_null() {
            eprintln!("soxr: process failed: {}", std::ffi::CStr::from_ptr(e).to_string_lossy());
            return None;
        }
        out.truncate(odone + tail);
        Some(out)
    }
}
