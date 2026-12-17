// `cfg(mt)`: renderer worker threads are available: everywhere except
// WebAssembly, where they need the `threads` feature (and a build with
// shared memory and the `atomics` target feature, see build-web.sh).
fn main() {
    println!("cargo::rustc-check-cfg=cfg(mt)");
    println!("cargo::rerun-if-changed=build.rs");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if arch != "wasm32" || std::env::var_os("CARGO_FEATURE_THREADS").is_some() {
        println!("cargo::rustc-cfg=mt");
    }
}
