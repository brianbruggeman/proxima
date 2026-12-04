use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    if let Ok(libtorch) = env::var("LIBTORCH") {
        // guard-run.sh is a sip-protected sh, so macos drops DYLD_* before the bench starts; the rpath is the only path that survives
        println!("cargo:rustc-link-arg=-Wl,-rpath,{libtorch}/lib");
    }
}
