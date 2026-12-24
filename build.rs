fn main() {
    // libsoxr is present as a versioned .so without a -dev symlink
    println!("cargo:rustc-link-arg=-l:libsoxr.so.0");
}
