//! Exercise the device backend against real hardware, outside the app.
//!
//! ```sh
//! cargo run -p maple-device --example devices              # list, open, catalog
//! cargo run -p maple-device --example devices -- <out-dir> # …and copy the first photo there
//! ```
//!
//! The work runs on a worker thread while the main thread runs the main run
//! loop — the arrangement the app has, where winit's `NSApplication` is that
//! run loop. Draining only the dispatch queue (`dispatch_main`) is *not*
//! enough: ImageCaptureCore delivers through the run loop, and nothing
//! arrives.

use std::time::Duration;

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "maple_device=trace".into()),
        )
        .init();
    let out_dir = std::env::args().nth(1).map(std::path::PathBuf::from);
    std::thread::spawn(move || {
        let code = match run(out_dir) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("error: {e:#}");
                1
            }
        };
        std::process::exit(code);
    });
    #[cfg(target_os = "macos")]
    objc2_foundation::NSRunLoop::mainRunLoop().run();
    #[cfg(not(target_os = "macos"))]
    loop {
        std::thread::park();
    }
}

fn run(out_dir: Option<std::path::PathBuf>) -> anyhow::Result<()> {
    maple_device::start_watching();
    println!("waiting for devices (plug in and unlock an iPhone)…");
    let mut devices = Vec::new();
    for _ in 0..40 {
        devices = maple_device::devices();
        if !devices.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    if devices.is_empty() {
        anyhow::bail!("no devices found within 10 s");
    }
    for d in &devices {
        println!("  {} ({})", d.name, d.id);
    }

    let device = &devices[0];
    let session = maple_device::Session::open(
        &device.id,
        Duration::from_secs(60),
        &mut |status| println!("  … {status:?}"),
        &|| false,
    )?;
    let files = session.files();
    let total: u64 = files.iter().map(|f| f.size).sum();
    println!("{} files, {:.1} GB", files.len(), total as f64 / 1e9);
    for f in files.iter().take(5) {
        println!("  {} {} B {:?}", f.rel_path, f.size, f.modified);
    }

    if let Some(out_dir) = out_dir {
        let Some((index, file)) = files
            .iter()
            .enumerate()
            .find(|(_, f)| f.rel_path.to_ascii_lowercase().ends_with(".heic"))
            .or_else(|| files.iter().enumerate().next())
        else {
            anyhow::bail!("nothing to copy");
        };
        let started = std::time::Instant::now();
        let bytes = session.read(index, Duration::from_secs(30))?;
        let name = file.rel_path.rsplit('/').next().unwrap_or("photo");
        std::fs::create_dir_all(&out_dir)?;
        std::fs::write(out_dir.join(name), &bytes)?;
        let secs = started.elapsed().as_secs_f64();
        println!(
            "read {} ({} B) in {:.2} s — {:.1} MB/s",
            file.rel_path,
            bytes.len(),
            secs,
            bytes.len() as f64 / 1e6 / secs
        );
    }
    Ok(())
}
