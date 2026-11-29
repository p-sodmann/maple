//! Delete the rows the library scanner minted from an attached phone's
//! staged originals — and tombstone them, so every peer drops its phantoms.
//!
//! ```sh
//! cargo run --release -p maple-db --bin repair-staging -- <library.db>
//! cargo run --release -p maple-db --bin repair-staging -- <library.db> --apply
//! cargo run --release -p maple-db --bin repair-staging -- <library.db> --root <dir>
//! ```
//!
//! Reports by default; `--apply` is what deletes. No file is touched. The
//! damage is described in `maple_db::repair`.
//!
//! The staging roots default to this machine's — the legacy
//! `config_dir()/devices` and the current `config_dir()/.devices` — so run it
//! **on the device that staged** (the Mac whose phone was imported), with the
//! app stopped, then let a sync pass run: the tombstones are what clear the
//! master's "held on <device>" rows. `--root` (repeatable) replaces the
//! defaults, for a database copied off another machine.

use std::path::PathBuf;

use maple_db::Database;

const USAGE: &str = "usage: repair-staging <library.db> [--apply] [--root <dir>]...\n\n\
Without --apply nothing is changed: the rows under a device staging folder\n\
are listed and the program exits. --root replaces the default staging roots\n\
(this machine's config_dir()/devices and config_dir()/.devices).";

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let mut db_path = None;
    let mut apply = false;
    let mut roots = Vec::new();
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--apply") => apply = true,
            Some("--root") => match args.next() {
                Some(dir) => roots.push(PathBuf::from(dir)),
                None => usage(),
            },
            Some("-h" | "--help") => usage(),
            Some(other) if other.starts_with("--") => usage(),
            _ if db_path.is_none() => db_path = Some(PathBuf::from(arg)),
            _ => usage(),
        }
    }
    let Some(db_path) = db_path else { usage() };
    if roots.is_empty() {
        roots = vec![
            maple_state::legacy_device_staging_dir(),
            maple_state::device_staging_dir(),
        ];
    }

    let db = Database::open(&db_path)?;
    let staged = db.staged_rows(&roots)?;

    println!("Staging roots:");
    for root in &roots {
        println!("  {}", root.display());
    }
    if staged.is_empty() {
        println!("\nNothing to repair: no local row lies under a staging folder.");
        return Ok(());
    }

    println!("\n{} row(s) minted from staged originals:\n", staged.len());
    for row in staged.iter().take(50) {
        println!("  image {:>6}  {}", row.image_id, row.path.display());
    }
    if staged.len() > 50 {
        println!("  … and {} more", staged.len() - 50);
    }

    if !apply {
        println!(
            "\nReport only. Re-run with --apply to tombstone and delete {} row(s).",
            staged.len()
        );
        return Ok(());
    }

    let deleted = db.repair_staged_rows(&roots)?;
    println!(
        "\nDeleted {deleted} row(s). Let a sync pass run so the peers receive the tombstones."
    );
    Ok(())
}

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}
