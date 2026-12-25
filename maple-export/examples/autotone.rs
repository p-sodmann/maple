//! Render a photo with automatic tone through the real export path.
//!
//! ```sh
//! cargo run --release -p maple-export --example autotone -- <photo> <out.png> [amount]
//! ```
//!
//! Decodes as an export does (orientation applied), renders with
//! `Adjustments { auto: amount }` through `render::render_export`, and writes
//! an 8-bit PNG. Prints how long the LUT prediction and the render took.
//! Uses the model the app downloaded (`config_dir()/models`), or
//! `MAPLE_ADAINT_MODEL`; fetch it with `scripts/adaint/fetch_model.py`.

use std::time::Instant;

use maple_export::{adaint, render, Edits};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [src, out, rest @ ..] = args.as_slice() else {
        return Err("usage: autotone <photo> <out.png> [amount]".into());
    };
    let amount: f32 = rest.first().map(|a| a.parse().map_err(|e| format!("amount: {e}"))).transpose()?.unwrap_or(100.0);
    let bytes = std::fs::read(src).map_err(|e| format!("{src}: {e}"))?;
    let img = maple_import::decode_image_bytes(&bytes).map_err(|e| format!("decode: {e}"))?.into_rgba32f();

    adaint::configure(
        std::env::var_os("MAPLE_ADAINT_MODEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| maple_state::config_dir().join("models").join(adaint::MODEL_FILE)),
    );
    let t = Instant::now();
    let lut = adaint::installed()?.lut_for_rgba32f(&img);
    let predict = t.elapsed();

    let mut edits = Edits::default();
    edits.adjustments.auto = amount;
    let t = Instant::now();
    let rendered = render::render_export(&img, &edits)?;
    let total = t.elapsed();

    let rgb = image::RgbImage::from_fn(rendered.width(), rendered.height(), |x, y| {
        let p = rendered.get_pixel(x, y).0;
        image::Rgb([0, 1, 2].map(|c| (p[c] * 255.0).round().clamp(0.0, 255.0) as u8))
    });
    rgb.save(out).map_err(|e| format!("{out}: {e}"))?;
    eprintln!(
        "{}×{}: LUT predicted in {predict:.0?}, export render (incl. a second prediction) {total:.0?}; vertices[R][1..4] {:?}",
        img.width(),
        img.height(),
        &lut.vertices[0][1..4]
    );
    Ok(())
}
