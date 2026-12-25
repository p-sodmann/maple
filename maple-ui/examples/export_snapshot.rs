//! Renders the export windows with sample data and saves PNG snapshots, for
//! checking layout without driving the app by hand.
//!
//! cargo run -p maple-ui --example export_snapshot -- <out-dir> [dark|light] [setup|review]
//!
//! Opens each window briefly on the current display.

use std::path::PathBuf;
use std::time::Duration;

use maple_ui::{ExportReviewWindow, ExportSetupWindow, FilmItem, Notice, ScopeOption};
use slint::{ComponentHandle, ModelRc, SharedString, VecModel};

/// Save a snapshot once the window has actually drawn something (the first
/// frames on Wayland can come back blank). Returns whether it saved.
fn save(win: &slint::Window, path: &PathBuf) -> bool {
    match win.take_snapshot() {
        Ok(buf) => {
            let bytes = buf.as_bytes();
            let first = &bytes[..4];
            if bytes.chunks(4).all(|px| px == first) {
                return false;
            }
            let img = image::RgbaImage::from_raw(buf.width(), buf.height(), bytes.to_vec()).unwrap();
            img.save(path).unwrap();
            println!("wrote {}", path.display());
            true
        }
        Err(e) => {
            eprintln!("snapshot failed: {e}");
            false
        }
    }
}

/// Poll until `save` succeeds (or ~10 s pass), then quit the event loop.
fn snapshot_then_quit(win: slint::Weak<impl ComponentHandle + 'static>, path: PathBuf) {
    let tries = std::rc::Rc::new(std::cell::Cell::new(0));
    let timer = std::rc::Rc::new(slint::Timer::default());
    let t2 = timer.clone();
    timer.start(slint::TimerMode::Repeated, Duration::from_millis(500), move || {
        tries.set(tries.get() + 1);
        let done = win.upgrade().is_some_and(|w| {
            w.window().request_redraw();
            tries.get() >= 3 && save(w.window(), &path)
        });
        if done || tries.get() > 20 {
            t2.stop();
            let _ = slint::quit_event_loop();
        }
    });
    std::mem::forget(timer);
}

fn main() {
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(args.next().unwrap_or_else(|| ".".into()));
    let dark = args.next().as_deref() == Some("dark");
    let which = args.next().unwrap_or_else(|| "setup".into());
    std::fs::create_dir_all(&out).unwrap();
    if which == "review" {
        return review(&out, dark);
    }

    let setup = ExportSetupWindow::new().unwrap();
    setup.set_dark(dark);
    setup.set_collection_name("Autumn walk".into());
    setup.set_scopes(ModelRc::new(VecModel::from(vec![
        ScopeOption { label: "Whole collection".into(), count: 42 },
        ScopeOption { label: "Selected photos".into(), count: 5 },
    ])));
    setup.set_scope_index(1);
    setup.set_dest_dir("/home/user/Pictures/Exports".into());
    setup.set_filename_preview("IMG_2074.HEIC → IMG_2074.jpg".into());
    setup.set_naming_help("{name} original filename · {collection} collection name · {index} position · {date} capture date".into());
    setup.set_ai_available(true);
    setup.set_backend_index(3);
    setup.set_scale_index(1);
    setup.set_denoise(80.0);
    setup.set_backend_note("Kandinsky: generative; creativity 3 and guard 6 px by default. 1× still runs the model.".into());
    setup.set_notices(ModelRc::new(VecModel::from(vec![
        Notice { level: 1, text: SharedString::from("1 of 5 photos will be left out — 1 file missing: IMG_2071.HEIC.") },
        Notice { level: 0, text: SharedString::from("Enhancement runs after Export & Next — editing previews never run a model.") },
    ])));
    setup.set_can_submit(true);
    setup.set_primary_label("Review 4 photos".into());
    setup.window().set_size(slint::LogicalSize::new(620.0, 900.0));
    setup.show().unwrap();

    snapshot_then_quit(setup.as_weak(), out.join(if dark { "setup-dark.png" } else { "setup.png" }));
    slint::run_event_loop().unwrap();
}

/// A synthetic landscape: sky gradient, hills, a sun.
fn sample(w: u32, h: u32) -> slint::Image {
    let mut buf = slint::SharedPixelBuffer::<slint::Rgb8Pixel>::new(w, h);
    let (fw, fh) = (w as f32, h as f32);
    for (i, px) in buf.make_mut_slice().iter_mut().enumerate() {
        let (x, y) = ((i as u32 % w) as f32 / fw, (i as u32 / w) as f32 / fh);
        let hill = 0.62 + 0.08 * (x * 9.0).sin() + 0.04 * (x * 23.0).cos();
        let sun = ((x - 0.7).powi(2) + (y - 0.25).powi(2)).sqrt() < 0.06;
        let (r, g, b) = if sun {
            (255.0, 236.0, 180.0)
        } else if y > hill {
            (60.0 + 80.0 * x, 110.0 - 40.0 * (y - hill), 50.0)
        } else {
            (120.0 + 100.0 * y, 160.0 + 60.0 * y, 230.0)
        };
        *px = slint::Rgb8Pixel { r: r as u8, g: g as u8, b: b as u8 };
    }
    slint::Image::from_rgb8(buf)
}

fn review(out: &std::path::Path, dark: bool) {
    let win = ExportReviewWindow::new().unwrap();
    win.set_dark(dark);
    win.set_collection_name("Autumn walk".into());
    win.set_position_label("07 / 42".into());
    win.set_filename("IMG_2074.HEIC".into());
    win.set_queue_label("4 saved · 1 running · 1 queued".into());
    win.set_photo_status("".into());
    let img = sample(1200, 800);
    win.set_preview(img.clone());
    let thumb = sample(120, 80);
    let film: Vec<FilmItem> = (0..14)
        .map(|i| FilmItem {
            index: i,
            image: thumb.clone(),
            loaded: true,
            state: [3, 3, 3, 3, 2, 1, 7, 0, 0, 5, 0, 4, 0, 0][i as usize],
            current: i == 6,
        })
        .collect();
    win.set_film(ModelRc::new(VecModel::from(film)));
    win.set_current_index(6);
    win.set_remaining_count(35);
    win.set_ai_available(true);
    win.set_denoise(80.0);
    win.set_backend_index(3);
    win.set_scale_index(1);
    win.set_sr_strength(100.0);
    win.set_creativity(3.0);
    win.set_kandinsky_guard(6.0);
    win.set_angle(-1.8);
    win.set_aspect_index(3);
    win.set_brightness(12.0);
    win.set_auto_amount(70.0);
    win.set_backend_note("Kandinsky: generative; 1× still runs the model.".into());
    win.set_output_label("6048 × 8064 px · JPEG 95".into());
    win.set_can_back(true);
    win.set_primary_label("Export & Next →".into());

    // Lay the frame out the way review.rs does for this window size.
    let (aw, ah) = (926.0f32, 644.0f32);
    let sc = ((aw - 32.0) / 1200.0).min((ah - 32.0) / 800.0);
    let (fw, fh) = (1200.0 * sc, 800.0 * sc);
    let (fx, fy) = ((aw - fw) / 2.0, (ah - fh) / 2.0);
    win.set_frame_x(fx); win.set_img_x(fx);
    win.set_frame_y(fy); win.set_img_y(fy);
    win.set_frame_w(fw); win.set_img_w(fw);
    win.set_frame_h(fh); win.set_img_h(fh);
    win.set_crop_l(0.1);
    win.set_crop_t(0.05);
    win.set_crop_r(0.9);
    win.set_crop_b(0.95);
    win.window().set_size(slint::LogicalSize::new(1400.0, 900.0));
    win.show().unwrap();
    snapshot_then_quit(win.as_weak(), out.join(if dark { "review-dark.png" } else { "review.png" }));
    slint::run_event_loop().unwrap();
}
