//! Editing previews for the review window, rendered on one worker thread.
//!
//! The UI posts a [`Request`] for every change (navigation, a slider, a
//! crop drag, a resize). Requests **coalesce**: the worker drains its queue
//! down to the newest before doing anything, so a drag that produces events
//! faster than frames can be drawn costs one render per frame, not one per
//! event. Every result carries the request's sequence number and photo
//! index; the review window drops a result unless it is the newest it has
//! asked for *and* still describes the photo on screen — that is what keeps
//! filename, preview and controls describing the same draft during rapid
//! navigation over a slow decoder.
//!
//! Decodes are cached per photo (current, previous and one preloaded ahead),
//! so moving back and forth or tweaking a slider never decodes again. The
//! cache holds the oriented full decode (for 100 %) and a ≤2048 px copy
//! (for Fit). No model ever runs here.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, OnceLock};

use image::RgbImage;
use maple_export::adaint::{self, Lut3d};
use maple_export::adjust::Prepared;
use maple_export::render::{prepare, render_view, View};
use maple_export::{Adjustments, Geometry, SourceRef};

/// Long edge of the Fit-mode working copy.
const SMALL_EDGE: u32 = 2048;
/// Decoded photos kept (current, previous, next).
const CACHE: usize = 3;

pub(crate) struct Decoded {
    pub full: RgbImage,
    pub small: RgbImage,
    /// The automatic-tone LUT, predicted from `full` — the whole photo at
    /// full resolution, as the export predicts it — the first time a render
    /// asks for it, then kept with the decode so dragging a slider or the
    /// crop never runs the network again.
    pub lut: OnceLock<Arc<Lut3d>>,
}

impl Decoded {
    pub fn dims(&self) -> (f64, f64) {
        (self.full.width() as f64, self.full.height() as f64)
    }
}

#[derive(Clone)]
pub(crate) struct Request {
    pub seq: u64,
    pub index: usize,
    pub source: SourceRef,
    pub geometry: Geometry,
    /// `None` renders the unadjusted original ("Hold for original").
    pub adjustments: Option<Adjustments>,
    /// Frame region to draw (frame px) and the output size in physical px.
    /// `None` = only decode (the UI computes the view once dims are known).
    pub view: Option<(View, u32, u32, bool)>,
    /// Decode this one after rendering, if nothing newer is waiting.
    pub preload: Option<(usize, SourceRef)>,
}

pub(crate) enum Reply {
    Rendered {
        seq: u64,
        index: usize,
        dims: (f64, f64),
        image: Option<RgbImage>,
    },
    Failed {
        seq: u64,
        index: usize,
        error: String,
    },
}

/// How a source is read. Injected so tests can simulate a slow decoder.
pub(crate) type Loader = Arc<dyn Fn(&SourceRef) -> Result<image::DynamicImage, String> + Send + Sync>;

/// The real loader: disk through `maple_import` (orientation applied once,
/// there), remote originals through the relay into memory only.
pub(crate) fn default_loader() -> Loader {
    Arc::new(|src: &SourceRef| {
        if src.remote {
            let hash = parse_hash(&src.hash).ok_or("bad hash")?;
            let bytes = crate::remote::blobs().original(&hash, false).map_err(|e| e.to_string())?;
            maple_import::decode_image_bytes(&bytes).map_err(|e| e.to_string())
        } else {
            maple_import::decode_image(&src.path).map_err(|e| format!("{}: {e}", src.filename))
        }
    })
}

pub(crate) fn parse_hash(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

pub(crate) struct PreviewService {
    tx: mpsc::Sender<Request>,
}

impl PreviewService {
    /// Start the worker; `deliver` is called on the worker thread with each
    /// reply (the caller forwards it to the event loop).
    pub fn start(loader: Loader, deliver: impl Fn(Reply) + Send + 'static) -> Self {
        let (tx, rx) = mpsc::channel::<Request>();
        std::thread::Builder::new()
            .name("export-preview".into())
            .spawn(move || worker(rx, loader, deliver))
            .expect("spawn preview worker");
        PreviewService { tx }
    }

    pub fn request(&self, req: Request) {
        let _ = self.tx.send(req);
    }
}

fn worker(rx: mpsc::Receiver<Request>, loader: Loader, deliver: impl Fn(Reply)) {
    let mut cache: VecDeque<(PathBuf, usize, Arc<Decoded>)> = VecDeque::new();
    let get = |cache: &mut VecDeque<(PathBuf, usize, Arc<Decoded>)>, index: usize, src: &SourceRef| -> Result<Arc<Decoded>, String> {
        if let Some(pos) = cache.iter().position(|(p, i, _)| *i == index && *p == src.path) {
            let hit = cache.remove(pos).expect("listed");
            let d = hit.2.clone();
            cache.push_back(hit);
            return Ok(d);
        }
        let img = loader(src)?;
        let full = img.to_rgb8();
        let small = if full.width().max(full.height()) > SMALL_EDGE {
            let k = SMALL_EDGE as f64 / full.width().max(full.height()) as f64;
            image::imageops::resize(
                &full,
                ((full.width() as f64 * k).round() as u32).max(1),
                ((full.height() as f64 * k).round() as u32).max(1),
                image::imageops::FilterType::Triangle,
            )
        } else {
            full.clone()
        };
        let d = Arc::new(Decoded { full, small, lut: OnceLock::new() });
        cache.push_back((src.path.clone(), index, d.clone()));
        while cache.len() > CACHE {
            cache.pop_front();
        }
        Ok(d)
    };

    let render = |cache: &mut VecDeque<(PathBuf, usize, Arc<Decoded>)>, req: &Request| match get(cache, req.index, &req.source) {
        Err(error) => deliver(Reply::Failed { seq: req.seq, index: req.index, error }),
        Ok(d) => {
            let (ow, oh) = d.dims();
            let image = req.view.map(|(view, w, h, full)| {
                let src = if full { &d.full } else { &d.small };
                // Without the model (not fetched yet) the preview draws
                // without Auto rather than not at all; an export refuses.
                let prep = req.adjustments.map(|a| {
                    prepare(&a, || adaint::installed().map(|m| d.lut.get_or_init(|| m.lut_for_rgb8(&d.full)).clone()))
                        .unwrap_or_else(|_| Prepared::new(&a))
                });
                render_view(src, ow, oh, &req.geometry, view, w.max(1), h.max(1), prep.as_ref(), [24, 22, 20])
            });
            deliver(Reply::Rendered { seq: req.seq, index: req.index, dims: (ow, oh), image });
        }
    };

    let mut pending: Option<Request> = None;
    loop {
        let mut req = match pending.take() {
            Some(r) => r,
            None => match rx.recv() {
                Ok(r) => r,
                Err(_) => return,
            },
        };
        // Coalesce: only the newest request matters.
        while let Ok(newer) = rx.try_recv() {
            req = newer;
        }
        render(&mut cache, &req);
        // Preload the next photo while the user looks at this one — unless
        // they have already moved on, in which case that comes first.
        if let Some((idx, src)) = &req.preload {
            match rx.try_recv() {
                Ok(newer) => pending = Some(newer),
                Err(_) => {
                    let _ = get(&mut cache, *idx, src);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::time::Duration;

    fn src(i: usize) -> SourceRef {
        SourceRef {
            image_id: i as i64,
            hash: String::new(),
            path: PathBuf::from(format!("/p/{i}.jpg")),
            raw_path: None,
            filename: format!("{i}.jpg"),
            remote: false,
            origin_device: None,
            taken_at: None,
            width: None,
            height: None,
            orientation: 1,
        }
    }

    fn req(seq: u64, index: usize) -> Request {
        Request {
            seq,
            index,
            source: src(index),
            geometry: Geometry::default(),
            adjustments: Some(Adjustments::default()),
            view: Some((View { x0: 0.0, y0: 0.0, x1: 40.0, y1: 30.0 }, 40, 30, false)),
            preload: None,
        }
    }

    #[test]
    fn rapid_requests_over_a_slow_decoder_coalesce_to_the_newest() {
        let decodes = Arc::new(Mutex::new(Vec::new()));
        let d2 = decodes.clone();
        let loader: Loader = Arc::new(move |s: &SourceRef| {
            d2.lock().unwrap().push(s.image_id);
            std::thread::sleep(Duration::from_millis(80));
            Ok(image::DynamicImage::new_rgb8(40, 30))
        });
        let (tx, rx) = mpsc::channel();
        let svc = PreviewService::start(loader, move |r| {
            let _ = tx.send(r);
        });
        for i in 0..10 {
            svc.request(req(i + 1, i as usize));
        }
        // The first one may already be in flight; after it only the newest.
        let mut last = None;
        while let Ok(r) = rx.recv_timeout(Duration::from_millis(600)) {
            if let Reply::Rendered { seq, index, .. } = r {
                last = Some((seq, index));
            }
        }
        assert_eq!(last, Some((10, 9)));
        assert!(decodes.lock().unwrap().len() <= 3, "{:?}", decodes.lock().unwrap());
    }

    #[test]
    fn a_cached_photo_is_not_decoded_again() {
        let n = Arc::new(Mutex::new(0));
        let n2 = n.clone();
        let loader: Loader = Arc::new(move |_| {
            *n2.lock().unwrap() += 1;
            Ok(image::DynamicImage::new_rgb8(10, 10))
        });
        let (tx, rx) = mpsc::channel();
        let svc = PreviewService::start(loader, move |r| {
            let _ = tx.send(r);
        });
        for s in 1..=3 {
            svc.request(req(s, 0));
            rx.recv_timeout(Duration::from_secs(2)).unwrap();
        }
        assert_eq!(*n.lock().unwrap(), 1);
    }

    #[test]
    fn hashes_parse() {
        let h = "00".repeat(31) + "ff";
        assert_eq!(parse_hash(&h).unwrap()[31], 255);
        assert!(parse_hash("zz").is_none());
    }
}
