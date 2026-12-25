//! Ordinary export of one job: everything Maple does without Python.
//!
//! 1. **Resolve** the source the job recorded and recheck its BLAKE3 against
//!    the hash taken at snapshot time — a file replaced since then is not
//!    the photo the user framed. Paired files use the display file; a
//!    raw-only source is refused rather than silently swapped for its
//!    embedded preview. Bytes come through an injected reader so a remote
//!    original stays in memory (the relay contract).
//! 2. **Decode** with orientation applied once (`maple_import`), keeping the
//!    source's ICC profile so colour stays managed end to end: pixels are
//!    not converted, the profile travels with them.
//! 3. **Render** geometry, adjustments and size ([`crate::render`]).
//! 4. **Encode** in the chosen format and quality, with the metadata policy:
//!    EXIF is rebuilt (orientation reset to 1, pixel dimensions updated, GPS
//!    removed on request, maker notes and thumbnails dropped) or omitted.
//! 5. **Publish** through a scratch file in the destination folder, linked
//!    into place so an existing file is never overwritten, and cleaned up on
//!    any failure.
//!
//! The source file and the library are only ever read.

use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};

use image::{DynamicImage, ImageEncoder, Rgba32FImage};

use crate::render::render_export;
use crate::session::{Job, SourceRef};
use crate::settings::{Edits, MetadataPolicy, OutputFormat};

/// What the decoder found, besides pixels.
pub struct Loaded {
    /// Oriented, full resolution, RGBA float.
    pub image: Rgba32FImage,
    pub icc: Option<Vec<u8>>,
    pub exif: Option<exif::Exif>,
    pub has_alpha: bool,
    /// More than 8 bits per channel in the source.
    pub high_bit: bool,
}

pub type Reader<'a> = &'a dyn Fn(&SourceRef) -> Result<Vec<u8>, String>;

/// Read from disk (local rows only).
pub fn read_local(src: &SourceRef) -> Result<Vec<u8>, String> {
    if src.remote {
        return Err("this photo is held on another device and no relay is connected".into());
    }
    std::fs::read(&src.path).map_err(|e| format!("cannot read {}: {e}", src.path.display()))
}

pub fn hex(h: &[u8; 32]) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}

/// Steps 1–2.
pub fn load(src: &SourceRef, read: Reader) -> Result<Loaded, String> {
    if maple_import::is_raw_format(&src.path) {
        return Err(format!(
            "{} is a RAW file; Maple cannot render RAW originals for export (it will not substitute the embedded preview)",
            src.filename
        ));
    }
    let bytes = read(src)?;
    if !src.hash.is_empty() {
        let now = hex(&maple_import::hash_bytes(&bytes));
        if now != src.hash {
            return Err(format!("{} changed since it was queued (hash mismatch) — re-open it to export the current file", src.filename));
        }
    }
    let decoded = maple_import::decode_image_bytes(&bytes).map_err(|e| format!("cannot decode {}: {e}", src.filename))?;
    let has_alpha = decoded.color().has_alpha();
    let high_bit = decoded.color().bytes_per_pixel() / decoded.color().channel_count() > 1;
    let icc = image::ImageReader::new(Cursor::new(&bytes))
        .with_guessed_format()
        .ok()
        .and_then(|r| r.into_decoder().ok())
        .and_then(|mut d| image::ImageDecoder::icc_profile(&mut d).ok().flatten());
    let exif = exif::Reader::new().read_from_container(&mut Cursor::new(&bytes)).ok();
    Ok(Loaded { image: decoded.into_rgba32f(), icc, exif, has_alpha, high_bit })
}

/// Step 3.
pub fn render(loaded: &Loaded, edits: &Edits) -> Result<Rgba32FImage, String> {
    render_export(&loaded.image, edits)
}

// ── EXIF ──────────────────────────────────────────────────────────

/// Rebuild an EXIF block for the output, or `None` when the policy drops it
/// or the source had none.
pub fn rebuild_exif(src: Option<&exif::Exif>, policy: &MetadataPolicy, w: u32, h: u32) -> Option<Vec<u8>> {
    use exif::{Field, In, Tag, Value};
    if !policy.keep_exif {
        return None;
    }
    let src = src?;
    let skip = |f: &Field| {
        f.ifd_num != In::PRIMARY
            || matches!(f.value, Value::Unknown(..))
            || matches!(
                f.tag,
                Tag::Orientation
                    | Tag::PixelXDimension
                    | Tag::PixelYDimension
                    | Tag::ImageWidth
                    | Tag::ImageLength
                    | Tag::MakerNote
                    | Tag::XResolution
                    | Tag::YResolution
                    | Tag::ResolutionUnit
                    | Tag::Compression
                    | Tag::PhotometricInterpretation
                    | Tag::SamplesPerPixel
                    | Tag::BitsPerSample
                    | Tag::PlanarConfiguration
                    | Tag::RowsPerStrip
                    | Tag::StripOffsets
                    | Tag::StripByteCounts
                    | Tag::JPEGInterchangeFormat
                    | Tag::JPEGInterchangeFormatLength
                    | Tag::YCbCrPositioning
                    | Tag::YCbCrSubSampling
            )
            || (policy.strip_gps && f.tag.context() == exif::Context::Gps)
            // Interop and other unusual contexts round-trip poorly.
            || !matches!(f.tag.context(), exif::Context::Tiff | exif::Context::Exif | exif::Context::Gps)
    };
    let kept: Vec<&Field> = src.fields().filter(|f| !skip(f)).collect();
    let fixed = [
        Field { tag: Tag::Orientation, ifd_num: In::PRIMARY, value: Value::Short(vec![1]) },
        Field { tag: Tag::PixelXDimension, ifd_num: In::PRIMARY, value: Value::Long(vec![w]) },
        Field { tag: Tag::PixelYDimension, ifd_num: In::PRIMARY, value: Value::Long(vec![h]) },
    ];
    let write = |fields: &[&Field]| -> Option<Vec<u8>> {
        let mut wtr = exif::experimental::Writer::new();
        for f in fields {
            wtr.push_field(f);
        }
        for f in &fixed {
            wtr.push_field(f);
        }
        let mut buf = Cursor::new(Vec::new());
        wtr.write(&mut buf, src.little_endian()).ok()?;
        Some(buf.into_inner())
    };
    write(&kept).or_else(|| {
        // Something in the source does not round-trip: keep the essentials.
        let essential: Vec<&Field> = kept
            .iter()
            .copied()
            .filter(|f| {
                matches!(
                    f.tag,
                    Tag::Make | Tag::Model | Tag::DateTime | Tag::DateTimeOriginal | Tag::DateTimeDigitized
                        | Tag::ExposureTime | Tag::FNumber | Tag::PhotographicSensitivity | Tag::FocalLength
                        | Tag::LensModel | Tag::OffsetTime | Tag::OffsetTimeOriginal
                )
            })
            .collect();
        write(&essential)
    })
}

// ── Encoding ──────────────────────────────────────────────────────

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn to_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0).round() as u16
}

/// Step 4: the encoded file.
pub fn encode(img: &Rgba32FImage, format: OutputFormat, quality: u8, has_alpha: bool, high_bit: bool, icc: Option<&[u8]>, exif: Option<Vec<u8>>) -> Result<Vec<u8>, String> {
    let (w, h) = img.dimensions();
    let raw = img.as_raw();
    let mut out = Vec::new();
    let err = |e: image::ImageError| e.to_string();
    let rgb8 = |flatten: bool| -> Vec<u8> {
        raw.chunks_exact(4)
            .flat_map(|p| {
                let a = if flatten { p[3] } else { 1.0 };
                // JPEG has no alpha: composite over white.
                [0, 1, 2].map(|c| to_u8(p[c] * a + (1.0 - a)))
            })
            .collect()
    };
    match format {
        OutputFormat::Jpeg => {
            let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality.clamp(1, 100));
            if let Some(icc) = icc {
                let _ = enc.set_icc_profile(icc.to_vec());
            }
            if let Some(exif) = exif {
                let _ = enc.set_exif_metadata(exif);
            }
            enc.write_image(&rgb8(has_alpha), w, h, image::ExtendedColorType::Rgb8).map_err(err)?;
        }
        OutputFormat::Png => {
            let mut enc = image::codecs::png::PngEncoder::new(&mut out);
            if let Some(icc) = icc {
                let _ = enc.set_icc_profile(icc.to_vec());
            }
            if let Some(exif) = exif {
                let _ = enc.set_exif_metadata(exif);
            }
            let ch = if has_alpha { 4 } else { 3 };
            if high_bit {
                let px: Vec<u8> = raw
                    .chunks_exact(4)
                    .flat_map(|p| p[..ch].iter().map(|&v| to_u16(v)).collect::<Vec<_>>())
                    .flat_map(|v| v.to_be_bytes())
                    .collect();
                let ct = if has_alpha { image::ExtendedColorType::Rgba16 } else { image::ExtendedColorType::Rgb16 };
                // PngEncoder takes native-endian u16 bytes.
                let px: Vec<u8> = px.chunks_exact(2).flat_map(|b| u16::from_be_bytes([b[0], b[1]]).to_ne_bytes()).collect();
                enc.write_image(&px, w, h, ct).map_err(err)?;
            } else {
                let px: Vec<u8> = raw.chunks_exact(4).flat_map(|p| p[..ch].iter().map(|&v| to_u8(v)).collect::<Vec<_>>()).collect();
                let ct = if has_alpha { image::ExtendedColorType::Rgba8 } else { image::ExtendedColorType::Rgb8 };
                enc.write_image(&px, w, h, ct).map_err(err)?;
            }
        }
        OutputFormat::Tiff16 => {
            let mut cur = Cursor::new(Vec::new());
            let mut enc = image::codecs::tiff::TiffEncoder::new(&mut cur);
            if let Some(icc) = icc {
                let _ = enc.set_icc_profile(icc.to_vec());
            }
            // image's TIFF encoder cannot write EXIF; the policy is honoured
            // by omission (GPS can never leak), documented in the guide.
            let ch = if has_alpha { 4 } else { 3 };
            let px: Vec<u8> = raw
                .chunks_exact(4)
                .flat_map(|p| p[..ch].iter().map(|&v| to_u16(v)).collect::<Vec<_>>())
                .flat_map(|v| v.to_ne_bytes())
                .collect();
            let ct = if has_alpha { image::ExtendedColorType::Rgba16 } else { image::ExtendedColorType::Rgb16 };
            enc.write_image(&px, w, h, ct).map_err(err)?;
            out = cur.into_inner();
        }
        OutputFormat::Webp => {
            let q = quality.clamp(1, 100) as f32;
            let encoded = if has_alpha {
                let px: Vec<u8> = raw.iter().map(|&v| to_u8(v)).collect();
                webp::Encoder::from_rgba(&px, w, h).encode(q)
            } else {
                webp::Encoder::from_rgb(&rgb8(false), w, h).encode(q)
            };
            out = webp_with_metadata(&encoded, w, h, has_alpha, icc, exif.as_deref())?;
        }
    }
    Ok(out)
}

/// Wrap libwebp's output in an extended (VP8X) container carrying ICC and
/// EXIF chunks. With neither, the simple file is returned unchanged.
pub fn webp_with_metadata(file: &[u8], w: u32, h: u32, alpha: bool, icc: Option<&[u8]>, exif: Option<&[u8]>) -> Result<Vec<u8>, String> {
    if icc.is_none() && exif.is_none() {
        return Ok(file.to_vec());
    }
    if file.len() < 12 || &file[0..4] != b"RIFF" || &file[8..12] != b"WEBP" {
        return Err("libwebp produced an unexpected container".into());
    }
    // Image chunks, minus any VP8X libwebp may already have written.
    let mut body = Vec::new();
    let mut pos = 12;
    while pos + 8 <= file.len() {
        let id = &file[pos..pos + 4];
        let len = u32::from_le_bytes(file[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let end = (pos + 8 + len + (len & 1)).min(file.len());
        if id != b"VP8X" && id != b"ICCP" && id != b"EXIF" {
            body.extend_from_slice(&file[pos..end]);
        }
        pos = end;
    }
    let chunk = |id: &[u8], data: &[u8]| {
        let mut c = Vec::with_capacity(data.len() + 9);
        c.extend_from_slice(id);
        c.extend_from_slice(&(data.len() as u32).to_le_bytes());
        c.extend_from_slice(data);
        if data.len() % 2 == 1 {
            c.push(0);
        }
        c
    };
    let mut flags = 0u8;
    if icc.is_some() {
        flags |= 0x20;
    }
    if alpha {
        flags |= 0x10;
    }
    if exif.is_some() {
        flags |= 0x08;
    }
    let mut vp8x = vec![flags, 0, 0, 0];
    vp8x.extend_from_slice(&(w - 1).to_le_bytes()[..3]);
    vp8x.extend_from_slice(&(h - 1).to_le_bytes()[..3]);
    let mut payload = b"WEBP".to_vec();
    payload.extend(chunk(b"VP8X", &vp8x));
    if let Some(icc) = icc {
        payload.extend(chunk(b"ICCP", icc));
    }
    payload.extend(body);
    if let Some(exif) = exif {
        payload.extend(chunk(b"EXIF", exif));
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend(payload);
    Ok(out)
}

// ── Publishing ────────────────────────────────────────────────────

/// Step 5: write `bytes` to `dest` without ever replacing an existing file.
///
/// The scratch file lives beside the destination (same filesystem, so the
/// final step is a link, not a copy) under a dot-name the library scanner
/// and most browsers ignore. Publication is a hard link, which fails rather
/// than overwrite; filesystems without hard links (FAT/exFAT) fall back to a
/// rename guarded by an existence check.
pub fn publish(bytes: &[u8], dest: &Path, tag: &str) -> Result<(), String> {
    let dir = dest.parent().ok_or("destination has no folder")?;
    let name = dest.file_name().ok_or("destination has no name")?.to_string_lossy();
    let tmp: PathBuf = dir.join(format!(".{name}.{tag}.maple-tmp"));
    let result = (|| -> Result<(), String> {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| format!("cannot write in {}: {e}", dir.display()))?;
        f.write_all(bytes).map_err(|e| format!("write failed: {e}"))?;
        f.sync_all().map_err(|e| format!("write failed: {e}"))?;
        drop(f);
        match std::fs::hard_link(&tmp, dest) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                Err(format!("{} already exists — it was not overwritten", dest.display()))
            }
            Err(_) => {
                if dest.exists() {
                    return Err(format!("{} already exists — it was not overwritten", dest.display()));
                }
                std::fs::rename(&tmp, dest).map_err(|e| format!("cannot publish {}: {e}", dest.display()))
            }
        }
    })();
    let _ = std::fs::remove_file(&tmp);
    result
}

/// Remove scratch files a crash left behind in `dir`.
pub fn clean_scratch(dir: &Path) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if n.starts_with('.') && n.ends_with(".maple-tmp") {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
}

/// Encode a rendered image under the job's output settings and publish it.
pub fn save(job: &Job, img: &Rgba32FImage, loaded: &Loaded) -> Result<(), String> {
    let (w, h) = img.dimensions();
    let exif = rebuild_exif(loaded.exif.as_ref(), &job.output.metadata, w, h);
    let bytes = encode(img, job.output.format, job.output.quality, loaded.has_alpha, loaded.high_bit, loaded.icc.as_deref(), exif)?;
    publish(&bytes, &job.destination, &job.id.to_string())
}

/// The whole ordinary export of one job.
pub fn run_plain(job: &Job, read: Reader, progress: &mut dyn FnMut(&str)) -> Result<(), String> {
    progress("reading");
    let loaded = load(&job.source, read)?;
    progress("rendering");
    let img = render(&loaded, &job.edits)?;
    progress("saving");
    save(job, &img, &loaded)
}

/// `DynamicImage` → RGBA float, for callers holding a decoded image.
pub fn to_rgba32f(img: DynamicImage) -> Rgba32FImage {
    img.into_rgba32f()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{JobId, JobState};
    use crate::settings::{CropRect, OutputSettings};
    use image::{GenericImageView, Rgb, RgbImage};

    /// A labelled asymmetric card: red top-left, green top-right, blue
    /// bottom-left, white bottom-right, grey elsewhere.
    fn card(w: u32, h: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let (l, t) = (x < w / 4, y < h / 4);
            let (r, b) = (x >= w * 3 / 4, y >= h * 3 / 4);
            match (l, t, r, b) {
                (true, true, _, _) => Rgb([255, 0, 0]),
                (_, true, true, _) => Rgb([0, 255, 0]),
                (true, _, _, true) => Rgb([0, 0, 255]),
                (_, _, true, true) => Rgb([255, 255, 255]),
                _ => Rgb([128, 128, 128]),
            }
        })
    }

    /// A JPEG with EXIF orientation `o` and a GPS tag, written to `dir`.
    fn jpeg_with_exif(dir: &Path, name: &str, img: &RgbImage, o: u16) -> (PathBuf, String) {
        use exif::{Field, In, Tag, Value};
        let fields = [
            Field { tag: Tag::Orientation, ifd_num: In::PRIMARY, value: Value::Short(vec![o]) },
            Field { tag: Tag::Make, ifd_num: In::PRIMARY, value: Value::Ascii(vec![b"MapleCam".to_vec()]) },
            Field { tag: Tag::GPSLatitudeRef, ifd_num: In::PRIMARY, value: Value::Ascii(vec![b"N".to_vec()]) },
        ];
        let mut w = exif::experimental::Writer::new();
        for f in &fields {
            w.push_field(f);
        }
        let mut blob = Cursor::new(Vec::new());
        w.write(&mut blob, false).unwrap();
        let mut bytes = Vec::new();
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 100);
        enc.set_exif_metadata(blob.into_inner()).unwrap();
        enc.write_image(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgb8).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, &bytes).unwrap();
        (p, hex(&maple_import::hash_bytes(&bytes)))
    }

    fn job_for(path: &Path, hash: &str, dest: PathBuf, format: OutputFormat) -> Job {
        Job {
            id: JobId(1),
            session_id: "s".into(),
            index: 0,
            source: SourceRef {
                image_id: 1,
                hash: hash.into(),
                path: path.to_path_buf(),
                raw_path: None,
                filename: path.file_name().unwrap().to_string_lossy().into_owned(),
                remote: false,
                origin_device: None,
                taken_at: None,
                width: None,
                height: None,
                orientation: 1,
            },
            edits: Edits::default(),
            output: OutputSettings { dir: dest.parent().unwrap().to_path_buf(), format, quality: 95, ..Default::default() },
            destination: dest,
            state: JobState::Running,
            stage: None,
            error: None,
            attempts: 1,
        }
    }

    fn colour_at(img: &DynamicImage, fx: f64, fy: f64) -> [u8; 3] {
        let p = img.get_pixel((fx * img.width() as f64) as u32, (fy * img.height() as f64) as u32).0;
        [p[0], p[1], p[2]]
    }

    fn near(a: [u8; 3], b: [u8; 3]) -> bool {
        a.iter().zip(b).all(|(x, y)| (*x as i32 - y as i32).abs() < 40)
    }

    #[test]
    fn every_format_exports_without_python_and_leaves_the_source_alone() {
        let d = tempfile::tempdir().unwrap();
        let (src, hash) = jpeg_with_exif(d.path(), "IMG.jpg", &card(120, 80), 1);
        let before = std::fs::read(&src).unwrap();
        for fmt in OutputFormat::ALL {
            let dest = d.path().join(format!("out.{}", fmt.extension()));
            let job = job_for(&src, &hash, dest.clone(), fmt);
            run_plain(&job, &read_local, &mut |_| {}).unwrap();
            let out = image::open(&dest).unwrap();
            assert_eq!(out.dimensions(), (120, 80), "{fmt:?}");
            assert!(near(colour_at(&out, 0.05, 0.05), [255, 0, 0]), "{fmt:?}");
            assert!(near(colour_at(&out, 0.95, 0.95), [255, 255, 255]), "{fmt:?}");
            if fmt == OutputFormat::Tiff16 {
                assert_eq!(out.color(), image::ColorType::Rgb16);
            }
        }
        assert_eq!(std::fs::read(&src).unwrap(), before, "source untouched");
        // No scratch files left.
        assert!(std::fs::read_dir(d.path()).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().ends_with(".maple-tmp")));
    }

    #[test]
    fn exif_orientation_is_baked_once_and_reset() {
        let d = tempfile::tempdir().unwrap();
        // Stored landscape, orientation 6 (display rotated 90° cw).
        let (src, hash) = jpeg_with_exif(d.path(), "rot.jpg", &card(120, 80), 6);
        let dest = d.path().join("rot-out.jpg");
        run_plain(&job_for(&src, &hash, dest.clone(), OutputFormat::Jpeg), &read_local, &mut |_| {}).unwrap();
        let out = image::open(&dest).unwrap();
        assert_eq!(out.dimensions(), (80, 120), "portrait after orientation");
        // Displayed top-left is the stored bottom-left (blue).
        assert!(near(colour_at(&out, 0.05, 0.05), [0, 0, 255]));
        let ex = exif::Reader::new().read_from_container(&mut Cursor::new(std::fs::read(&dest).unwrap())).unwrap();
        let o = ex.get_field(exif::Tag::Orientation, exif::In::PRIMARY).unwrap();
        assert_eq!(o.value.get_uint(0), Some(1));
        let pw = ex.get_field(exif::Tag::PixelXDimension, exif::In::PRIMARY).unwrap();
        assert_eq!(pw.value.get_uint(0), Some(80));
    }

    #[test]
    fn gps_is_removed_by_default_and_kept_on_request() {
        let d = tempfile::tempdir().unwrap();
        let (src, hash) = jpeg_with_exif(d.path(), "gps.jpg", &card(40, 30), 1);
        let has_gps = |p: &Path| {
            let ex = exif::Reader::new().read_from_container(&mut Cursor::new(std::fs::read(p).unwrap())).unwrap();
            (ex.get_field(exif::Tag::GPSLatitudeRef, exif::In::PRIMARY).is_some(), ex.get_field(exif::Tag::Make, exif::In::PRIMARY).is_some())
        };
        let a = d.path().join("a.jpg");
        run_plain(&job_for(&src, &hash, a.clone(), OutputFormat::Jpeg), &read_local, &mut |_| {}).unwrap();
        assert_eq!(has_gps(&a), (false, true));
        let b = d.path().join("b.jpg");
        let mut job = job_for(&src, &hash, b.clone(), OutputFormat::Jpeg);
        job.output.metadata.strip_gps = false;
        run_plain(&job, &read_local, &mut |_| {}).unwrap();
        assert_eq!(has_gps(&b), (true, true));
        let c = d.path().join("c.webp");
        let mut job = job_for(&src, &hash, c.clone(), OutputFormat::Webp);
        job.output.metadata.keep_exif = false;
        run_plain(&job, &read_local, &mut |_| {}).unwrap();
        assert!(exif::Reader::new().read_from_container(&mut Cursor::new(std::fs::read(&c).unwrap())).is_err());
    }

    #[test]
    fn webp_carries_exif_in_an_extended_container() {
        let d = tempfile::tempdir().unwrap();
        let (src, hash) = jpeg_with_exif(d.path(), "w.jpg", &card(40, 30), 1);
        let dest = d.path().join("w.webp");
        run_plain(&job_for(&src, &hash, dest.clone(), OutputFormat::Webp), &read_local, &mut |_| {}).unwrap();
        let bytes = std::fs::read(&dest).unwrap();
        assert_eq!(&bytes[12..16], b"VP8X");
        let ex = exif::Reader::new().read_from_container(&mut Cursor::new(bytes)).unwrap();
        assert!(ex.get_field(exif::Tag::Make, exif::In::PRIMARY).is_some());
        assert!(image::open(&dest).is_ok());
    }

    #[test]
    fn the_colour_profile_travels_with_the_pixels() {
        let d = tempfile::tempdir().unwrap();
        // A tagged PNG source (profile bytes are opaque to the pipeline).
        let icc: Vec<u8> = (0..200u8).collect();
        let mut bytes = Vec::new();
        let mut enc = image::codecs::png::PngEncoder::new(&mut bytes);
        enc.set_icc_profile(icc.clone()).unwrap();
        enc.write_image(card(16, 16).as_raw(), 16, 16, image::ExtendedColorType::Rgb8).unwrap();
        let p = d.path().join("p3.png");
        std::fs::write(&p, &bytes).unwrap();
        let hash = hex(&maple_import::hash_bytes(&bytes));
        for fmt in OutputFormat::ALL {
            let dest = d.path().join(format!("icc.{}", fmt.extension()));
            run_plain(&job_for(&p, &hash, dest.clone(), fmt), &read_local, &mut |_| {}).unwrap();
            let mut dec = image::ImageReader::open(&dest).unwrap().with_guessed_format().unwrap().into_decoder().unwrap();
            let got = image::ImageDecoder::icc_profile(&mut dec).unwrap();
            if fmt == OutputFormat::Tiff16 {
                // image's TIFF *reader* does not surface the tag it writes
                // (PIL reads it fine); look for the profile in the file.
                let file = std::fs::read(&dest).unwrap();
                assert!(file.windows(icc.len()).any(|w| w == &icc[..]), "{fmt:?}");
            } else {
                assert_eq!(got.as_deref(), Some(&icc[..]), "{fmt:?}");
            }
        }
    }

    #[test]
    fn a_changed_source_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let (src, _) = jpeg_with_exif(d.path(), "c.jpg", &card(20, 20), 1);
        let job = job_for(&src, &"0".repeat(64), d.path().join("x.jpg"), OutputFormat::Jpeg);
        let e = run_plain(&job, &read_local, &mut |_| {}).unwrap_err();
        assert!(e.contains("changed"), "{e}");
        assert!(!d.path().join("x.jpg").exists());
    }

    #[test]
    fn raw_only_sources_are_reported() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("DSCF0001.RAF");
        std::fs::write(&p, b"not really").unwrap();
        let e = run_plain(&job_for(&p, "", d.path().join("x.jpg"), OutputFormat::Jpeg), &read_local, &mut |_| {}).unwrap_err();
        assert!(e.contains("RAW"), "{e}");
    }

    #[test]
    fn an_existing_file_is_never_overwritten() {
        let d = tempfile::tempdir().unwrap();
        let (src, hash) = jpeg_with_exif(d.path(), "s.jpg", &card(20, 20), 1);
        let dest = d.path().join("taken.jpg");
        std::fs::write(&dest, b"precious").unwrap();
        let e = run_plain(&job_for(&src, &hash, dest.clone(), OutputFormat::Jpeg), &read_local, &mut |_| {}).unwrap_err();
        assert!(e.contains("not overwritten"));
        assert_eq!(std::fs::read(&dest).unwrap(), b"precious");
    }

    #[test]
    fn transparency_survives_png_and_flattens_in_jpeg() {
        let d = tempfile::tempdir().unwrap();
        let img = image::RgbaImage::from_fn(20, 10, |x, _| image::Rgba([0, 0, 0, if x < 10 { 0 } else { 255 }]));
        let p = d.path().join("a.png");
        img.save(&p).unwrap();
        let hash = hex(&maple_import::hash_bytes(&std::fs::read(&p).unwrap()));
        let png = d.path().join("a-out.png");
        run_plain(&job_for(&p, &hash, png.clone(), OutputFormat::Png), &read_local, &mut |_| {}).unwrap();
        let out = image::open(&png).unwrap();
        assert!(out.color().has_alpha());
        assert_eq!(out.get_pixel(2, 5).0[3], 0);
        let jpg = d.path().join("a-out.jpg");
        run_plain(&job_for(&p, &hash, jpg.clone(), OutputFormat::Jpeg), &read_local, &mut |_| {}).unwrap();
        let out = image::open(&jpg).unwrap();
        assert!(out.get_pixel(2, 5).0[0] > 240, "transparent → white");
    }

    #[test]
    fn a_rotated_crop_has_no_empty_corners_at_full_resolution() {
        let d = tempfile::tempdir().unwrap();
        let (src, hash) = jpeg_with_exif(d.path(), "g.jpg", &RgbImage::from_pixel(400, 300, Rgb([200, 120, 40])), 1);
        for angle in [5.0, -5.0] {
            let dest = d.path().join(format!("g{angle}.png"));
            let mut job = job_for(&src, &hash, dest.clone(), OutputFormat::Png);
            job.edits.geometry.angle_deg = angle;
            job.edits.geometry.crop = CropRect { left: 0.1, top: 0.0, right: 0.7, bottom: 0.8 };
            run_plain(&job, &read_local, &mut |_| {}).unwrap();
            let out = image::open(&dest).unwrap().to_rgb8();
            for (x, y) in [(0, 0), (out.width() - 1, 0), (0, out.height() - 1), (out.width() - 1, out.height() - 1)] {
                let p = out.get_pixel(x, y).0;
                assert!(near(p, [200, 120, 40]), "{angle}: corner {x},{y} = {p:?}");
            }
        }
    }
}
