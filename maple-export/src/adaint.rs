//! Automatic tone: AdaInt's image-adaptive 3D LUT, run in Rust.
//!
//! AdaInt (Yang et al., CVPR 2022, <https://github.com/imcharlesy/AdaInt>,
//! Apache-2.0) reads a 256×256 copy of a photo and predicts a 33³ colour
//! lookup table plus where along each channel its 33 lattice points sit
//! (non-uniform, which is the paper's contribution: more points where this
//! photo has tones to separate). The weights are the released FiveK-sRGB
//! checkpoint — trained to reproduce expert C's edits of the MIT-Adobe FiveK
//! photos. They are **not shipped**: `scripts/adaint/fetch_model.py`
//! downloads the checkpoint (pinned commit and SHA-256), converts it with
//! the standard library alone and writes [`MODEL_FILE`]; the UI runs it the
//! first time Auto is clicked. The app says where the file lives
//! ([`configure`]); [`installed`] loads it on first use and caches only a
//! success, so a model fetched while Maple is open is picked up at once.
//!
//! The network is small (five strided 3×3 convolutions, ~70 M MACs at
//! 256²), so it runs here, in plain Rust, rather than through ONNX Runtime.
//! That is what keeps `maple-export` free of `ort` and lets the preview and
//! the export compute the LUT the same way: both call [`lut_for_rgb8`] on
//! the **whole oriented photo** (never the crop, so framing never changes
//! it), and quantise an `f32` decode to 8 bits first so a full-resolution
//! export sees exactly the bytes the preview did.
//!
//! `scripts/adaint/adaint_ref.py` is the PyTorch oracle; the parity test
//! below checks every stage against a fixture generated from it.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use image::{Rgba32FImage, RgbImage};

/// Lattice points per axis.
pub const D: usize = 33;
/// The model's input edge.
pub const INPUT: usize = 256;

/// The converted model's file name, as `fetch_model.py` writes it.
pub const MODEL_FILE: &str = "adaint-fivek-srgb.bin";

// ── LUT ───────────────────────────────────────────────────────────

/// One photo's predicted lookup table.
#[derive(Debug, Clone, PartialEq)]
pub struct Lut3d {
    /// Per channel, `D` increasing sample positions from 0 to 1.
    pub vertices: [[f32; D]; 3],
    /// Output colour per lattice point, laid out `[c][b][g][r]`
    /// (`r` fastest), as AdaInt's `ailut_transform` indexes it.
    pub table: Vec<f32>,
}

/// `ailut`'s `lower_bound`: the first vertex `>= v`, minus one, clamped so
/// the cell `[k, k+1]` exists.
#[inline]
fn cell(anc: &[f32; D], v: f32) -> usize {
    let first_ge = anc.partition_point(|&a| a < v);
    first_ge.saturating_sub(1).min(D - 2)
}

impl Lut3d {
    /// Map one sRGB pixel (0..1). A port of
    /// `ailut_transform_3d_cpu_forward_impl`: per-channel cell lookup over
    /// the adaptive vertices, then trilinear interpolation.
    #[inline]
    pub fn apply(&self, px: [f32; 3]) -> [f32; 3] {
        const EPS: f32 = 1e-10;
        let mut k = [0usize; 3];
        let mut t = [0f32; 3];
        for c in 0..3 {
            let anc = &self.vertices[c];
            let i = cell(anc, px[c]);
            k[c] = i;
            t[c] = (px[c] - anc[i]) / (anc[i + 1] - anc[i] + EPS);
        }
        let [r, g, b] = k;
        let [rd, gd, bd] = t;
        let s1 = D;
        let s2 = D * D;
        let s3 = D * D * D;
        let base = r + s1 * g + s2 * b;
        let w = [
            (0, (1.0 - rd) * (1.0 - gd) * (1.0 - bd)),
            (1, rd * (1.0 - gd) * (1.0 - bd)),
            (s1, (1.0 - rd) * gd * (1.0 - bd)),
            (1 + s1, rd * gd * (1.0 - bd)),
            (s2, (1.0 - rd) * (1.0 - gd) * bd),
            (1 + s2, rd * (1.0 - gd) * bd),
            (s1 + s2, (1.0 - rd) * gd * bd),
            (1 + s1 + s2, rd * gd * bd),
        ];
        let mut out = [0f32; 3];
        for (c, o) in out.iter_mut().enumerate() {
            let t = &self.table[c * s3..];
            *o = w.iter().map(|&(off, wt)| wt * t[base + off]).sum();
        }
        out
    }

    /// The identity table on uniform vertices.
    pub fn identity() -> Self {
        let mut vertices = [[0f32; D]; 3];
        for v in &mut vertices {
            for (i, x) in v.iter_mut().enumerate() {
                *x = i as f32 / (D - 1) as f32;
            }
        }
        let mut table = vec![0f32; 3 * D * D * D];
        for b in 0..D {
            for g in 0..D {
                for r in 0..D {
                    let i = r + D * g + D * D * b;
                    table[i] = r as f32 / (D - 1) as f32;
                    table[D * D * D + i] = g as f32 / (D - 1) as f32;
                    table[2 * D * D * D + i] = b as f32 / (D - 1) as f32;
                }
            }
        }
        Lut3d { vertices, table }
    }
}

// ── Model ─────────────────────────────────────────────────────────

struct Tensor {
    dims: Vec<usize>,
    data: Vec<f32>,
}

struct Model {
    /// Five convolutions: (weight `[co][ci][3][3]`, bias, cin, cout).
    convs: Vec<(Vec<f32>, Vec<f32>, usize, usize)>,
    /// InstanceNorm affine (gamma, beta) after the first four.
    norms: Vec<(Vec<f32>, Vec<f32>)>,
    /// `weights_generator`: 512 → 3.
    wg: (Vec<f32>, Vec<f32>),
    /// `basis_luts_bank.weight`, `[3·D³][3]`.
    bank: Vec<f32>,
    /// `intervals_generator`: 512 → 3·(D−1).
    iv: (Vec<f32>, Vec<f32>),
}

fn parse(bytes: &[u8]) -> Result<Vec<Tensor>, String> {
    const MAGIC: &[u8] = b"MAPLEADAINT1";
    let mut p = bytes.strip_prefix(MAGIC).ok_or("adaint: bad magic")?;
    let u32_ = |p: &mut &[u8]| -> Result<u32, String> {
        let (h, t) = p.split_at_checked(4).ok_or("adaint: truncated")?;
        *p = t;
        Ok(u32::from_le_bytes(h.try_into().expect("4 bytes")))
    };
    let n = u32_(&mut p)? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let nd = u32_(&mut p)? as usize;
        let dims: Vec<usize> = (0..nd).map(|_| u32_(&mut p).map(|d| d as usize)).collect::<Result<_, _>>()?;
        let len: usize = dims.iter().product();
        let (h, t) = p.split_at_checked(len * 4).ok_or("adaint: truncated tensor")?;
        p = t;
        let data = h.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes"))).collect();
        out.push(Tensor { dims, data });
    }
    Ok(out)
}

impl Model {
    fn load(bytes: &[u8]) -> Result<Model, String> {
        let mut t = parse(bytes)?.into_iter();
        let mut next = |dims: &[usize]| -> Result<Vec<f32>, String> {
            let x = t.next().ok_or("adaint: missing tensor")?;
            if x.dims != dims {
                return Err(format!("adaint: expected {dims:?}, found {:?}", x.dims));
            }
            Ok(x.data)
        };
        let chans = [(3, 16), (16, 32), (32, 64), (64, 128), (128, 128)];
        let mut convs = Vec::new();
        for &(ci, co) in &chans {
            let w = next(&[co, ci, 3, 3])?;
            let b = next(&[co])?;
            convs.push((w, b, ci, co));
        }
        let mut norms = Vec::new();
        for &(_, co) in &chans[..4] {
            norms.push((next(&[co])?, next(&[co])?));
        }
        let wg = (next(&[3, 512])?, next(&[3])?);
        let bank = next(&[3 * D * D * D, 3])?;
        let iv = (next(&[3 * (D - 1), 512])?, next(&[3 * (D - 1)])?);
        Ok(Model { convs, norms, wg, bank, iv })
    }

    /// `(1,3,256,256)` → 512 features (the backbone plus a 2×2 average pool).
    fn features(&self, input: &[f32]) -> Vec<f32> {
        let mut x = input.to_vec();
        let mut hw = INPUT;
        for (i, (w, b, ci, co)) in self.convs.iter().enumerate() {
            x = conv_s2(&x, *ci, hw, w, b, *co);
            hw /= 2;
            for v in &mut x {
                if *v < 0.0 {
                    *v *= 0.2;
                }
            }
            if let Some((g, beta)) = self.norms.get(i) {
                instance_norm(&mut x, hw * hw, g, beta);
            }
        }
        // 128 × 8 × 8 → 128 × 2 × 2, flattened c-major like torch's .view.
        let mut f = Vec::with_capacity(512);
        for c in 0..128 {
            let plane = &x[c * 64..(c + 1) * 64];
            for oy in 0..2 {
                for ox in 0..2 {
                    let mut s = 0f32;
                    for y in 0..4 {
                        for xx in 0..4 {
                            s += plane[(oy * 4 + y) * 8 + ox * 4 + xx];
                        }
                    }
                    f.push(s / 16.0);
                }
            }
        }
        f
    }

    fn predict(&self, input: &[f32]) -> Lut3d {
        let f = self.features(input);
        let linear = |w: &[f32], b: &[f32], i: usize| -> f32 {
            b[i] + w[i * 512..(i + 1) * 512].iter().zip(&f).map(|(a, x)| a * x).sum::<f32>()
        };
        let weights: [f32; 3] = std::array::from_fn(|k| linear(&self.wg.0, &self.wg.1, k));
        let table = self.bank.chunks_exact(3).map(|w| w[0] * weights[0] + w[1] * weights[1] + w[2] * weights[2]).collect();
        let mut vertices = [[0f32; D]; 3];
        for (c, v) in vertices.iter_mut().enumerate() {
            let logits: Vec<f32> = (0..D - 1).map(|i| linear(&self.iv.0, &self.iv.1, c * (D - 1) + i)).collect();
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
            let sum: f32 = e.iter().sum();
            let mut acc = 0f32;
            for (i, ei) in e.iter().enumerate() {
                acc += ei / sum;
                v[i + 1] = acc;
            }
        }
        Lut3d { vertices, table }
    }
}

/// 3×3 convolution, stride 2, padding 1, CHW, split over output channels.
fn conv_s2(x: &[f32], ci: usize, hw: usize, w: &[f32], b: &[f32], co: usize) -> Vec<f32> {
    let ohw = hw / 2;
    let mut out = vec![0f32; co * ohw * ohw];
    let threads = crate::render::threads().clamp(1, co);
    let per = co.div_ceil(threads);
    std::thread::scope(|s| {
        for (chunk_i, chunk) in out.chunks_mut(per * ohw * ohw).enumerate() {
            s.spawn(move || {
                for (j, plane) in chunk.chunks_mut(ohw * ohw).enumerate() {
                    let o = chunk_i * per + j;
                    plane.fill(b[o]);
                    for c in 0..ci {
                        let src = &x[c * hw * hw..(c + 1) * hw * hw];
                        let k = &w[(o * ci + c) * 9..(o * ci + c) * 9 + 9];
                        for oy in 0..ohw {
                            let row = &mut plane[oy * ohw..(oy + 1) * ohw];
                            for ky in 0..3 {
                                let iy = (2 * oy + ky) as isize - 1;
                                if iy < 0 || iy >= hw as isize {
                                    continue;
                                }
                                let srow = &src[iy as usize * hw..(iy as usize + 1) * hw];
                                for kx in 0..3 {
                                    let wt = k[ky * 3 + kx];
                                    // ix = 2·ox + kx − 1; only kx = 0 can fall off the left.
                                    let start = usize::from(kx == 0);
                                    for (ox, r) in row.iter_mut().enumerate().skip(start) {
                                        let ix = 2 * ox + kx - 1;
                                        if ix < hw {
                                            *r += wt * srow[ix];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

/// `nn.InstanceNorm2d(affine=True)`: per channel, biased variance, eps 1e-5.
fn instance_norm(x: &mut [f32], n: usize, g: &[f32], beta: &[f32]) {
    for (c, plane) in x.chunks_mut(n).enumerate() {
        let mean = plane.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let var = plane.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for v in plane.iter_mut() {
            *v = (((*v as f64 - mean) * inv) as f32) * g[c] + beta[c];
        }
    }
}

/// A loaded AdaInt network. Cheap to clone.
#[derive(Clone)]
pub struct AutoModel(Arc<Model>);

impl AutoModel {
    pub fn load(path: &Path) -> Result<AutoModel, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read the Auto model {}: {e}", path.display()))?;
        Model::load(&bytes).map(|m| AutoModel(Arc::new(m))).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Predict the LUT for a photo from its 3×256×256 analysis input.
    pub fn predict(&self, input: &[f32]) -> Lut3d {
        assert_eq!(input.len(), 3 * INPUT * INPUT, "AdaInt input must be 3×256×256");
        self.0.predict(input)
    }

    /// The LUT for an oriented photo — the preview's entry point.
    pub fn lut_for_rgb8(&self, img: &RgbImage) -> Arc<Lut3d> {
        Arc::new(self.predict(&analysis_input(img)))
    }

    /// The LUT for an oriented `f32` decode — the export's entry point.
    /// Quantised to 8 bits first, the way the preview's `to_rgb8` copy is,
    /// so both see the same bytes and predict the same table.
    pub fn lut_for_rgba32f(&self, img: &Rgba32FImage) -> Arc<Lut3d> {
        let rgb = RgbImage::from_fn(img.width(), img.height(), |x, y| {
            let p = img.get_pixel(x, y).0;
            image::Rgb([0, 1, 2].map(|c| (p[c].clamp(0.0, 1.0) * 255.0).round() as u8))
        });
        self.lut_for_rgb8(&rgb)
    }
}

struct Installed {
    path: Option<PathBuf>,
    model: Option<AutoModel>,
}

static INSTALLED: Mutex<Installed> = Mutex::new(Installed { path: None, model: None });

/// Say where the model lives (the app: `config_dir()/models/MODEL_FILE`).
/// Forgets a model loaded from anywhere else.
pub fn configure(path: PathBuf) {
    let mut g = INSTALLED.lock().unwrap_or_else(|e| e.into_inner());
    if g.path.as_ref() != Some(&path) {
        g.model = None;
    }
    g.path = Some(path);
}

/// Where the model is expected, once [`configure`]d.
pub fn model_path() -> Option<PathBuf> {
    INSTALLED.lock().unwrap_or_else(|e| e.into_inner()).path.clone()
}

/// The configured model, loaded on first use. A failure is not cached: the
/// next call looks again, so fetching the model needs no restart.
pub fn installed() -> Result<AutoModel, String> {
    let mut g = INSTALLED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = &g.model {
        return Ok(m.clone());
    }
    let path = g.path.clone().ok_or("the Auto model's location was never configured")?;
    if !path.is_file() {
        return Err(format!(
            "the Auto model is not installed: click Auto in the export review window to download it, or run scripts/adaint/fetch_model.py --out \"{}\"",
            path.display()
        ));
    }
    let m = AutoModel::load(&path)?;
    g.model = Some(m.clone());
    Ok(m)
}

/// Whether [`installed`] would succeed without a download.
pub fn is_installed() -> bool {
    let g = INSTALLED.lock().unwrap_or_else(|e| e.into_inner());
    g.model.is_some() || g.path.as_ref().is_some_and(|p| p.is_file())
}

// ── Input ─────────────────────────────────────────────────────────

/// The model's input: the photo area-averaged to 256×256 (aspect squashed,
/// as AdaInt trains), CHW, 0..1. Output pixel `i` averages source columns
/// `[⌊iW/256⌋, max(⌊(i+1)W/256⌋, ⌊iW/256⌋+1))`, and likewise rows — the
/// same rule as `adaint_ref.analysis_input`. An area average rather than
/// the bilinear resize inside the official backbone: that one samples four
/// pixels per output and aliases badly from a 24 MP photo, where FiveK's
/// own training inputs were only 480p.
pub fn analysis_input(img: &RgbImage) -> Vec<f32> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let span = |i: usize, n: usize| {
        let a = i * n / INPUT;
        (a, ((i + 1) * n / INPUT).max(a + 1).min(n))
    };
    let raw = img.as_raw();
    let mut out = vec![0f32; 3 * INPUT * INPUT];
    let plane = INPUT * INPUT;
    for j in 0..INPUT {
        let (y0, y1) = span(j, h);
        for i in 0..INPUT {
            let (x0, x1) = span(i, w);
            let mut s = [0u64; 3];
            for y in y0..y1 {
                let row = &raw[(y * w + x0) * 3..(y * w + x1) * 3];
                for px in row.chunks_exact(3) {
                    s[0] += px[0] as u64;
                    s[1] += px[1] as u64;
                    s[2] += px[2] as u64;
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as f64 * 255.0;
            for c in 0..3 {
                out[c * plane + j * INPUT + i] = (s[c] as f64 / n) as f32;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEEDS_MODEL: &str = "needs the Auto model: python3 scripts/adaint/fetch_model.py";

    /// The real model: `MAPLE_ADAINT_MODEL`, else where Maple keeps it.
    fn real() -> AutoModel {
        let path = std::env::var_os("MAPLE_ADAINT_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|| maple_state::config_dir().join("models").join(MODEL_FILE));
        AutoModel::load(&path).unwrap_or_else(|e| panic!("{e}\n{NEEDS_MODEL}"))
    }

    /// A well-formed model whose every weight is zero, written to `dir`.
    fn zero_model(dir: &Path) -> PathBuf {
        let shapes: Vec<Vec<usize>> = {
            let chans = [(3, 16), (16, 32), (32, 64), (64, 128), (128, 128)];
            let mut v: Vec<Vec<usize>> = Vec::new();
            for &(ci, co) in &chans {
                v.push(vec![co, ci, 3, 3]);
                v.push(vec![co]);
            }
            for &(_, co) in &chans[..4] {
                v.push(vec![co]);
                v.push(vec![co]);
            }
            v.extend([vec![3, 512], vec![3], vec![3 * D * D * D, 3], vec![3 * (D - 1), 512], vec![3 * (D - 1)]]);
            v
        };
        let mut b = b"MAPLEADAINT1".to_vec();
        b.extend((shapes.len() as u32).to_le_bytes());
        for s in &shapes {
            b.extend((s.len() as u32).to_le_bytes());
            for d in s {
                b.extend((*d as u32).to_le_bytes());
            }
            b.extend(std::iter::repeat_n(0u8, 4 * s.iter().product::<usize>()));
        }
        let p = dir.join(MODEL_FILE);
        std::fs::write(&p, b).unwrap();
        p
    }

    struct Fixture {
        image: RgbImage,
        input: Vec<f32>,
        lut: Vec<f32>,
        vertices: Vec<f32>,
        applied: Vec<f32>,
    }

    /// Every SAMPLE-th value of the flattened input and LUT is in the fixture.
    const SAMPLE: usize = 101;

    fn fixture() -> Fixture {
        let bytes = include_bytes!("../tests/fixtures/adaint-fixture.bin");
        let body = bytes.strip_prefix(b"MAPLEADAFIX1".as_slice()).unwrap();
        let mut fake = b"MAPLEADAINT1".to_vec();
        fake.extend_from_slice(&5u32.to_le_bytes());
        fake.extend_from_slice(body);
        let mut t = parse(&fake).unwrap().into_iter();
        let img = t.next().unwrap();
        let (h, w) = (img.dims[0] as u32, img.dims[1] as u32);
        let image = RgbImage::from_raw(w, h, img.data.iter().map(|&v| v as u8).collect()).unwrap();
        Fixture {
            image,
            input: t.next().unwrap().data,
            lut: t.next().unwrap().data,
            vertices: t.next().unwrap().data,
            applied: t.next().unwrap().data,
        }
    }

    fn max_diff(a: impl IntoIterator<Item = f32>, b: impl IntoIterator<Item = f32>) -> f32 {
        a.into_iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn a_well_formed_model_loads_and_predicts() {
        let d = tempfile::tempdir().unwrap();
        let m = AutoModel::load(&zero_model(d.path())).unwrap();
        let lut = m.lut_for_rgb8(&fixture().image);
        // Zero intervals logits → uniform vertices; a zero bank → a zero table.
        for v in &lut.vertices {
            for (i, x) in v.iter().enumerate() {
                assert!((x - i as f32 / (D - 1) as f32).abs() < 1e-5);
            }
        }
        assert!(lut.table.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn a_missing_or_damaged_model_is_refused_with_a_reason() {
        let d = tempfile::tempdir().unwrap();
        let missing = AutoModel::load(&d.path().join("nope.bin")).err().unwrap();
        assert!(missing.contains("cannot read"), "{missing}");
        let p = zero_model(d.path());
        let mut b = std::fs::read(&p).unwrap();
        b.truncate(b.len() / 2);
        std::fs::write(&p, &b).unwrap();
        assert!(AutoModel::load(&p).err().unwrap().contains("truncated"));
        std::fs::write(&p, b"not a model").unwrap();
        assert!(AutoModel::load(&p).err().unwrap().contains("magic"));
    }

    #[test]
    fn the_analysis_input_matches_the_reference() {
        let f = fixture();
        let sampled: Vec<f32> = analysis_input(&f.image).into_iter().step_by(SAMPLE).collect();
        assert_eq!(sampled.len(), f.input.len());
        assert!(max_diff(sampled, f.input.iter().copied()) < 1e-6);
    }

    #[test]
    fn the_identity_table_is_the_identity() {
        let id = Lut3d::identity();
        for px in [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.3, 0.71, 0.05], [0.999, 0.5, 0.123]] {
            let o = id.apply(px);
            assert!(max_diff(o, px) < 1e-6, "{px:?} → {o:?}");
        }
    }

    #[test]
    #[ignore = "needs the Auto model: python3 scripts/adaint/fetch_model.py"]
    fn every_stage_matches_the_pytorch_reference() {
        let f = fixture();
        let lut = real().predict(&analysis_input(&f.image));
        let verts: Vec<f32> = lut.vertices.iter().flatten().copied().collect();
        let dv = max_diff(verts, f.vertices.iter().copied());
        assert!(dv < 1e-5, "vertices differ by {dv}");
        let dl = max_diff(lut.table.iter().step_by(SAMPLE).copied(), f.lut.iter().copied());
        assert!(dl < 1e-4, "LUT differs by {dl}");

        let out: Vec<f32> = f.image.pixels().flat_map(|p| lut.apply(p.0.map(|v| v as f32 / 255.0))).collect();
        let da = max_diff(out, f.applied.iter().copied());
        assert!(da < 1e-4, "applied image differs by {da}");
        for v in &lut.vertices {
            assert_eq!(v[0], 0.0);
            assert!((v[D - 1] - 1.0).abs() < 1e-5);
            assert!(v.windows(2).all(|w| w[1] > w[0]));
        }
    }

    #[test]
    #[ignore = "needs the Auto model: python3 scripts/adaint/fetch_model.py"]
    fn an_f32_decode_predicts_what_its_8_bit_copy_does() {
        let img = fixture().image;
        let f = Rgba32FImage::from_fn(img.width(), img.height(), |x, y| {
            let p = img.get_pixel(x, y).0;
            image::Rgba([p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0, 1.0])
        });
        let m = real();
        assert_eq!(*m.lut_for_rgba32f(&f), *m.lut_for_rgb8(&img));
    }
}
