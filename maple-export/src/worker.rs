//! The enhancement path of an export: Maple's own renderer around the
//! persistent Python worker (`scripts/enhance/maple_worker.py`).
//!
//! Every operation has exactly one owner, in the order the job applies them:
//!
//! | step | owner |
//! |---|---|
//! | decode, hash check, EXIF orientation | Maple (`export::load`) |
//! | quarter turns, flips, straighten, crop | Maple (`render::warp_crop`) |
//! | JPEG repair, denoise | worker `restore` |
//! | automatic tone (AdaInt LUT), manual adjustments | Maple (`render::prepare`, as in the preview) |
//! | SR, frequency guard, strength blend, faces | worker `upscale` |
//! | alpha, metadata, encoding, atomic publish | Maple (`export::save`) |
//!
//! Images cross as float32 `.npy` files in a per-job scratch folder that is
//! removed however the job ends; the pipe carries one JSON line per message
//! (protocol version [`PROTOCOL`]). Nothing reaches the destination until the
//! whole job has succeeded, so a worker that dies mid-photo leaves no partial
//! file — the job fails, the next one starts a fresh worker, and a retry
//! publishes under the destination the job already reserved.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Duration;

use image::{ImageBuffer, Luma, Rgb, Rgba, Rgba32FImage};
use serde_json::{json, Value};

use crate::enhance_env::EnhanceEnv;
use crate::export::{self, Reader};
use crate::geometry;
use crate::render::{self, threads};
use crate::session::Job;
use crate::settings::{Enhancement, FaceModel, JpegRepair, SrBackend};

pub const PROTOCOL: u64 = 1;
const SCRIPT: &str = "maple_worker.py";

/// How long the worker may say nothing before it counts as hung. Not a
/// limit on a job's length: every stage, every SeedVR2 tile and every
/// download heartbeat resets it, so only a worker that has stopped making
/// progress reaches it. `MAPLE_ENHANCE_TIMEOUT_SECS` overrides it.
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(30 * 60);
/// Starting Python, torch and the GPU runtime, before the first "ready".
pub const DEFAULT_START_TIMEOUT: Duration = Duration::from_secs(5 * 60);

/// The worker process, started on first use and kept for the next photo.
pub struct WorkerHandle {
    env: Option<EnhanceEnv>,
    /// Searched when `env` is not given and nothing else is found: where an
    /// installed copy lives (the app's config dir, for a bundled Maple).
    also: Vec<PathBuf>,
    log: PathBuf,
    proc: Option<Proc>,
    /// Extra environment for the child (tests pin the device).
    vars: Vec<(String, String)>,
    idle: Duration,
    start_limit: Duration,
}

struct Proc {
    child: Child,
    stdin: ChildStdin,
    /// Parsed protocol lines, read on their own thread so a silent worker
    /// can be timed out instead of blocking the dispatcher forever. The
    /// channel closes when the worker's stdout does.
    events: Receiver<Value>,
}

impl WorkerHandle {
    /// `env: None` locates `scripts/enhance` when first needed. Worker
    /// output that is not protocol (logs, tracebacks, SeedVR2) is appended
    /// to `log`.
    pub fn new(env: Option<EnhanceEnv>, log: PathBuf) -> Self {
        let idle = std::env::var("MAPLE_ENHANCE_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|s| *s > 0)
            .map_or(DEFAULT_IDLE_TIMEOUT, Duration::from_secs);
        Self { env, also: Vec::new(), log, proc: None, vars: Vec::new(), idle, start_limit: DEFAULT_START_TIMEOUT }
    }

    pub fn with_var(mut self, k: &str, v: &str) -> Self {
        self.vars.push((k.into(), v.into()));
        self
    }

    /// Also look for an installed environment in `dir`.
    pub fn search_also(mut self, dir: PathBuf) -> Self {
        self.also.push(dir);
        self
    }

    /// Override the inactivity limits (tests use short ones).
    pub fn with_timeouts(mut self, idle: Duration, start: Duration) -> Self {
        self.idle = idle;
        self.start_limit = start;
        self
    }

    pub fn is_running(&self) -> bool {
        self.proc.is_some()
    }

    fn start(&mut self) -> Result<&mut Proc, String> {
        if self.proc.is_none() {
            if self.env.is_none() {
                self.env = EnhanceEnv::locate(None).or_else(|| self.also.iter().find_map(|d| EnhanceEnv::at(d)));
            }
            let env = self.env.as_ref().ok_or("the enhancement tools are not installed (see the export guide)")?;
            if let Some(dir) = self.log.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let log = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.log)
                .map_err(|e| format!("cannot open the worker log {}: {e}", self.log.display()))?;
            let mut cmd = Command::new(&env.python);
            cmd.arg("-u")
                .arg(env.dir.join(SCRIPT))
                .current_dir(&env.dir)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::from(log))
                .env("PYTHONUNBUFFERED", "1");
            // Its own process group, so stopping it also stops whatever it
            // started (SeedVR2 runs as a separate process).
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                cmd.process_group(0);
            }
            for (k, v) in &self.vars {
                cmd.env(k, v);
            }
            let mut child = cmd.spawn().map_err(|e| format!("could not start the enhancement worker: {e}"))?;
            let stdin = child.stdin.take().ok_or("worker has no stdin")?;
            let stdout = child.stdout.take().ok_or("worker has no stdout")?;
            let (tx, events) = mpsc::channel();
            std::thread::Builder::new()
                .name("enhance-worker-out".into())
                .spawn(move || {
                    let mut r = BufReader::new(stdout);
                    while let Some(v) = read_event(&mut r) {
                        if tx.send(v).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|e| e.to_string())?;
            let mut p = Proc { child, stdin, events };
            match p.events.recv_timeout(self.start_limit) {
                Ok(v) if v["event"] == "ready" => {
                    tracing::info!("enhancement worker ready on {}", v["device"].as_str().unwrap_or("?"));
                }
                other => {
                    kill(&mut p.child);
                    let why = match other {
                        Ok(v) => v.to_string(),
                        Err(RecvTimeoutError::Timeout) => format!("no answer in {}", human(self.start_limit)),
                        Err(RecvTimeoutError::Disconnected) => "it exited".into(),
                    };
                    return Err(format!("the enhancement worker did not start ({why}) — see {}", self.log.display()));
                }
            }
            self.proc = Some(p);
        }
        Ok(self.proc.as_mut().expect("started above"))
    }

    /// Send one request and wait for its answer, reporting stages. A worker
    /// that hangs up, or says nothing for longer than the inactivity limit,
    /// is stopped and dropped, so the next call starts a fresh one.
    pub fn call(&mut self, mut req: Value, progress: &mut dyn FnMut(&str)) -> Result<Value, String> {
        req["v"] = json!(PROTOCOL);
        let id = req["id"].clone();
        let log = self.log.display().to_string();
        let idle = self.idle;
        let p = self.start()?;
        let sent = writeln!(p.stdin, "{req}").and_then(|_| p.stdin.flush());
        let result = match sent {
            Err(e) => Err(format!("the enhancement worker stopped unexpectedly ({e}) — see {log}")),
            Ok(()) => loop {
                match p.events.recv_timeout(idle) {
                    Err(RecvTimeoutError::Disconnected) => {
                        break Err(format!("the enhancement worker stopped unexpectedly — see {log}"));
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        break Err(format!(
                            "the enhancement worker stopped responding (nothing for {}) and was stopped — see {log}",
                            human(idle)
                        ));
                    }
                    // Anything from the worker proves it is alive; only
                    // this request's answer ends the wait.
                    Ok(v) if v["id"] != id => continue,
                    Ok(v) => match v["event"].as_str() {
                        Some("stage") => progress(v["stage"].as_str().unwrap_or("enhancing")),
                        Some("done") => break Ok(v),
                        Some("failed") => {
                            return Err(v["error"].as_str().unwrap_or("enhancement failed").to_string());
                        }
                        _ => {} // "alive"
                    },
                }
            },
        };
        if result.is_err() {
            self.stop();
        }
        result
    }

    /// End the worker (it would otherwise hold its weights): ask, then make
    /// sure — a hung worker does not read its stdin.
    pub fn stop(&mut self) {
        if let Some(mut p) = self.proc.take() {
            let _ = writeln!(p.stdin, "{}", json!({ "v": PROTOCOL, "op": "shutdown" }));
            let _ = p.stdin.flush();
            drop(p.stdin);
            for _ in 0..20 {
                if matches!(p.child.try_wait(), Ok(Some(_))) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            kill(&mut p.child);
        }
    }

    /// The worker's process id while it runs.
    pub fn pid(&self) -> Option<u32> {
        self.proc.as_ref().map(|p| p.child.id())
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Kill the worker and its process group (anything it started).
fn kill(child: &mut Child) {
    #[cfg(unix)]
    {
        // The worker leads its own group (`process_group(0)`), so its pid
        // is the group id.
        let pgid = child.id() as libc::pid_t;
        // SAFETY: plain syscall on a group this handle created.
        unsafe {
            libc::kill(-pgid, libc::SIGKILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn human(d: Duration) -> String {
    let s = d.as_secs();
    if s >= 120 { format!("{} min", s / 60) } else if s >= 1 { format!("{s} s") } else { format!("{} ms", d.as_millis()) }
}

fn read_event(r: &mut impl BufRead) -> Option<Value> {
    let mut line = String::new();
    loop {
        line.clear();
        match r.read_line(&mut line) {
            Ok(0) | Err(_) => return None,
            Ok(_) => {
                if let Ok(v) = serde_json::from_str::<Value>(line.trim()) {
                    return Some(v);
                }
                // Not protocol: ignore (the worker routes everything else to the log).
            }
        }
    }
}

// ── .npy interchange ─────────────────────────────────────────────

/// Write `data` (row-major, `h × w × c` float32) as a NumPy `.npy` v1 file.
pub fn write_npy(path: &Path, data: &[f32], h: u32, w: u32, c: u32) -> std::io::Result<()> {
    let shape = if c == 1 { format!("({h}, {w})") } else { format!("({h}, {w}, {c})") };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape}, }}");
    // Magic (6) + version (2) + length (2) + header + '\n' is a multiple of 64.
    let total = 10 + header.len() + 1;
    header.push_str(&" ".repeat((64 - total % 64) % 64));
    header.push('\n');
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes)?;
    f.flush()
}

/// Read a little-endian float32, C-order `.npy` (v1 or v2). Returns the
/// data and its shape.
pub fn read_npy(path: &Path) -> Result<(Vec<f32>, Vec<usize>), String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
    if buf.len() < 10 || &buf[..6] != b"\x93NUMPY" {
        return Err("not a .npy file".into());
    }
    let (hlen, start) = match buf[6] {
        1 => (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10),
        2 | 3 => (u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize, 12),
        v => return Err(format!(".npy version {v} not supported")),
    };
    let header = std::str::from_utf8(buf.get(start..start + hlen).ok_or("truncated .npy header")?).map_err(|e| e.to_string())?;
    if !header.contains("'descr': '<f4'") || header.contains("'fortran_order': True") {
        return Err(format!("expected little-endian float32 in C order, got {header}"));
    }
    let shape_str = header.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).ok_or("no shape in .npy header")?;
    let shape: Vec<usize> = shape_str.split(',').filter_map(|t| t.trim().parse().ok()).collect();
    let n: usize = shape.iter().product();
    let body = &buf[start + hlen..];
    if body.len() < n * 4 {
        return Err("truncated .npy data".into());
    }
    let data = body[..n * 4].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    Ok((data, shape))
}

// ── The job ──────────────────────────────────────────────────────

/// Removes the per-job scratch folder however the job ends.
struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn is_jpeg_source(job: &Job) -> bool {
    let ext = job.source.path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    matches!(ext.as_str(), "jpg" | "jpeg")
}

/// The worker's view of the enhancement settings.
pub fn options(enh: &Enhancement, jpeg: bool, use_sr: bool) -> Value {
    let guard = match enh.backend {
        SrBackend::Kandinsky => Some(enh.kandinsky.guard),
        // None = the backend's own scale-dependent default.
        SrBackend::SeedVr2 => enh.seedvr2.guard,
        _ => None,
    };
    json!({
        "denoise": enh.denoise,
        "jpeg": jpeg,
        "adaptive": enh.adaptive,
        "use_sr": use_sr,
        "backend": enh.backend.cli_name().unwrap_or("off"),
        "sr_strength": enh.sr_strength,
        "creativity": enh.kandinsky.creativity,
        "guard": guard,
        "faces": enh.faces,
        "face_model": match enh.face_model { FaceModel::Gfpgan => "gfpgan", FaceModel::Codeformer => "codeformer" },
    })
}

/// Run one job that needs the worker, from source to published file.
pub fn run_job(w: &mut WorkerHandle, job: &Job, read: Reader, scratch_root: &Path, progress: &mut dyn FnMut(&str)) -> Result<(), String> {
    progress("reading");
    let loaded = export::load(&job.source, read)?;
    let e = &job.edits;
    let enh = &e.enhancement;
    let (ow, oh) = loaded.image.dimensions();

    progress("framing");
    let framed = render::warp_crop(&loaded.image, &e.geometry);
    let (cw, ch) = framed.dimensions();
    let (tw, th) = geometry::output_size(&e.geometry, &e.size, ow as f64, oh as f64);

    let dir = scratch_root.join(format!("{}-{}", std::process::id(), job.id));
    std::fs::create_dir_all(&dir).map_err(|err| format!("scratch folder {}: {err}", dir.display()))?;
    let _scratch = Scratch(dir.clone());
    let path = |name: &str| dir.join(name).to_string_lossy().into_owned();

    let mut rgb: Vec<f32> = framed.pixels().flat_map(|p| [p.0[0], p.0[1], p.0[2]]).collect();
    let jpeg = match enh.jpeg_repair {
        JpegRepair::Always => true,
        JpegRepair::Off => false,
        JpegRepair::Auto => is_jpeg_source(job),
    };
    let sr_active = enh.backend != SrBackend::Off && enh.sr_strength > 0.0;
    let generative = matches!(enh.backend, SrBackend::SeedVr2 | SrBackend::Kandinsky);
    // As enhance.py decides: generative backends always run; others only
    // when the output is actually larger.
    let use_sr = sr_active && (generative || (cw as f64) < tw as f64 * 0.98 || (ch as f64) < th as f64 * 0.98);
    let opts = options(enh, jpeg, use_sr);
    let id = job.id.to_string();

    let mut sr_weights = Value::Null;
    if jpeg || enh.denoise > 0.0 || enh.adaptive {
        write_npy(Path::new(&path("in.npy")), &rgb, ch, cw, 3).map_err(|err| err.to_string())?;
        let r = w.call(
            json!({ "id": id, "op": "restore", "input": path("in.npy"), "output": path("restored.npy"), "options": opts }),
            progress,
        )?;
        let (data, shape) = read_npy(Path::new(&path("restored.npy")))?;
        if shape != [ch as usize, cw as usize, 3] {
            return Err(format!("restore returned {shape:?}, expected {ch}×{cw}×3"));
        }
        rgb = data;
        sr_weights = r["sr_weights"].clone();
    }

    // Automatic tone reads the whole oriented photo, before restoration —
    // the same input the preview predicted its LUT from.
    let prep = render::prepare(&e.adjustments, || Ok(crate::adaint::installed()?.lut_for_rgba32f(&loaded.image)))?;
    if !prep.is_neutral() {
        progress("adjusting");
        prep.apply_rgbf(&mut rgb, threads());
    }

    let rgb = if sr_active || enh.faces {
        write_npy(Path::new(&path("adjusted.npy")), &rgb, ch, cw, 3).map_err(|err| err.to_string())?;
        w.call(
            json!({ "id": id, "op": "upscale", "input": path("adjusted.npy"), "output": path("upscaled.npy"),
                    "target": [tw, th], "sr_weights": sr_weights, "options": opts }),
            progress,
        )?;
        let (data, shape) = read_npy(Path::new(&path("upscaled.npy")))?;
        if shape != [th as usize, tw as usize, 3] {
            return Err(format!("upscale returned {shape:?}, expected {th}×{tw}×3"));
        }
        data
    } else if (tw, th) != (cw, ch) {
        progress("resizing");
        let img: ImageBuffer<Rgb<f32>, Vec<f32>> = ImageBuffer::from_raw(cw, ch, rgb).expect("sized above");
        image::imageops::resize(&img, tw, th, image::imageops::FilterType::Lanczos3).into_raw()
    } else {
        rgb
    };

    // Alpha never visits the worker: Maple resizes it to the same size.
    let alpha: Vec<f32> = if loaded.has_alpha {
        let a: ImageBuffer<Luma<f32>, Vec<f32>> = ImageBuffer::from_fn(cw, ch, |x, y| Luma([framed.get_pixel(x, y).0[3]]));
        let a = if (tw, th) != (cw, ch) { image::imageops::resize(&a, tw, th, image::imageops::FilterType::Lanczos3) } else { a };
        a.into_raw()
    } else {
        vec![1.0; (tw * th) as usize]
    };
    let mut out = Rgba32FImage::new(tw, th);
    for (i, p) in out.pixels_mut().enumerate() {
        let c = |k: usize| rgb[i * 3 + k].clamp(0.0, 1.0);
        *p = Rgba([c(0), c(1), c(2), alpha[i].clamp(0.0, 1.0)]);
    }

    progress("saving");
    export::save(job, &out, &loaded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_round_trips() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("a.npy");
        let data: Vec<f32> = (0..2 * 3 * 3).map(|i| i as f32 * 0.25).collect();
        write_npy(&p, &data, 2, 3, 3).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!((10 + hlen) % 64, 0, "header aligned as NumPy requires");
        let (back, shape) = read_npy(&p).unwrap();
        assert_eq!(shape, vec![2, 3, 3]);
        assert_eq!(back, data);
    }

    #[test]
    fn options_carry_each_models_own_settings() {
        let mut enh = Enhancement { backend: SrBackend::Kandinsky, ..Default::default() };
        enh.seedvr2.guard = Some(4.5);
        let o = options(&enh, false, true);
        assert_eq!((o["backend"].as_str(), o["creativity"].as_u64(), o["guard"].as_f64()), (Some("kandinsky"), Some(3), Some(6.0)));
        enh.backend = SrBackend::SeedVr2;
        assert_eq!(options(&enh, false, true)["guard"].as_f64(), Some(4.5));
        enh.seedvr2.guard = None;
        assert!(options(&enh, false, true)["guard"].is_null(), "SeedVR2 auto guard");
        enh.backend = SrBackend::RealEsrgan;
        assert!(options(&enh, false, true)["guard"].is_null());
        enh.backend = SrBackend::Off;
        assert_eq!(options(&enh, false, false)["backend"].as_str(), Some("off"));
    }

    /// A stand-in for the venv's python that speaks the protocol and
    /// returns its input unchanged. Its first process crashes on the first
    /// request; later ones answer. Each start is counted in `starts`.
    #[cfg(unix)]
    fn fake_env(dir: &Path) -> EnhanceEnv {
        use std::os::unix::fs::PermissionsExt;
        std::fs::create_dir_all(dir.join(".venv/bin")).unwrap();
        std::fs::write(dir.join("enhance.py"), "").unwrap();
        std::fs::write(dir.join(SCRIPT), "").unwrap();
        let py = dir.join(".venv/bin/python");
        let script = format!(
            r#"#!/bin/sh
count="{d}/starts"
n=$(cat "$count" 2>/dev/null || echo 0); n=$((n+1)); echo $n > "$count"
echo "not protocol: loading models"
echo '{{"v":1,"event":"ready","device":"fake"}}'
while read -r line; do
  [ "$n" = 1 ] && exit 3
  id=$(echo "$line" | sed -n 's/.*"id":"\([^"]*\)".*/\1/p')
  op=$(echo "$line" | sed -n 's/.*"op":"\([^"]*\)".*/\1/p')
  [ "$op" = shutdown ] && exit 0
  in=$(echo "$line" | sed -n 's/.*"input":"\([^"]*\)".*/\1/p')
  out=$(echo "$line" | sed -n 's/.*"output":"\([^"]*\)".*/\1/p')
  cp "$in" "$out"
  echo '{{"v":1,"id":"'$id'","event":"stage","stage":"upscaling (fake)"}}'
  echo '{{"v":1,"id":"'$id'","event":"done","output":"'$out'"}}'
done
"#,
            d = dir.display()
        );
        std::fs::write(&py, script).unwrap();
        std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
        EnhanceEnv::at(dir).expect("fake env")
    }

    /// A fake environment whose "python" runs `body` (sh) for each start.
    /// `$n` is the start count; `{d}` is the env dir.
    #[cfg(unix)]
    fn scripted_env(dir: &Path, body: &str) -> EnhanceEnv {
        use std::os::unix::fs::PermissionsExt;
        std::fs::create_dir_all(dir.join(".venv/bin")).unwrap();
        std::fs::write(dir.join("enhance.py"), "").unwrap();
        std::fs::write(dir.join(SCRIPT), "").unwrap();
        let py = dir.join(".venv/bin/python");
        let script = format!(
            "#!/bin/sh\ncount=\"{d}/starts\"\nn=$(cat \"$count\" 2>/dev/null || echo 0); n=$((n+1)); echo $n > \"$count\"\n{body}\n",
            d = dir.display(),
            body = body.replace("{d}", &dir.display().to_string())
        );
        std::fs::write(&py, script).unwrap();
        std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
        EnhanceEnv::at(dir).expect("fake env")
    }

    #[cfg(unix)]
    fn alive(pid: i32) -> bool {
        // SAFETY: signal 0 only checks for existence.
        unsafe { libc::kill(pid, 0) == 0 }
    }

    /// A worker that goes silent is stopped after the inactivity limit —
    /// together with anything it started — and the next call gets a fresh
    /// one. A worker that keeps reporting is never cut off, however long
    /// the job runs.
    #[test]
    #[cfg(unix)]
    fn a_silent_worker_is_stopped_and_a_talking_one_is_not() {
        let d = tempfile::tempdir().unwrap();
        let env = scripted_env(
            d.path(),
            r#"echo '{"v":1,"event":"ready","device":"fake"}'
while read -r line; do
  id=$(echo "$line" | sed -n 's/.*"id":"\([^"]*\)".*/\1/p')
  if [ "$n" = 1 ]; then
    # Hang: start a "SeedVR2" of our own, then say nothing.
    sleep 300 & echo $! > "{d}/grandchild"
    echo $$ > "{d}/worker"
    sleep 300
  fi
  # Slow but talking: 1.2 s of work, a heartbeat every 0.2 s.
  for i in 1 2 3 4 5 6; do sleep 0.2; echo '{"v":1,"id":"'$id'","event":"alive"}'; done
  echo '{"v":1,"id":"'$id'","event":"done"}'
done"#,
        );
        let mut w = WorkerHandle::new(Some(env), d.path().join("worker.log"))
            .with_timeouts(Duration::from_millis(600), Duration::from_secs(10));

        let t = std::time::Instant::now();
        let err = w.call(json!({ "id": "job-1", "op": "upscale" }), &mut |_| {}).unwrap_err();
        assert!(err.contains("stopped responding"), "{err}");
        assert!(t.elapsed() < Duration::from_secs(5), "gave up after the limit, not after the hang");
        assert!(!w.is_running());
        let pid = |f: &str| std::fs::read_to_string(d.path().join(f)).unwrap().trim().parse::<i32>().unwrap();
        let (worker, grandchild) = (pid("worker"), pid("grandchild"));
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while (alive(worker) || alive(grandchild)) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!alive(worker), "the hung worker was killed");
        assert!(!alive(grandchild), "and so was what it had started");

        // Twice the inactivity limit of work, kept alive by heartbeats.
        let v = w.call(json!({ "id": "job-2", "op": "upscale" }), &mut |_| {}).unwrap();
        assert_eq!(v["event"], "done");
        assert_eq!(std::fs::read_to_string(d.path().join("starts")).unwrap().trim(), "2");
    }

    #[test]
    #[cfg(unix)]
    fn a_worker_that_never_starts_is_given_up_on() {
        let d = tempfile::tempdir().unwrap();
        let env = scripted_env(d.path(), "sleep 300");
        let mut w = WorkerHandle::new(Some(env), d.path().join("worker.log"))
            .with_timeouts(Duration::from_secs(10), Duration::from_millis(400));
        let err = w.call(json!({ "id": "job-1", "op": "restore" }), &mut |_| {}).unwrap_err();
        assert!(err.contains("did not start") && err.contains("no answer"), "{err}");
        assert!(!w.is_running());
    }

    #[test]
    #[cfg(unix)]
    fn a_worker_crash_fails_cleanly_and_a_retry_publishes_once() {
        use crate::session::{JobId, JobState, SourceRef};
        use crate::settings::{CropRect, Edits, OutputFormat, OutputSettings};

        let d = tempfile::tempdir().unwrap();
        let env = fake_env(&d.path().join("enhance"));
        let src = d.path().join("IMG.png");
        let img = image::RgbImage::from_fn(60, 40, |x, y| image::Rgb([x as u8 * 4, y as u8 * 6, 90]));
        img.save(&src).unwrap();
        let hash = export::hex(&maple_import::hash_bytes(&std::fs::read(&src).unwrap()));
        let out = d.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        let scratch = d.path().join("work");

        let mut edits = Edits::default();
        edits.geometry.crop = CropRect { left: 0.1, top: 0.0, right: 0.9, bottom: 1.0 };
        edits.adjustments.brightness = 20.0;
        edits.enhancement.backend = SrBackend::Kandinsky;
        let job = |n: u64, name: &str| Job {
            id: JobId(n),
            session_id: "s".into(),
            index: 0,
            source: SourceRef {
                image_id: 1,
                hash: hash.clone(),
                path: src.clone(),
                raw_path: None,
                filename: "IMG.png".into(),
                remote: false,
                origin_device: None,
                taken_at: None,
                width: None,
                height: None,
                orientation: 1,
            },
            edits,
            output: OutputSettings { dir: out.clone(), format: OutputFormat::Png, ..Default::default() },
            destination: out.join(name),
            state: JobState::Running,
            stage: None,
            error: None,
            attempts: 1,
        };
        let mut w = WorkerHandle::new(Some(env.clone()), d.path().join("worker.log"));
        let mut stages = Vec::new();

        // 1. The worker dies mid-photo.
        let a = job(1, "IMG.png");
        let err = run_job(&mut w, &a, &export::read_local, &scratch, &mut |s| stages.push(s.to_string())).unwrap_err();
        assert!(err.contains("stopped unexpectedly"), "{err}");
        assert!(!a.destination.exists(), "no partial output");
        assert!(!w.is_running(), "a dead worker is dropped");
        assert_eq!(std::fs::read_dir(&scratch).map(|r| r.count()).unwrap_or(0), 0, "scratch removed");

        // 2. Retry: a fresh worker, one published file.
        run_job(&mut w, &a, &export::read_local, &scratch, &mut |s| stages.push(s.to_string())).unwrap();
        assert!(stages.iter().any(|s| s == "upscaling (fake)"), "{stages:?}");
        let names: Vec<_> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names.len(), 1, "{names:?}");

        // The identity worker leaves Maple's own steps: same pixels as the
        // plain export of the same edits.
        let plain_job = Job { edits: Edits { enhancement: Default::default(), ..edits }, ..job(9, "plain.png") };
        export::run_plain(&plain_job, &export::read_local, &mut |_| {}).unwrap();
        let (x, y) = (image::open(&a.destination).unwrap().to_rgb8(), image::open(&plain_job.destination).unwrap().to_rgb8());
        assert_eq!(x.dimensions(), y.dimensions());
        let max = x.as_raw().iter().zip(y.as_raw()).map(|(p, q)| (*p as i32 - *q as i32).abs()).max().unwrap();
        assert!(max <= 1, "enhanced path differs from the plain render by {max}");

        // 3. The next photo reuses the running worker.
        run_job(&mut w, &job(2, "IMG-2.png"), &export::read_local, &scratch, &mut |_| {}).unwrap();
        assert_eq!(std::fs::read_to_string(env.dir.join("starts")).unwrap().trim(), "2");
        assert!(w.is_running());
        drop(w);
    }
}
