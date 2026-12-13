//! Runs queued jobs, one at a time, on a background thread.
//!
//! The queue ([`maple_export::JobQueue`]) decides *what* runs; this decides
//! *where*. [`Dispatcher::pump`] hands the next dispatchable job to the
//! worker thread, and [`Dispatcher::poll`] folds the worker's stage and
//! completion events back into the queue. Both are called from the UI
//! thread (a `slint::Timer` in `export::init`), so the queue is only ever
//! touched there and the editor never waits on an export: a two-minute
//! generative render costs the review window nothing.
//!
//! The executor is a trait object so tests can substitute a slow mock.

use std::sync::mpsc;

use maple_export::{Job, JobId, JobQueue};

pub(crate) trait Executor: Send {
    fn run(&mut self, job: &Job, progress: &mut dyn FnMut(&str)) -> Result<(), String>;
}

pub(crate) enum Event {
    Stage(JobId, String),
    Done(JobId, Result<(), String>),
}

pub(crate) struct Dispatcher {
    tx: mpsc::Sender<Job>,
    rx: mpsc::Receiver<Event>,
    running: Option<JobId>,
}

impl Dispatcher {
    pub fn start(mut exec: Box<dyn Executor>) -> Self {
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let (ev_tx, ev_rx) = mpsc::channel::<Event>();
        std::thread::Builder::new()
            .name("export-worker".into())
            .spawn(move || {
                for job in job_rx {
                    let id = job.id;
                    let tx = ev_tx.clone();
                    let mut progress = |s: &str| {
                        let _ = tx.send(Event::Stage(id, s.to_owned()));
                    };
                    // A panicking render must fail one job, not the queue.
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| exec.run(&job, &mut progress)))
                        .unwrap_or_else(|_| Err("internal error while exporting (see log)".into()));
                    if let Err(e) = &result {
                        tracing::warn!("export {id} failed: {e}");
                    }
                    if ev_tx.send(Event::Done(id, result)).is_err() {
                        return;
                    }
                }
            })
            .expect("spawn export worker");
        Dispatcher { tx: job_tx, rx: ev_rx, running: None }
    }

    /// Start the next job if the worker is idle. Returns whether it did.
    pub fn pump(&mut self, queue: &mut JobQueue) -> bool {
        if self.running.is_some() {
            return false;
        }
        let Some(id) = queue.next_dispatchable() else { return false };
        queue.start(id);
        let Some(job) = queue.get(id).cloned() else { return false };
        if self.tx.send(job).is_err() {
            queue.finish(id, Err("export worker stopped".into()));
            return false;
        }
        self.running = Some(id);
        true
    }

    /// Apply finished work to `queue`. Returns whether anything changed.
    pub fn poll(&mut self, queue: &mut JobQueue) -> bool {
        let mut changed = false;
        while let Ok(ev) = self.rx.try_recv() {
            changed = true;
            match ev {
                Event::Stage(id, s) => queue.set_stage(id, s),
                Event::Done(id, r) => {
                    queue.finish(id, r);
                    if self.running == Some(id) {
                        self.running = None;
                    }
                }
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use maple_export::queue::Resubmit;
    use maple_export::{CropRect, Edits, JobState, Mode, OutputSettings, ScopeKind, Session, SourceRef};
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    struct Slow {
        seen: Arc<Mutex<Vec<(JobId, Edits)>>>,
        delay: Duration,
    }

    impl Executor for Slow {
        fn run(&mut self, job: &Job, progress: &mut dyn FnMut(&str)) -> Result<(), String> {
            progress("rendering");
            std::thread::sleep(self.delay);
            self.seen.lock().unwrap().push((job.id, job.edits));
            if job.index == 1 { Err("disk full".into()) } else { Ok(()) }
        }
    }

    fn session(n: usize) -> Session {
        let sources = (0..n)
            .map(|i| SourceRef {
                image_id: i as i64,
                hash: String::new(),
                path: PathBuf::from(format!("/l/{i}.jpg")),
                raw_path: None,
                filename: format!("{i}.jpg"),
                remote: false,
                origin_device: None,
                taken_at: None,
                width: None,
                height: None,
                orientation: 1,
            })
            .collect();
        Session::new("s", 1, "C", ScopeKind::Collection, Mode::Interactive, sources, Edits::default(), OutputSettings::default())
    }

    #[test]
    fn three_crops_queued_while_the_first_runs_keep_their_settings() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut d = Dispatcher::start(Box::new(Slow { seen: seen.clone(), delay: Duration::from_millis(150) }));
        let mut q = JobQueue::default();
        let mut s = session(4);

        let crop = |l: f64| CropRect { left: l, top: 0.0, right: 1.0, bottom: 1.0 };
        let submit = |s: &mut Session, q: &mut JobQueue, i: usize, l: f64| {
            let mut e = s.draft(i).edits;
            e.geometry.crop = crop(l);
            s.set_edits(i, e);
            q.submit(s, i, Resubmit::No, |_| false).unwrap()
        };
        let a = submit(&mut s, &mut q, 0, 0.1);
        assert!(d.pump(&mut q));
        // The "editor" keeps going while job a runs: each submit returns at once.
        let t = Instant::now();
        let b = submit(&mut s, &mut q, 1, 0.2);
        let c = submit(&mut s, &mut q, 2, 0.3);
        let e = submit(&mut s, &mut q, 3, 0.4);
        assert!(t.elapsed() < Duration::from_millis(50), "submission never waits on the worker");
        assert!(!d.pump(&mut q), "one job at a time");
        // Edit drafts after submission: jobs must not see it.
        let mut late = s.draft(2).edits;
        late.geometry.crop = crop(0.9);
        s.set_edits(2, late);

        let deadline = Instant::now() + Duration::from_secs(5);
        while q.counts().active() > 0 && Instant::now() < deadline {
            d.poll(&mut q);
            d.pump(&mut q);
            std::thread::sleep(Duration::from_millis(10));
        }
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.iter().map(|(id, _)| *id).collect::<Vec<_>>(), vec![a, b, c, e], "submission order");
        for ((_, edits), l) in seen.iter().zip([0.1, 0.2, 0.3, 0.4]) {
            assert_eq!(edits.geometry.crop.left, l);
        }
        // One failure does not stop the others.
        assert_eq!(q.get(b).unwrap().state, JobState::Failed);
        assert_eq!(q.counts().saved, 3);
    }

    struct Plain;
    impl Executor for Plain {
        fn run(&mut self, job: &Job, progress: &mut dyn FnMut(&str)) -> Result<(), String> {
            maple_export::export::run_plain(job, &maple_export::export::read_local, progress)
        }
    }

    fn drain(d: &mut Dispatcher, q: &mut JobQueue) {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            d.poll(q);
            d.pump(q);
            if q.counts().active() == 0 || Instant::now() > deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Step 11's check with real files and the real exporter: a removed
    /// source, a destination that refuses writes, a pause, and a restart in
    /// the middle of a write. Each failure stays with its own photo, retry
    /// finishes the rest, and nothing is written twice or left behind.
    #[test]
    #[cfg(unix)]
    fn failures_and_a_restart_mid_write_recover_without_duplicates() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        let (lib, out) = (d.path().join("lib"), d.path().join("out"));
        std::fs::create_dir_all(&lib).unwrap();
        std::fs::create_dir_all(&out).unwrap();
        let sources: Vec<SourceRef> = (0..4)
            .map(|i| {
                let img = image::RgbImage::from_fn(64, 48, |x, y| image::Rgb([x as u8 * 4, y as u8 * 5, i as u8 * 60]));
                let path = lib.join(format!("IMG_{i}.png"));
                img.save(&path).unwrap();
                let bytes = std::fs::read(&path).unwrap();
                SourceRef {
                    image_id: i,
                    hash: maple_export::export::hex(&maple_import::hash_bytes(&bytes)),
                    path,
                    raw_path: None,
                    filename: format!("IMG_{i}.png"),
                    remote: false,
                    origin_device: None,
                    taken_at: None,
                    width: Some(64),
                    height: Some(48),
                    orientation: 1,
                }
            })
            .collect();
        let before: Vec<Vec<u8>> = sources.iter().map(|s| std::fs::read(&s.path).unwrap()).collect();
        let output = OutputSettings { dir: out.clone(), ..OutputSettings::default() };
        let mut s = Session::new("s", 1, "C", ScopeKind::Collection, Mode::Automatic, sources.clone(), Edits::default(), output);
        let mut q = JobQueue::default();
        let ids: Vec<JobId> = (0..4).map(|i| q.submit(&mut s, i, Resubmit::No, |p| p.exists()).unwrap()).collect();
        let mut dsp = Dispatcher::start(Box::new(Plain));

        // Paused: nothing starts.
        q.paused = true;
        assert!(!dsp.pump(&mut q));
        q.paused = false;

        // Photo 0 exports; then the source of 1 disappears and the
        // destination stops accepting writes (as a full disk would).
        assert!(dsp.pump(&mut q));
        while q.get(ids[0]).unwrap().state == JobState::Running {
            dsp.poll(&mut q);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(q.get(ids[0]).unwrap().state, JobState::Saved);
        std::fs::remove_file(&sources[1].path).unwrap();
        std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o555)).unwrap();
        drain(&mut dsp, &mut q);
        std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o755)).unwrap();
        for &i in &ids[1..] {
            assert_eq!(q.get(i).unwrap().state, JobState::Failed, "{i}");
        }
        let err = |i: usize| q.get(ids[i]).unwrap().error.clone().unwrap_or_default();
        assert!(!err(1).is_empty() && err(1) != err(2), "the missing source says so: {:?} / {:?}", err(1), err(2));

        // Restart in the middle of photo 2's write: the job was recorded as
        // running and its scratch file is on disk.
        q.retry_failed();
        q.start(ids[2]);
        let scratch = out.join(".IMG_2.jpg.job-3.maple-tmp");
        std::fs::write(&scratch, b"half a jpeg").unwrap();
        let store = maple_export::store::Store::new(d.path().join("state"));
        store.save_state(&maple_export::store::State { session: Some(s), queue: q }).unwrap();
        drop(dsp);

        let mut state = store.load_state();
        maple_export::export::clean_scratch(&out);
        state.queue.reconcile(|p| p.exists());
        assert!(!scratch.exists(), "scratch cleaned on restart");
        let q2 = &mut state.queue;
        assert_eq!(q2.get(ids[2]).unwrap().state, JobState::Failed);
        assert!(q2.get(ids[2]).unwrap().error.as_deref().unwrap_or("").contains("interrupted"));
        assert_eq!(q2.get(ids[0]).unwrap().state, JobState::Saved, "completed work kept");

        // Retry everything that failed.
        q2.retry_failed();
        let mut dsp = Dispatcher::start(Box::new(Plain));
        drain(&mut dsp, q2);
        let states: Vec<JobState> = ids.iter().map(|&i| q2.get(i).unwrap().state).collect();
        assert_eq!(states, vec![JobState::Saved, JobState::Failed, JobState::Saved, JobState::Saved]);

        let mut names: Vec<String> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names, vec!["IMG_0.jpg", "IMG_2.jpg", "IMG_3.jpg"], "one file per photo, nothing left over");

        // Cancelling pending work never touches what is finished.
        let saved_bytes: Vec<Vec<u8>> = names.iter().map(|n| std::fs::read(out.join(n)).unwrap()).collect();
        let mut sess = state.session.take().unwrap();
        let q2 = &mut state.queue;
        q2.paused = true;
        q2.submit(&mut sess, 0, Resubmit::NewVersion, |p| p.exists()).unwrap();
        q2.submit(&mut sess, 3, Resubmit::NewVersion, |p| p.exists()).unwrap();
        assert_eq!(q2.cancel_pending(), 2);
        q2.paused = false;
        assert!(!dsp.pump(q2), "nothing left to run");
        assert_eq!(q2.counts().saved, 3);
        let after: Vec<Vec<u8>> = names.iter().map(|n| std::fs::read(out.join(n)).unwrap()).collect();
        assert_eq!(after, saved_bytes, "completed files untouched");
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 3);
        for (i, src) in sources.iter().enumerate() {
            if i != 1 {
                assert_eq!(std::fs::read(&src.path).unwrap(), before[i], "source {i} untouched");
            }
        }
    }

    /// Step 12 on real models (GPU; run outside the sandbox):
    /// `cargo test -p maple-ui --lib -- --ignored mixed_batch --nocapture`.
    /// A plain export, Kandinsky at creativity 3 / guard 6, SeedVR2 and
    /// Real-ESRGAN go through one dispatcher and one worker. The worker is
    /// killed during Kandinsky; the rest of the batch carries on with a
    /// fresh worker, and a retry publishes the photo once.
    #[test]
    #[ignore]
    #[cfg(unix)]
    fn mixed_batch_on_real_models_survives_a_killed_worker() {
        use maple_export::worker::WorkerHandle;
        use maple_export::{OutputFormat, SrBackend};

        struct Real(WorkerHandle, PathBuf);
        impl Executor for Real {
            fn run(&mut self, job: &Job, progress: &mut dyn FnMut(&str)) -> Result<(), String> {
                if job.edits.enhancement.needs_worker() {
                    maple_export::worker::run_job(&mut self.0, job, &maple_export::export::read_local, &self.1, progress)
                } else {
                    maple_export::export::run_plain(job, &maple_export::export::read_local, progress)
                }
            }
        }

        let d = tempfile::tempdir().unwrap();
        let (lib, out) = (d.path().join("lib"), d.path().join("out"));
        std::fs::create_dir_all(&lib).unwrap();
        std::fs::create_dir_all(&out).unwrap();
        // A textured scene: soft gradients, edges and fine noise.
        let img = image::RgbImage::from_fn(320, 240, |x, y| {
            let n = ((x.wrapping_mul(2654435761) ^ y.wrapping_mul(40503)) >> 7) % 23;
            let edge = if (x / 40 + y / 30) % 2 == 0 { 40 } else { 0 };
            image::Rgb([(x * 200 / 320 + n + edge).min(255) as u8, (y * 180 / 240 + n) as u8, (120 + edge + n) as u8])
        });
        let sources: Vec<SourceRef> = (0..4)
            .map(|i| {
                let path = lib.join(format!("P{i}.png"));
                img.save(&path).unwrap();
                SourceRef {
                    image_id: i,
                    hash: maple_export::export::hex(&maple_import::hash_bytes(&std::fs::read(&path).unwrap())),
                    path,
                    raw_path: None,
                    filename: format!("P{i}.png"),
                    remote: false,
                    origin_device: None,
                    taken_at: None,
                    width: Some(320),
                    height: Some(240),
                    orientation: 1,
                }
            })
            .collect();
        // A fifth, full-size photo: 1600×1200 → 3200×2400 through Kandinsky.
        let mut sources = sources;
        let big = image::imageops::resize(&img, 1600, 1200, image::imageops::FilterType::Triangle);
        let big_path = lib.join("BIG.png");
        big.save(&big_path).unwrap();
        sources.push(SourceRef {
            image_id: 9,
            hash: maple_export::export::hex(&maple_import::hash_bytes(&std::fs::read(&big_path).unwrap())),
            path: big_path,
            raw_path: None,
            filename: "BIG.png".into(),
            remote: false,
            origin_device: None,
            taken_at: None,
            width: Some(1600),
            height: Some(1200),
            orientation: 1,
        });
        let output = OutputSettings { dir: out.clone(), format: OutputFormat::Png, ..OutputSettings::default() };
        let mut s = Session::new("s", 1, "C", ScopeKind::Collection, Mode::Interactive, sources, Edits::default(), output);
        {
            let mut e = Edits::default();
            e.size.scale = 2.0;
            e.enhancement.backend = SrBackend::Kandinsky;
            s.set_edits(4, e);
        }

        // The editor's preview path, timed before and during the GPU work:
        // a 12 MP photo framed into a 1200 × 900 view.
        use crate::export::preview::{Loader, PreviewService, Reply, Request};
        let photo = image::DynamicImage::ImageRgb8(image::imageops::resize(&img, 4000, 3000, image::imageops::FilterType::Nearest));
        let loader: Loader = Arc::new(move |_| Ok(photo.clone()));
        let (ptx, prx) = std::sync::mpsc::channel();
        let pv = PreviewService::start(loader, move |r| {
            let _ = ptx.send(r);
        });
        let mut pseq = 0u64;
        let mut time_preview = |angle: f64| -> Duration {
            pseq += 1;
            let mut g = maple_export::Geometry::default();
            g.angle_deg = angle;
            let t = Instant::now();
            pv.request(Request {
                seq: pseq,
                index: 0,
                source: s_src(),
                geometry: g,
                adjustments: Some(Default::default()),
                view: Some((maple_export::render::View { x0: 0.0, y0: 0.0, x1: 4000.0, y1: 3000.0 }, 1200, 900, false)),
                preload: None,
            });
            loop {
                match prx.recv_timeout(Duration::from_secs(30)).expect("preview answered") {
                    Reply::Rendered { seq, .. } if seq == pseq => return t.elapsed(),
                    _ => {}
                }
            }
        };
        time_preview(0.0); // decode once
        let baseline = (0..5).map(|i| time_preview(i as f64)).max().unwrap();
        eprintln!("preview baseline: {baseline:?}");
        for (i, backend) in [SrBackend::Off, SrBackend::Kandinsky, SrBackend::SeedVr2, SrBackend::RealEsrgan].into_iter().enumerate() {
            let mut e = Edits::default();
            e.size.scale = 2.0;
            e.geometry.angle_deg = 2.0;
            e.adjustments.contrast = 10.0;
            e.enhancement.backend = backend;
            e.enhancement.denoise = if i == 3 { 0.5 } else { 0.0 };
            s.set_edits(i, e);
        }
        assert_eq!(s.draft(1).edits.enhancement.kandinsky.creativity, 3);
        assert_eq!(s.draft(1).edits.enhancement.kandinsky.guard, 6.0);

        let pidfile = d.path().join("worker.pid");
        let env = maple_export::enhance_env::EnhanceEnv::locate(None).expect("scripts/enhance with its .venv");
        let worker = WorkerHandle::new(Some(env), d.path().join("worker.log"))
            .with_var("MAPLE_WORKER_PIDFILE", pidfile.to_str().unwrap());
        let mut dsp = Dispatcher::start(Box::new(Real(worker, d.path().join("work"))));
        let mut q = JobQueue::default();
        let ids: Vec<JobId> = (0..5).map(|i| q.submit(&mut s, i, Resubmit::No, |p| p.exists()).unwrap()).collect();

        let t0 = Instant::now();
        let mut during: Vec<Duration> = Vec::new();
        let mut killed = false;
        let mut last = String::new();
        let deadline = Instant::now() + Duration::from_secs(1800);
        while q.counts().active() > 0 && Instant::now() < deadline {
            d_poll(&mut dsp, &mut q);
            let j = q.get(ids[1]).unwrap();
            let line = format!("{:?}", q.jobs().iter().map(|j| (j.state, j.stage.clone())).collect::<Vec<_>>());
            if line != last {
                eprintln!("{:>6.1}s {line}", t0.elapsed().as_secs_f32());
                last = line;
            }
            let big_job = q.get(ids[4]).unwrap();
            if during.len() < 10 && big_job.state == JobState::Running && big_job.stage.as_deref().is_some_and(|s| s.starts_with("upscaling")) {
                during.push(time_preview(during.len() as f64 * 0.5));
            }
            if !killed && j.state == JobState::Running && j.stage.as_deref().is_some_and(|s| s.starts_with("upscaling")) {
                // Let it get into the model, then kill exactly this worker.
                std::thread::sleep(Duration::from_secs(3));
                let pid = std::fs::read_to_string(&pidfile).unwrap();
                eprintln!("killing worker {pid}");
                std::process::Command::new("kill").args(["-9", pid.trim()]).status().unwrap();
                killed = true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(killed, "never saw Kandinsky running");
        let states: Vec<_> = ids.iter().map(|&i| q.get(i).unwrap().state).collect();
        eprintln!("after the kill: {states:?} {:?}", q.get(ids[1]).unwrap().error);
        assert_eq!(states, vec![JobState::Saved, JobState::Failed, JobState::Saved, JobState::Saved, JobState::Saved], "{:?}", q.jobs().iter().map(|j| &j.error).collect::<Vec<_>>());
        let worst = during.iter().max().copied().unwrap_or_default();
        eprintln!("preview during the full-size Kandinsky job: {} renders, worst {worst:?} (baseline {baseline:?})", during.len());
        assert!(during.len() >= 3, "the big job finished before previews could be timed");
        assert!(worst < baseline * 3 + Duration::from_millis(100), "editing slowed by the GPU job: {worst:?} vs {baseline:?}");
        assert_eq!(image::image_dimensions(out.join("BIG.png")).unwrap(), (3200, 2400));
        assert!(!q.get(ids[1]).unwrap().destination.exists(), "no partial output");

        q.retry_failed();
        let deadline = Instant::now() + Duration::from_secs(1800);
        while q.counts().active() > 0 && Instant::now() < deadline {
            d_poll(&mut dsp, &mut q);
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(q.get(ids[1]).unwrap().state, JobState::Saved, "{:?}", q.get(ids[1]).unwrap().error);
        let mut names: Vec<String> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names, vec!["BIG.png", "P0.png", "P1.png", "P2.png", "P3.png"]);
        let names: Vec<String> = names.into_iter().filter(|n| n != "BIG.png").collect();
        let dims: Vec<_> = names.iter().map(|n| image::image_dimensions(out.join(n)).unwrap()).collect();
        eprintln!("outputs {dims:?} in {:.0}s", t0.elapsed().as_secs_f32());
        assert!(dims.windows(2).all(|w| w[0] == w[1]), "every backend produced the same size: {dims:?}");
        let keep = std::env::var_os("MAPLE_KEEP_BATCH").map(PathBuf::from);
        if let Some(k) = keep {
            let _ = std::fs::create_dir_all(&k);
            for n in &names {
                std::fs::copy(out.join(n), k.join(n)).unwrap();
            }
        }
    }

    fn s_src() -> SourceRef {
        SourceRef {
            image_id: 0,
            hash: String::new(),
            path: PathBuf::from("/preview/only.png"),
            raw_path: None,
            filename: "only.png".into(),
            remote: false,
            origin_device: None,
            taken_at: None,
            width: None,
            height: None,
            orientation: 1,
        }
    }

    fn d_poll(d: &mut Dispatcher, q: &mut JobQueue) {
        d.poll(q);
        d.pump(q);
    }
}
