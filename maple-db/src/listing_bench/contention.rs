//! Compare identical amounts of database work, first serially and then
//! competing for the application mutex. See docs/performance.md for scope.

use super::seeded_db;
use crate::{Database, SearchOrder, SearchQuery, lock_db};
use std::path::Path;
use std::sync::{Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const LIBRARY: usize = 50_000;
const PAGE: usize = 300; // maple-ui/src/paging.rs
const BATCH: usize = 20; // maple-db/src/hasher.rs
const ROUNDS: usize = 100;
const ALGORITHM: &str = "bench:synthetic";

// Record after releasing the guard so collecting timings can't stall peers.
struct Call {
    requested: Instant,
    acquired: Instant,
    released: Instant,
}

#[derive(Default)]
struct Samples(Vec<Call>);

impl Samples {
    fn measure<T>(&mut self, db: &Mutex<Database>, operation: impl FnOnce(&Database) -> T) -> T {
        let requested = Instant::now();
        let guard = lock_db(db);
        let acquired = Instant::now();
        let result = operation(&guard);
        drop(guard);
        let released = Instant::now();
        self.0.push(Call {
            requested,
            acquired,
            released,
        });
        result
    }

    fn report(&self, name: &str) {
        eprintln!("{name} ({} calls)", self.0.len());
        distribution("wait", self.0.iter().map(|c| c.acquired - c.requested));
        distribution("hold", self.0.iter().map(|c| c.released - c.acquired));
        distribution("total", self.0.iter().map(|c| c.released - c.requested));
    }
}

fn distribution(name: &str, values: impl Iterator<Item = Duration>) {
    let mut times: Vec<_> = values.collect();
    times.sort_unstable();
    let ms = |p: usize| times[(p * times.len()).div_ceil(100) - 1].as_secs_f64() * 1000.0;
    eprintln!(
        "  {name:<10} p50 {:8.4}  p95 {:8.4}  p99 {:8.4}  max {:8.4} ms",
        ms(50),
        ms(95),
        ms(99),
        ms(100)
    );
}

fn register(db: &Mutex<Database>, root: &Path, round: usize, calls: &mut Samples) {
    for index in round * BATCH..(round + 1) * BATCH {
        let path = root.join(format!("import-{index}.jpg"));
        let hash = blake3::hash(&index.to_le_bytes());
        calls
            .measure(db, |db| {
                db.register_import(&path, hash.as_bytes(), 4_000_000, None)
            })
            .unwrap();
    }
}

fn embed(db: &Mutex<Database>, polls: &mut Samples, writes: &mut Samples) {
    let rows = polls
        .measure(db, |db| db.images_without_hash(ALGORITHM, BATCH))
        .unwrap();
    assert_eq!(rows.len(), BATCH);
    for (id, _, _) in rows {
        // Model-free storage load. Never open the seed rows' placeholder paths.
        let blob = [0u8; 384 * 4];
        writes
            .measure(db, |db| db.insert_image_hash(id, ALGORITHM, &blob))
            .unwrap();
    }
}

fn page(db: &Mutex<Database>, round: usize, calls: &mut Samples) -> Duration {
    let offset = (round % (ROUNDS / 2)) * PAGE;
    let order = if round < ROUNDS / 2 {
        SearchOrder::AddedDesc
    } else {
        SearchOrder::TakenDesc
    };
    let query = SearchQuery::default()
        .with_limit(PAGE)
        .with_offset(offset)
        .with_order(order);
    let (rows, query_time) = calls.measure(db, |db| {
        let start = Instant::now();
        let rows = db.search_images(&query).unwrap();
        let query_time = start.elapsed();
        if offset == 0 {
            db.count_images(&query).unwrap();
        }
        (rows, query_time)
    });
    assert_eq!(rows.len(), PAGE);
    query_time
}

fn memory(label: &str) {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status
            .lines()
            .filter(|s| s.starts_with("VmRSS:") || s.starts_with("VmHWM:"))
        {
            eprintln!("{label} {line}");
        }
    }
}

fn run(concurrent: bool) {
    let (dir, db) = seeded_db(LIBRARY);
    let db = Mutex::new(db);
    let mut pages = Samples::default();
    let mut registrations = Samples::default();
    let mut polls = Samples::default();
    let mut writes = Samples::default();
    let mut query_times = Vec::new();
    let mut active = Duration::ZERO;
    let mut worker_times = Vec::new();
    memory("seeded");

    for round in 0..ROUNDS {
        if concurrent {
            // Start the three jobs together. A fresh scope per burst ensures
            // a failed DB call can't strand another thread at the next barrier.
            let start = Barrier::new(3);
            thread::scope(|scope| {
                scope.spawn(|| {
                    start.wait();
                    register(&db, dir.path(), round, &mut registrations);
                });
                scope.spawn(|| {
                    start.wait();
                    embed(&db, &mut polls, &mut writes);
                });
                start.wait();
                query_times.push(page(&db, round, &mut pages));
            });
        } else {
            query_times.push(page(&db, round, &mut pages));
            register(&db, dir.path(), round, &mut registrations);
            embed(&db, &mut polls, &mut writes);
        }

        // Exclude thread startup and teardown from database throughput.
        let read = pages.0.last().unwrap();
        let first_import = &registrations.0[round * BATCH];
        let last_import = registrations.0.last().unwrap();
        let poll = polls.0.last().unwrap();
        let last_write = writes.0.last().unwrap();
        let first = read
            .requested
            .min(first_import.requested)
            .min(poll.requested);
        let last = read
            .released
            .max(last_import.released)
            .max(last_write.released);
        active += last - first;
        worker_times.push(last_write.released - poll.requested);
    }

    memory("finished");
    let completed = BATCH * ROUNDS;
    let db = db.into_inner().unwrap();
    assert_eq!(db.count().unwrap(), (LIBRARY + completed) as u64);
    let stored: i64 = db
        .conn
        .query_row(
            "SELECT COUNT(*) FROM image_hashes WHERE algorithm = ?1",
            [ALGORITHM],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(stored, completed as i64);
    pages.report("page");
    distribution("search", query_times.into_iter());
    registrations.report("register");
    polls.report("poll");
    writes.report("embedding write");
    let worker_time: Duration = worker_times.iter().sum();
    distribution("worker batch", worker_times.into_iter());
    eprintln!(
        "active {:.3}s, {:.1} registrations/s, {:.1} embeddings/s during worker batches",
        active.as_secs_f64(),
        completed as f64 / active.as_secs_f64(),
        completed as f64 / worker_time.as_secs_f64()
    );
}

#[test]
#[ignore = "opt-in synthetic contention benchmark"]
fn scroll_import_contention() {
    eprintln!(
        "library={LIBRARY} page={PAGE} batch={BATCH} rounds={ROUNDS} debug_assertions={}",
        cfg!(debug_assertions)
    );
    for concurrent in [false, true] {
        eprintln!(
            "=== {} ===",
            if concurrent { "concurrent" } else { "serial" }
        );
        run(concurrent);
    }
}
