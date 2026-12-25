# Performance baseline

Measure before changing connection management (architecture plan, section 3).

## Database contention benchmark

```sh
cargo test --release -p maple-db --locked -- --ignored --nocapture scroll_import_contention
```

`maple-db/src/listing_bench/contention.rs` seeds a 50,000-photo library and runs 100 rounds. Each round does three jobs:

- one library page (300 rows, the UI's page size; the first page also runs the count query)
- 20 import registrations
- one embedding batch: a poll for 20 images, then 20 writes, with no model

The jobs run first one after another, then on three threads that start together on one `Mutex<Database>`. Each call records its wait for the mutex, how long it holds the mutex, and the total. Memory is read from `/proc/self/status` and is only reported on Linux.

The benchmark covers the database layer only. It does not measure UI frame latency, outstanding thumbnail or device reads, or file I/O during real imports. Record those separately as manual checks against the app.

### Baseline, 2026-12-14

Release build on an AMD Ryzen 9 9950X3D (32 threads), Linux, temporary library on local disk. All times are in ms.

| Call | Mode | Wait p50 / p99 / max | Hold p50 / p99 | Total p99 |
|---|---|---|---|---|
| Page (300 rows) | serial | 0 / 0 / 0 | 2.84 / 6.22 | 6.22 |
| Page (300 rows) | concurrent | 0.84 / 1.91 / 2.12 | 3.06 / 7.04 | 8.84 |
| Register | serial | 0 / 0 / 0 | 0.028 / 0.24 | 0.24 |
| Register | concurrent | 0 / 4.50 / 7.62 | 0.028 / 0.22 | 4.59 |
| Embedding poll | concurrent | 0 / 2.93 / 3.23 | 0.48 / 1.28 | 3.23 |
| Embedding write | concurrent | 0 / 0 / 4.27 | 0.011 / 0.034 | 0.20 |

| Mode | Registrations/s | Embeddings/s in worker batches | Peak RSS |
|---|---|---|---|
| Serial | 4,661 | 30,015 | 15.6 MB |
| Concurrent | 4,293 | 18,551 | 16.0 MB |

How to read it:

- Contention adds about 1 ms to a page's median and about 2.6 ms to its p99. Page reads are dominated by the query itself (`search` p99 is 7.0 ms), not by waiting for the mutex.
- A registration waits up to 7.6 ms. That is roughly one page query, the longest hold in the mix.
- Throughput falls by 8% for registrations and 38% for embeddings. The embedding worker is the one that yields most often.
- At this scale no figure comes near a 16 ms frame. Before splitting connections, measure UI latency during a real card import. The cost may come from file reads, decoding or the event loop rather than from SQLite.

When re-measuring, use the same machine and build profile. Compare p99 and max, since medians hide contention.

## Interactive baseline

On Linux with Python 3.9+ and Pillow 9.1+, build the release binary and start it
with a fresh fixture. Keep the environment overrides on the Maple command so
settings, the database, thumbnails and copies stay inside the temporary tree.

```sh
cargo build --release --locked -p maple
fixture=$(python3 scripts/perf-fixture.py) || exit 1
echo "$fixture"
XDG_CONFIG_HOME="$fixture/config" XDG_DATA_HOME="$fixture/data" \
  XDG_CACHE_HOME="$fixture/cache" MAPLE_PERF=1 RUST_LOG=info \
  target/release/maple
```

The fixture contains 1,000 library and 500 source JPEGs at 1600 × 1064.
Allow about 1.2 GiB plus caches. The temporary directory remains for
inspection after exit. Generate a fresh one for a cold Maple cache.

With `MAPLE_PERF=1`, look for `maple::perf` at info level every five seconds.

- A 16 ms Slint timer records how late each callback arrives relative to the
  previous callback plus 16 ms. Each interval reports the tick count and
  nearest-rank p50, p99 and maximum lateness in microseconds. A stall counts
  once even if it spans many ticks. This measures event-loop responsiveness.
  It includes OS scheduling and rendering delays and cannot measure the time
  from input to a displayed frame.
- For each read group, `active` is a snapshot at report time. `peak` and
  `started` are cumulative since launch. Subtract consecutive starts for
  interval volume. Peaks capture even short overlaps between reports.
  A job stays active until its worker finishes, including after a timeout.
- Library jobs cover grid tile loads (including cache hits and fills) and
  local or remote detail loads through decode. Import jobs cover source scan
  and preview reads, device transfers, copy metadata, source verification
  and streaming copies. Nested reads count once. Counts exclude queued work,
  directory enumeration and background library indexing.
- Linux reports current process RSS in KiB at the end of each interval.
  Short-lived memory spikes may fall between samples.

### Local UI run, 2026-12-15

Release build on the Ryzen 9 9950X3D above, Linux tmpfs, Xvfb 1600 × 1000
at scale 1, default 1280 × 820 main window, `LIBGL_ALWAYS_SOFTWARE=1`.
The UI was driven with xdotool on a dedicated display.

1. Wait for All Photos to show 1,000 photos. The first scanner pass starts
   about a minute after launch. Allow five more seconds for thumbnails.
2. With the pointer over the grid, scroll down 240 wheel steps 50 ms apart.
3. Choose Import → Pictures Library. Verify that the path is the fixture's
   `source` folder, then click Start Scan. Wait for 500 photos.
4. With Tournament off, press X then Right 100 times (25 ms key delay).
   Click Copy Selected with the default JPG + RAW setting. Wait for the
   next report and verify 100 copies and 1,100 library records.

Each row represents one five-second interval containing the indicated event.
The scroll row is the interval that loaded page two. The read columns are
jobs started **during that interval**. Timings include other UI work in the
same interval, so they cannot isolate the cost of a single operation.

| Event | Ticks | Late p50 / p99 / max (ms) | Library starts | Import starts | End RSS (KiB) |
|---|---:|---:|---:|---:|---:|
| Initial page after scan | 308 | 0.021 / 0.085 / 239.072 | 300 | 0 | 399860 |
| Scroll into next page | 307 | 0.025 / 4.004 / 57.611 | 300 | 0 | 489760 |
| Open import and scan | 298 | 0.025 / 28.386 / 85.390 | 0 | 506 | 535880 |
| Step through previews (first interval) | 312 | 0.027 / 1.222 / 1.771 | 0 | 80 | 575544 |
| Copy and refresh | 311 | 0.030 / 0.939 / 13.927 | 364 | 200 | 619724 |

Peak concurrent jobs were 31 library and 2 import. Both active counts were
zero at each listed report. All 100 destination files matched their sources
byte for byte. The next scanner pass found 1,100 groups and inserted zero
rows. The large initial delay appears only in the maximum. Keep that column
when comparing runs.

An earlier run reached 34 concurrent library loads on the first page.
Dividing 300 tiles by 32 and rounding down gave 9 tiles per worker and
launched 34 workers. Rounding up gives 10 tiles per worker. The repeat run
above reached 30 concurrent loads through page two and 31 during refresh.
The worker limit applies to a single batch. Concurrent batches and detail
loads can overlap.

Repeat with a physical card and the normal desktop renderer before drawing
conclusions about device latency or changing SQLite connection management.
Use a scratch card because Maple can write import history and previews to
the source. Record the medium, image sizes, renderer and cache state.
