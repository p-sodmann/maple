# Maple architecture improvement plan

Work in small changes that can be tested independently. Start with failure cases that affect user files or replicated state. Keep the existing Slint frontend and SQLite storage.

## 1. Protect library consistency

- [x] Preserve each selected group's requested paths until copy completion. Record import history and clear selection and tags only when every requested file arrived. Test mixed failures, partial pairs and RAW-only filtering.
- [x] Stop a scan before reconciliation if reading the local path snapshot fails, including a single row decoding error. Test with an unreadable row and a new file.
- [x] Make retries of partial copies idempotent within a scan for the same destination and naming templates. Retain the successful destinations and retry missing files only. Verify one display row and its correct RAW companion after retry. Report database insertion failures separately from file copy results.
- [x] Make tombstones and local deletes share one SQLite transaction. Start with collections and memberships, then cover faces, stacks, descriptions and repairs. Use an aborting SQLite trigger to verify rollback of parent and child tombstones. Run the sync loopback tests.
- [x] Extend partial-copy recovery across rescans and restarts. Verify previous files against their sources, preserve receipts until import history is saved, and test the scanner discovering a lone RAW before its display is retried.
- [x] Serialize scans and restructures on each shared library handle. Test both orderings by stopping after the path snapshot and after a rename. Keep the database mutex free while waiting and verify another library can scan independently.
- [x] Persist move intent before restructuring. Report database failures separately, and test restart after moving a file but before updating its path. Preserve image identity and both companion paths.

## 2. Separate application workflows from Slint

- [x] Extract the copy plan, outcomes and import session transitions into UI-independent code. Drive them with stable photo identities. Test selection changes, cancellation and window closure during a copy.
- [x] Move import registration, tag assignment and imported history to the copy worker. Keep filesystem reads outside the database mutex.
- [x] Introduce maple-app by moving the first complete workflow and its service tests. Keep Slint callbacks and model updates in maple-ui.
- [x] Centralize collection membership changes and refresh each affected cover once per batch. Verify equivalent outcomes for import, manual edits and sync.
- [x] Propagate Library and People query errors. Preserve existing rows on failed refreshes and offer Retry. Distinguish an unreadable restructure plan from an empty plan.
- [x] Extend query error reporting to collection listings, the face-tagging queue and detail popups.

## 3. Bound background work and refine crate boundaries

- [x] Measure UI latency, outstanding reads, memory and lock wait times during imports and scrolling. Establish a repeatable baseline before changing connection management. The [performance baseline](performance.md) contains the database contention benchmark and a measured Slint run with local JPEGs. Use `MAPLE_PERF=1` for the separate physical-card and desktop-renderer check.
- [x] Add explicit worker ownership, cancellation and concurrency limits. Test repeated stalled device reads and shutdown while jobs are active.
- [x] Separate inference from persistence in maple-embed. Check CPU and GPU feature builds independently. Review unused crate stubs and split database modules by responsibility as workflows move. Inference moved from `maple-db/src/models` to maple-embed, which alone depends on `ort`. Each crate passes `cargo check` with `cpu`, `gpu` and, for maple-embed, neither. The unused maple-cluster and maple-tournament stubs were removed. Listing, stack and description queries moved out of `maple-db/src/lib.rs` into their own modules.

Follow-up work on sync availability and RAW hashes is in the [sync gaps plan](sync-gaps-plan.md).

## Recovery behavior

Schema version 21 adds two local tables. The move journal tracks each image and both sides of each move. On open, Maple uses the actual paths when each file has one clear location. If a move stopped between pair members, reapplying the naming template can finish it. If both copies exist or neither path is available, the move stays pending and the scanner skips the affected paths. Review the files before resolving these cases manually.

Import receipts use the source path, destination root and naming templates. Retry with the same settings to reuse files after content verification. A recovered move updates these receipts in the same transaction as the image paths. Maple leaves a standalone RAW with user decisions intact if attaching it as a companion would discard those decisions.

## Verification

Run the affected crate tests for each change and `cargo test --workspace --locked` before merging. The sync integration suite needs local loopback sockets. Use temporary libraries for failure injection. Record manual checks separately for real devices, UI responsiveness and model-dependent tests.
