//! Read locally-changed rows for shipping to a peer.
//!
//! A pull is "everything with `rev >` the watermark you last acknowledged".
//! Because `rev` comes from a monotonic clock shared by every table, one
//! watermark per peer covers the whole library.
//!
//! # Why batches end on a whole `rev` group
//!
//! Several writes stamp many rows with a *single* `rev`: the stacker's bulk
//! `UPDATE images SET stack_id = NULL`, and `clear_all_ai_descriptions`,
//! which can tombstone an entire table at one stamp. A naive `LIMIT n` would
//! cut such a group in half, and the receiver — having acknowledged the
//! watermark — would never ask for the remainder.
//!
//! So the batch boundary is chosen as a *rev value*, not a row count: take
//! the first `max_revs` distinct stamps above the watermark and ship every
//! row at or below the last of them. A batch can therefore exceed `max_revs`
//! rows, which is the point — a stamp group is atomic.

use std::collections::HashSet;

use rusqlite::{params, OptionalExtension, Row};

use super::wire::{
    AiDescriptionRow, CollectionImageRow, CollectionRow, Entity, FaceRow, GuidAlias, HoldingRow,
    HoldingState, ImageRow, PersonRow, StackRow, Stamp, SyncBatch, SyncRow, Tombstone,
};
use crate::Database;

/// Default number of distinct stamps per batch.
pub const DEFAULT_MAX_REVS: usize = 500;

/// Upper bound on `max_revs`; see the clamp in [`Database::collect_changes`].
pub const MAX_REVS_LIMIT: usize = 1_000_000;

impl Database {
    /// Collect every replicated change with `rev > since`, up to a boundary
    /// that never splits a stamp group.
    ///
    /// The returned [`SyncBatch::next_rev`] is the peer's new watermark: the
    /// batch is complete for every stamp at or below it.
    pub fn collect_changes(&self, since: i64, max_revs: usize) -> anyhow::Result<SyncBatch> {
        // Clamped, not just floored: `max_revs` becomes a SQL `OFFSET`, and a
        // caller passing `usize::MAX` to mean "everything" would otherwise
        // wrap to a negative offset, which SQLite reads as zero — quietly
        // returning the *first* stamp instead of all of them.
        let ceiling = self.batch_ceiling(since, max_revs.clamp(1, MAX_REVS_LIMIT))?;
        if ceiling <= since {
            return Ok(SyncBatch {
                next_rev: since,
                ..Default::default()
            });
        }

        // A failed decode must fail the whole window. Skipping even one row
        // would let the peer acknowledge a revision it never received.
        let mut rows = Vec::new();
        rows.extend(self.collect_images(since, ceiling)?);
        rows.extend(self.collect_stacks(since, ceiling)?);
        rows.extend(self.collect_persons(since, ceiling)?);
        rows.extend(self.collect_collections(since, ceiling)?);
        rows.extend(self.collect_ai_descriptions(since, ceiling)?);
        rows.extend(self.collect_faces(since, ceiling)?);
        rows.extend(self.collect_collection_images(since, ceiling)?);
        rows.extend(self.collect_holdings(since, ceiling)?);
        self.backfill_parents(&mut rows)?;

        Ok(SyncBatch {
            rows,
            tombstones: self.collect_tombstones(since, ceiling)?,
            aliases: self.collect_aliases(since, ceiling)?,
            next_rev: ceiling,
        })
    }

    /// Include the targets of every link, even when a later edit moved the
    /// target out of this window. A nullable link to an unseen target would
    /// otherwise become NULL forever. Walk the growing list iteratively so
    /// nested collections and image → stack → cover cycles are safe.
    fn backfill_parents(&self, rows: &mut Vec<SyncRow>) -> anyhow::Result<()> {
        let mut present: HashSet<_> = rows.iter().map(|r| r.guid().to_owned()).collect();
        // The receiver reconciles by hash only when a batch contains a
        // single image with that hash. Include one other identity if the
        // sender has duplicates, even on one-revision pages. One indexed
        // probe per distinct hash also covers images added by backfill.
        let mut checked_hashes = HashSet::new();
        let mut sibling = self.conn.prepare_cached(
            "SELECT guid FROM images WHERE hash = ?1 AND guid IS NOT ?2 ORDER BY id LIMIT 1",
        )?;
        let mut index = 0;
        while index < rows.len() {
            let mut extra = Vec::new();
            let mut include = |entity: Entity, guid: &str| -> anyhow::Result<()> {
                if !present.insert(guid.to_owned()) {
                    return Ok(());
                }
                let row = match entity {
                    Entity::Image => self.image_row_by_guid(guid)?,
                    Entity::Collection => self.collection_row_by_guid(guid)?,
                    Entity::Stack => self.conn.query_row(
                        "SELECT s.guid, s.rev, s.rev_dev, s.created_at, c.guid
                         FROM stacks s LEFT JOIN images c ON c.id = s.cover_image_id
                         WHERE s.guid = ?1", [guid], stack_row,
                    ).optional()?,
                    Entity::Person => self.conn.query_row(
                        "SELECT guid, rev, rev_dev, name, created_at FROM persons WHERE guid = ?1",
                        [guid], person_row,
                    ).optional()?,
                    _ => unreachable!("only link targets are requested"),
                };
                extra.push(row.ok_or_else(|| anyhow::anyhow!("missing {} {guid}", entity.table()))?);
                Ok(())
            };
            match &rows[index] {
                SyncRow::AiDescription(r) => include(Entity::Image, &r.image_guid)?,
                SyncRow::ImageHolding(r) => include(Entity::Image, &r.image_guid)?,
                SyncRow::FaceDetection(r) => {
                    include(Entity::Image, &r.image_guid)?;
                    if let Some(person) = &r.person_guid {
                        include(Entity::Person, person)?;
                    }
                }
                SyncRow::CollectionImage(r) => {
                    include(Entity::Image, &r.image_guid)?;
                    include(Entity::Collection, &r.collection_guid)?;
                }
                SyncRow::Image(r) => {
                    if checked_hashes.insert(r.hash) {
                        let other: Option<String> = sibling
                            .query_row(params![r.hash.as_slice(), r.guid], |row| row.get(0))
                            .optional()?;
                        if let Some(guid) = other {
                            include(Entity::Image, &guid)?;
                        }
                    }
                    if let Some(stack) = &r.stack_guid {
                        include(Entity::Stack, stack)?;
                    }
                }
                SyncRow::Stack(r) => {
                    if let Some(cover) = &r.cover_image_guid {
                        include(Entity::Image, cover)?;
                    }
                }
                SyncRow::Collection(r) => {
                    if let Some(parent) = &r.parent_guid {
                        include(Entity::Collection, parent)?;
                    }
                }
                SyncRow::Person(_) => {}
            }
            rows.extend(extra);
            index += 1;
        }
        Ok(())
    }

    fn image_row_by_guid(&self, guid: &str) -> anyhow::Result<Option<SyncRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT i.guid, i.rev, i.rev_dev, i.hash, i.orientation, i.taken_at,
                    i.make, i.model, i.lens, i.focal_length, i.aperture, i.iso,
                    i.width, i.height, s.guid, i.path, i.file_size, i.raw_path, i.raw_hash
             FROM images i
             LEFT JOIN stacks s ON s.id = i.stack_id
             WHERE i.guid = ?1",
        )?;
        Ok(stmt.query_row(params![guid], image_row).optional()?)
    }

    fn collection_row_by_guid(&self, guid: &str) -> anyhow::Result<Option<SyncRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT c.guid, c.rev, c.rev_dev, c.name, c.color, c.created_at, p.guid
             FROM collections c
             LEFT JOIN collections p ON p.id = c.parent_id
             WHERE c.guid = ?1",
        )?;
        Ok(stmt.query_row(params![guid], collection_row).optional()?)
    }

    fn collect_aliases(&self, since: i64, ceiling: i64) -> anyhow::Result<Vec<GuidAlias>> {
        let mut stmt = self.conn.prepare(
            "SELECT alias, guid, rev, rev_dev FROM sync_guid_aliases
             WHERE rev > ?1 AND rev <= ?2 ORDER BY rev",
        )?;
        let rows = stmt
            .query_map(params![since, ceiling], |r| {
                Ok(GuidAlias {
                    alias: r.get(0)?,
                    guid: r.get(1)?,
                    stamp: Stamp::new(r.get::<_, i64>(2)?, r.get::<_, String>(3)?),
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// The highest stamp this batch may include: the `max_revs`-th distinct
    /// stamp above `since`, or the global maximum when fewer exist.
    fn batch_ceiling(&self, since: i64, max_revs: usize) -> anyhow::Result<i64> {
        let union = SOURCES
            .iter()
            .map(|t| format!("SELECT DISTINCT rev FROM {t} WHERE rev > ?1"))
            .collect::<Vec<_>>()
            .join(" UNION ");

        // OFFSET max_revs - 1 lands on the last stamp we are willing to take.
        let nth: Option<i64> = self
            .conn
            .query_row(
                &format!("SELECT rev FROM ({union}) ORDER BY rev LIMIT 1 OFFSET ?2"),
                params![since, (max_revs - 1) as i64],
                |r| r.get(0),
            )
            .optional()?;

        if let Some(rev) = nth {
            return Ok(rev);
        }
        // Fewer than `max_revs` distinct stamps pending — take everything.
        let max: Option<i64> = self.conn.query_row(
            &format!("SELECT MAX(rev) FROM ({union})"),
            params![since],
            |r| r.get(0),
        )?;
        Ok(max.unwrap_or(since))
    }

    fn collect_images(&self, since: i64, ceiling: i64) -> anyhow::Result<Vec<SyncRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT i.guid, i.rev, i.rev_dev, i.hash, i.orientation, i.taken_at,
                    i.make, i.model, i.lens, i.focal_length, i.aperture, i.iso,
                    i.width, i.height, s.guid, i.path, i.file_size, i.raw_path, i.raw_hash
             FROM images i
             LEFT JOIN stacks s ON s.id = i.stack_id
             WHERE i.rev > ?1 AND i.rev <= ?2
             ORDER BY i.rev",
        )?;
        let rows = stmt
            .query_map(params![since, ceiling], image_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn collect_stacks(&self, since: i64, ceiling: i64) -> anyhow::Result<Vec<SyncRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT s.guid, s.rev, s.rev_dev, s.created_at, c.guid
             FROM stacks s
             LEFT JOIN images c ON c.id = s.cover_image_id
             WHERE s.rev > ?1 AND s.rev <= ?2
             ORDER BY s.rev",
        )?;
        let rows = stmt
            .query_map(params![since, ceiling], stack_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn collect_persons(&self, since: i64, ceiling: i64) -> anyhow::Result<Vec<SyncRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT guid, rev, rev_dev, name, created_at
             FROM persons
             WHERE rev > ?1 AND rev <= ?2
             ORDER BY rev",
        )?;
        let rows = stmt
            .query_map(params![since, ceiling], person_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn collect_collections(&self, since: i64, ceiling: i64) -> anyhow::Result<Vec<SyncRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT c.guid, c.rev, c.rev_dev, c.name, c.color, c.created_at, p.guid
             FROM collections c
             LEFT JOIN collections p ON p.id = c.parent_id
             WHERE c.rev > ?1 AND c.rev <= ?2
             ORDER BY c.rev",
        )?;
        let rows = stmt
            .query_map(params![since, ceiling], collection_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn collect_ai_descriptions(&self, since: i64, ceiling: i64) -> anyhow::Result<Vec<SyncRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT a.guid, a.rev, a.rev_dev, i.guid, a.model_id, a.description, a.created_at
             FROM ai_descriptions a
             LEFT JOIN images i ON i.id = a.image_id
             WHERE a.rev > ?1 AND a.rev <= ?2
             ORDER BY a.rev",
        )?;
        let rows = stmt
            .query_map(params![since, ceiling], |r| {
                Ok(SyncRow::AiDescription(AiDescriptionRow {
                    guid: r.get(0)?,
                    stamp: Stamp::new(r.get::<_, i64>(1)?, r.get::<_, String>(2)?),
                    image_guid: r.get(3)?,
                    model_id: r.get(4)?,
                    description: r.get(5)?,
                    created_at: r.get(6)?,
                }))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn collect_faces(&self, since: i64, ceiling: i64) -> anyhow::Result<Vec<SyncRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT f.guid, f.rev, f.rev_dev, i.guid,
                    f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2,
                    f.embedding, f.confidence, f.skipped, p.guid
             FROM face_detections f
             LEFT JOIN images i ON i.id = f.image_id
             LEFT JOIN persons p ON p.id = f.person_id
             WHERE f.rev > ?1 AND f.rev <= ?2
             ORDER BY f.rev",
        )?;
        let rows = stmt
            .query_map(params![since, ceiling], |r| {
                Ok(SyncRow::FaceDetection(FaceRow {
                    guid: r.get(0)?,
                    stamp: Stamp::new(r.get::<_, i64>(1)?, r.get::<_, String>(2)?),
                    image_guid: r.get(3)?,
                    bbox: [r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?],
                    embedding: r.get(8)?,
                    confidence: r.get(9)?,
                    skipped: r.get::<_, i64>(10)? != 0,
                    person_guid: r.get(11)?,
                }))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn collect_collection_images(&self, since: i64, ceiling: i64) -> anyhow::Result<Vec<SyncRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT ci.guid, ci.rev, ci.rev_dev, c.guid, i.guid, ci.added_at
             FROM collection_images ci
             LEFT JOIN collections c ON c.id = ci.collection_id
             LEFT JOIN images i      ON i.id = ci.image_id
             WHERE ci.rev > ?1 AND ci.rev <= ?2
             ORDER BY ci.rev",
        )?;
        let rows = stmt
            .query_map(params![since, ceiling], |r| {
                Ok(SyncRow::CollectionImage(CollectionImageRow {
                    guid: r.get(0)?,
                    stamp: Stamp::new(r.get::<_, i64>(1)?, r.get::<_, String>(2)?),
                    collection_guid: r.get(3)?,
                    image_guid: r.get(4)?,
                    added_at: r.get(5)?,
                }))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn collect_holdings(&self, since: i64, ceiling: i64) -> anyhow::Result<Vec<SyncRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT h.guid, h.rev, h.rev_dev, i.guid, h.device_id, h.state, h.changed_at
             FROM image_holdings h
             JOIN images i ON i.id = h.image_id
             WHERE h.rev > ?1 AND h.rev <= ?2
             ORDER BY h.rev",
        )?;
        let rows = stmt
            .query_map(params![since, ceiling], |r| {
                let state: String = r.get(5)?;
                let state = HoldingState::parse(&state).ok_or_else(|| {
                    rusqlite::Error::FromSqlConversionFailure(
                        5,
                        rusqlite::types::Type::Text,
                        format!("unknown holding state {state:?}").into(),
                    )
                })?;
                Ok(SyncRow::ImageHolding(HoldingRow {
                    guid: r.get(0)?,
                    stamp: Stamp::new(r.get::<_, i64>(1)?, r.get::<_, String>(2)?),
                    image_guid: r.get(3)?,
                    device_id: r.get(4)?,
                    state,
                    changed_at: r.get(6)?,
                }))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn collect_tombstones(&self, since: i64, ceiling: i64) -> anyhow::Result<Vec<Tombstone>> {
        let mut stmt = self.conn.prepare(
            "SELECT guid, entity, rev, rev_dev FROM sync_tombstones
             WHERE rev > ?1 AND rev <= ?2 ORDER BY rev",
        )?;
        let rows = stmt
            .query_map(params![since, ceiling], |r| {
                let table: String = r.get(1)?;
                Ok((
                    r.get::<_, String>(0)?,
                    table,
                    r.get::<_, i64>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })?
            .map(|row| {
                let (guid, table, rev, rev_dev) = row?;
                Ok(Tombstone {
                    guid,
                    entity: Entity::from_table(&table)
                        .ok_or_else(|| anyhow::anyhow!("unknown tombstone entity {table:?}"))?,
                    stamp: Stamp::new(rev, rev_dev),
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(rows)
    }
}

/// Map one `images` row (joined to its stack) into a [`SyncRow`].
///
/// Shared by the stamp-window query and the parent backfill so the two can
/// never drift into selecting different columns.
fn image_row(r: &Row<'_>) -> rusqlite::Result<SyncRow> {
    Ok(SyncRow::Image(ImageRow {
        guid: r.get(0)?,
        stamp: Stamp::new(r.get::<_, i64>(1)?, r.get::<_, String>(2)?),
        hash: r.get(3)?,
        orientation: r.get(4)?,
        taken_at: r.get(5)?,
        make: r.get(6)?,
        model: r.get(7)?,
        lens: r.get(8)?,
        focal_length: r.get(9)?,
        aperture: r.get(10)?,
        iso: r.get(11)?,
        width: r.get(12)?,
        height: r.get(13)?,
        stack_guid: r.get(14)?,
        origin_path: r.get(15)?,
        file_size: r.get(16)?,
        origin_raw_path: r.get(17)?,
        raw_hash: r.get(18)?,
    }))
}

fn stack_row(r: &Row<'_>) -> rusqlite::Result<SyncRow> {
    Ok(SyncRow::Stack(StackRow {
        guid: r.get(0)?,
        stamp: Stamp::new(r.get::<_, i64>(1)?, r.get::<_, String>(2)?),
        created_at: r.get(3)?,
        cover_image_guid: r.get(4)?,
    }))
}

fn person_row(r: &Row<'_>) -> rusqlite::Result<SyncRow> {
    Ok(SyncRow::Person(PersonRow {
        guid: r.get(0)?,
        stamp: Stamp::new(r.get::<_, i64>(1)?, r.get::<_, String>(2)?),
        name: r.get(3)?,
        created_at: r.get(4)?,
    }))
}

fn collection_row(r: &Row<'_>) -> rusqlite::Result<SyncRow> {
    Ok(SyncRow::Collection(CollectionRow {
        guid: r.get(0)?,
        stamp: Stamp::new(r.get::<_, i64>(1)?, r.get::<_, String>(2)?),
        name: r.get(3)?,
        color: r.get(4)?,
        created_at: r.get(5)?,
        parent_guid: r.get(6)?,
    }))
}

/// Every table carrying a `rev`, including tombstones — the inputs to the
/// batch-boundary calculation.
pub(crate) const SOURCES: &[&str] = &[
    "images",
    "ai_descriptions",
    "persons",
    "face_detections",
    "collections",
    "collection_images",
    "stacks",
    "image_holdings",
    "sync_tombstones",
    "sync_guid_aliases",
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn narrow_pages_keep_distinct_paths_with_identical_content() {
        let dir = tempfile::tempdir().unwrap();
        let sender = Database::open(&dir.path().join("a.db")).unwrap();
        let receiver = Database::open(&dir.path().join("b.db")).unwrap();
        for path in ["a.jpg", "b.jpg", "c.jpg"] {
            sender.insert_image(Path::new(path), &[7; 32], 10).unwrap();
        }
        let mut since = 0;
        for _ in 0..3 {
            let page = sender.collect_changes(since, 1).unwrap();
            assert!(page.next_rev > since);
            assert_eq!(page.rows.len(), 2, "one sibling suffices");
            assert_eq!(receiver.apply_batch(&page).unwrap().unified, 0);
            since = page.next_rev;
        }
        assert!(sender.collect_changes(since, 1).unwrap().is_empty());
        let echo = receiver.collect_changes(0, 100).unwrap();
        assert!(echo.aliases.is_empty());
        assert_eq!(echo.rows.len(), 3);
        sender.apply_batch(&echo).unwrap();
        for path in ["a.jpg", "b.jpg", "c.jpg"] {
            assert!(sender.image_id_for_path(Path::new(path)).unwrap().is_some());
            assert!(
                receiver
                    .image_id_for_path(Path::new(path))
                    .unwrap()
                    .is_some()
            );
        }
    }

    #[test]
    fn backfilled_image_carries_duplicate_evidence_and_only_its_dependencies() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let first = Path::new("a.jpg");
        db.insert_image(first, &[7; 32], 10).unwrap();
        db.insert_image(Path::new("b.jpg"), &[7; 32], 10).unwrap();
        db.insert_image(Path::new("unrelated.jpg"), &[8; 32], 10)
            .unwrap();
        let id = db.image_id_for_path(first).unwrap().unwrap();
        let since = db.collect_changes(0, 100).unwrap().next_rev;
        db.insert_ai_description(id, "test", "example").unwrap();

        let page = db.collect_changes(since, 1).unwrap();
        assert_eq!(page.rows.len(), 3);
        assert_eq!(
            page.rows
                .iter()
                .filter(|row| { matches!(row, SyncRow::Image(image) if image.hash == [7; 32]) })
                .count(),
            2
        );
    }
}
