//! Library listings: search, paging and counting over `images`, and the SQL
//! fragments the row query and its `COUNT(*)` twin are built from.

use std::collections::HashMap;

use rusqlite::{params, Connection};

use crate::query::Filters;
use crate::{row_to_library_image, Database, LibraryImage, SearchHit, SearchOrder, SearchQuery};

impl Database {
    // ── Read operations ──────────────────────────────────────────

    /// Search the library and return matching images with their metadata.
    ///
    /// With no text filter: returns all present images, ordered by
    /// `query.order`.
    /// With a text filter: each whitespace-delimited token must match at
    ///   least one of: filename, make, model, lens, any AI description, or
    ///   any assigned person name.
    pub fn search_images(&self, query: &SearchQuery) -> anyhow::Result<Vec<LibraryImage>> {
        match (&query.text, &query.semantic_embedding) {
            // Hybrid: keyword + semantic vector results, merged.
            (Some(text), Some(embedding)) => {
                let k = if query.semantic_k == 0 { 200 } else { query.semantic_k };
                self.search_images_hybrid(
                    text,
                    embedding,
                    k,
                    query.limit,
                    query.offset,
                    &query.filters(),
                )
            }
            (Some(text), None) => {
                self.search_images_text(text, query.limit, query.offset, &query.filters(), query.order)
            }
            (None, _) => {
                self.search_images_all(query.limit, query.offset, &query.filters(), query.order)
            }
        }
    }

    /// Total number of rows `query`'s filters match, ignoring its
    /// `limit`/`offset` — the "N photos" figure for a paged listing.
    ///
    /// `None` for hybrid (semantic) queries: their result set is a merge of
    /// a keyword page and a KNN result list, so there is no row count to be
    /// had without running the merge itself.
    pub fn count_images(&self, query: &SearchQuery) -> anyhow::Result<Option<usize>> {
        if query.semantic_embedding.is_some() && query.text.is_some() {
            return Ok(None);
        }

        let (from_where, params) = match &query.text {
            Some(text) => match text_from_where(text, Entry::Table, &query.filters()) {
                Some(parts) => parts,
                // No usable tokens — the row query returns nothing, so does this.
                None => return Ok(Some(0)),
            },
            None => all_from_where(Entry::Table, &query.filters()),
        };
        // The text query joins descriptions/faces and so can repeat a row per
        // match; `DISTINCT` mirrors its `SELECT DISTINCT`.
        let selector = if query.text.is_some() { "COUNT(DISTINCT i.id)" } else { "COUNT(*)" };
        let sql = format!("SELECT {selector} {from_where}");

        let mut stmt = self.conn.prepare(&sql)?;
        let n: i64 = stmt.query_row(rusqlite::params_from_iter(params), |r| r.get(0))?;
        Ok(Some(n.max(0) as usize))
    }

    /// Every present member of collection `collection_id`, in the order the
    /// Library grid shows the collection, with collapsed stacks **expanded**.
    ///
    /// This is what a collection export snapshots, and it differs from
    /// [`Database::search_images`] in the two ways that matter for one:
    /// there is no page limit (the gallery preview stops at 12, the grid
    /// at 500), and a stack is not collapsed to its cover — a photo the user
    /// put in a collection is exported even when a burst hides it behind
    /// another frame. The grid also hides a member whose stack's cover is
    /// *not* in the collection; that member is listed here too.
    ///
    /// Order: rows sort by `order`, exactly as the grid does, and then every
    /// stack is pulled together at the position the grid draws it — its
    /// cover's, when the cover is a member, otherwise its first member's —
    /// cover first and the rest by that same order. So an export walks the
    /// collection the way the user sees it, and a burst stays contiguous.
    ///
    /// `local_only` mirrors "Hide Remote" (rows whose bytes are on another
    /// device are left out); `status = 'missing'` rows are never listed.
    pub fn collection_export_members(
        &self,
        collection_id: i64,
        order: SearchOrder,
        local_only: bool,
    ) -> anyhow::Result<Vec<LibraryImage>> {
        let filters = Filters {
            collection_id: Some(collection_id),
            person_id: None,
            local_only,
            lost_only: false,
        };
        let (extra, params) = filter_clauses(&filters);
        let order_by = crate::query::order_by_sql(order);
        let sql = format!(
            "SELECT {IMAGE_COLUMNS} FROM images i
             WHERE i.status = 'present'{extra} {order_by}"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows: Vec<LibraryImage> = stmt
            .query_map(rusqlite::params_from_iter(params), row_to_library_image)?
            .collect::<Result<_, _>>()?;

        // Stack covers — explicit, or the lowest present id as the grid's
        // predicate falls back to.
        let mut covers: HashMap<i64, i64> = HashMap::new();
        {
            let mut stmt = self.conn.prepare(
                "SELECT s.id, COALESCE(s.cover_image_id,
                          (SELECT MIN(m.id) FROM images m
                           WHERE m.stack_id = s.id AND m.status = 'present'))
                 FROM stacks s",
            )?;
            let it = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<i64>>(1)?)))?;
            for row in it {
                let (sid, cover) = row?;
                if let Some(cover) = cover {
                    covers.insert(sid, cover);
                }
            }
        }
        Ok(group_stacks(rows, &covers))
    }

    /// Return all present images in `order`.
    fn search_images_all(
        &self,
        limit: Option<usize>,
        offset: Option<usize>,
        filters: &Filters,
        order: SearchOrder,
    ) -> anyhow::Result<Vec<LibraryImage>> {
        use rusqlite::types::Value;

        let limit = limit.unwrap_or(500) as i64;
        let offset = offset.unwrap_or(0) as i64;

        let (from_where, mut params) = all_from_where(Entry::Index, filters);
        let order_by = crate::query::order_by_sql(order);
        let sql = format!(
            "SELECT {IMAGE_COLUMNS} {from_where} {order_by} LIMIT ? OFFSET ?"
        );

        params.push(Value::Integer(limit));
        params.push(Value::Integer(offset));

        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt
            .query_map(rusqlite::params_from_iter(params), row_to_library_image)?
            .collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }

    /// Search present images by text tokens (AND logic).
    ///
    /// Each whitespace-delimited token must appear in at least one of:
    /// EXIF fields, AI descriptions, or assigned person names.
    pub(crate) fn search_images_text(
        &self,
        text: &str,
        limit: Option<usize>,
        offset: Option<usize>,
        filters: &Filters,
        order: SearchOrder,
    ) -> anyhow::Result<Vec<LibraryImage>> {
        use rusqlite::types::Value;

        let limit = limit.unwrap_or(500) as i64;
        let offset = offset.unwrap_or(0) as i64;

        let Some((from_where, mut params)) = text_from_where(text, Entry::Index, filters) else {
            return Ok(vec![]);
        };

        let order_by = crate::query::order_by_sql(order);
        let sql = format!(
            "SELECT DISTINCT {IMAGE_COLUMNS} {from_where} {order_by} LIMIT ? OFFSET ?"
        );

        params.push(Value::Integer(limit));
        params.push(Value::Integer(offset));

        let tokens: Vec<String> = text
            .split_whitespace()
            .map(|t| t.to_lowercase())
            .collect();

        let mut stmt = self.conn.prepare(&sql)?;
        let mut rows: Vec<LibraryImage> = stmt
            .query_map(rusqlite::params_from_iter(params), row_to_library_image)?
            .collect::<rusqlite::Result<_>>()?;
        for img in &mut rows {
            let (field, snippet) = if let Some(f) = detect_exif_field(&self.conn, img, &tokens)? {
                (f, None)
            } else {
                find_description_match(&self.conn, img.id, &tokens)?
            };
            img.search_hit = Some(SearchHit::Direct { field, snippet });
        }
        Ok(rows)
    }
}

// ── Helpers ──────────────────────────────────────────────────────

/// Return the EXIF field name that first satisfies any of `tokens`, or `None`
/// when the match must have come from an AI description or a person name.
///
/// Checks the curated fields (filename, camera, lens) plus every
/// comprehensive EXIF tag stored for the image; for the latter, the
/// returned "field" is the tag's own name (e.g. `"ExposureTime"`).
pub(crate) fn detect_exif_field(
    conn: &Connection,
    img: &LibraryImage,
    tokens: &[String],
) -> rusqlite::Result<Option<String>> {
    let meta = &img.meta;
    let mut stmt = conn.prepare("SELECT tag, value FROM image_exif_tags WHERE image_id = ?1")?;
    let extra_tags: Vec<(String, String)> = stmt
        .query_map(params![img.id], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;

    for token in tokens {
        if meta
            .filename
            .as_deref()
            .map(|s| s.to_lowercase().contains(token.as_str()))
            .unwrap_or(false)
        {
            return Ok(Some("filename".to_owned()));
        }
        let camera = format!(
            "{} {}",
            meta.make.as_deref().unwrap_or(""),
            meta.model.as_deref().unwrap_or("")
        )
        .to_lowercase();
        if camera.trim().contains(token.as_str()) {
            return Ok(Some("camera".to_owned()));
        }
        if meta
            .lens
            .as_deref()
            .map(|s| s.to_lowercase().contains(token.as_str()))
            .unwrap_or(false)
        {
            return Ok(Some("lens".to_owned()));
        }
        if let Some((tag, _)) = extra_tags.iter().find(|(_, v)| v.to_lowercase().contains(token.as_str())) {
            return Ok(Some(tag.clone()));
        }
    }
    Ok(None)
}

/// Search AI descriptions for `image_id` to find the best matching sentence.
///
/// Prefers a sentence that contains ALL tokens (so "orange cat" shows a
/// sentence with both words).  Falls back to the first sentence that contains
/// any token when no all-match sentence exists.
/// Returns `("description", Some(sentence))` when found or
/// `("person name", None)` when no description text matches (meaning the
/// keyword hit came from a joined person name instead).
fn find_description_match(
    conn: &Connection,
    image_id: i64,
    tokens: &[String],
) -> rusqlite::Result<(String, Option<String>)> {
    let mut stmt = conn.prepare("SELECT description FROM ai_descriptions WHERE image_id = ?1")?;
    let descriptions: Vec<String> = stmt
        .query_map(params![image_id], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?;

    let mut any_match: Option<String> = None;

    for desc in &descriptions {
        for sentence in crate::semantic::split_sentences(desc) {
            let lower = sentence.to_lowercase();
            // Ideal: a sentence that satisfies every token.
            if tokens.iter().all(|t| lower.contains(t.as_str())) {
                return Ok(("description".to_owned(), Some(sentence)));
            }
            // Keep the first partial match as a fallback.
            if any_match.is_none() && tokens.iter().any(|t| lower.contains(t.as_str())) {
                any_match = Some(sentence);
            }
        }
    }

    if let Some(sentence) = any_match {
        return Ok(("description".to_owned(), Some(sentence)));
    }
    Ok(("person name".to_owned(), None))
}

/// Escape SQL LIKE special characters in a search token.
fn escape_like_token(token: &str) -> String {
    token
        .to_lowercase()
        .replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

// ── Listing SQL fragments ────────────────────────────────────────
//
// The row listing and its `COUNT(*)` twin must apply exactly the same
// filters, or the "N photos" figure disagrees with what the grid can page
// through.  Both are assembled from the fragments below rather than being
// written out twice.

/// How a listing enters `images` — the one place the row query and its
/// `COUNT(*)` twin are allowed to differ.
///
/// The paged listing wants the V17 ordering index: `LIMIT` means it only
/// touches `limit + offset` rows, and the index hands them over already
/// sorted.  The count has no `LIMIT` and needs `stack_id` for every present
/// row, which those indexes do not carry — the planner walks one anyway and
/// then fetches each row from the table in index order, one random read per
/// row across the whole file.  Reading the table instead is ~7× faster, and
/// still leaves the collection/person filters free to drive the query
/// through `images`' INTEGER PRIMARY KEY, which `NOT INDEXED` does not
/// forbid.
#[derive(Clone, Copy)]
pub(crate) enum Entry {
    /// Through whichever ordering index matches the `ORDER BY`.
    Index,
    /// Straight down the table (unlimited aggregate — no ordering to serve).
    Table,
}

impl Entry {
    fn images(self) -> &'static str {
        match self {
            Entry::Index => "FROM images i",
            Entry::Table => "FROM images i NOT INDEXED",
        }
    }
}

/// A stack contributes exactly one row to the listing: the image the stack
/// names as its cover, or its lowest-id present member when it names none.
///
/// Correlated subqueries over `i` alone, rather than a join against a
/// materialised `stack_covers` CTE.  A cover test that reaches across a join
/// (`i.stack_id IS NULL OR i.id = sc.cover_id`) leaves SQLite unable to use
/// any index to satisfy the listing's `ORDER BY`, so it sorted the entire
/// table into a temp b-tree for every page the grid asked for — and adding
/// the V17 ordering indexes made that *worse*, because the CTE's own scan
/// then went through them too.  Written this way the ordering index drives
/// the scan and the cover test is a per-row filter.
///
/// A `stack_id` pointing at a row `stacks` no longer has yields NULL here,
/// which excludes the image — the same thing the outer join did.
pub(crate) const STACK_COVER_PREDICATE: &str = "(
             i.stack_id IS NULL
             OR i.id = (
                 SELECT COALESCE(
                            s.cover_image_id,
                            (SELECT MIN(m.id) FROM images m
                             WHERE m.stack_id = i.stack_id AND m.status = 'present'))
                 FROM stacks s WHERE s.id = i.stack_id
             )
           )";

/// Column list consumed by [`row_to_library_image`], in its expected order.
///
/// `stack_size` stays NULL for an unstacked image (`row_to_library_image`
/// hands it on as `Option`), which is what the outer join used to produce.
pub(crate) const IMAGE_COLUMNS: &str = "i.id, i.path, i.added_at, i.status,
            i.filename, i.taken_at, i.make, i.model, i.lens,
            i.focal_length, i.aperture, i.iso,
            i.width, i.height, i.orientation, i.raw_path, i.hash,
            i.stack_id,
            CASE WHEN i.stack_id IS NOT NULL THEN
                (SELECT COUNT(*) FROM images m
                 WHERE m.stack_id = i.stack_id AND m.status = 'present')
            ELSE NULL END,
            i.locality, i.origin_device,
            (i.locality = 'remote'
             AND EXISTS (SELECT 1 FROM image_holdings h WHERE h.image_id = i.id)
             AND NOT EXISTS (SELECT 1 FROM image_holdings h
                             WHERE h.image_id = i.id AND h.state = 'present'))";

/// A relayed photo whose every known holder reports its file missing.
/// Mirrors the last column of [`IMAGE_COLUMNS`] and is the negation of
/// `sync::originals::FILLABLE` for remote rows.
pub(crate) const LOST_PREDICATE: &str = "(i.locality = 'remote'
             AND EXISTS (SELECT 1 FROM image_holdings h WHERE h.image_id = i.id)
             AND NOT EXISTS (SELECT 1 FROM image_holdings h
                             WHERE h.image_id = i.id AND h.state = 'present'))";

/// `AND` clauses (and their bound ids) for the optional collection/person
/// filters, shared by the plain and text listings.
fn filter_clauses(f: &Filters) -> (String, Vec<rusqlite::types::Value>) {
    use rusqlite::types::Value;

    let mut sql = String::new();
    let mut params = Vec::new();
    if f.local_only {
        // Unparameterised because it is not user input: `locality` has two
        // values and this is one of them.
        sql.push_str(" AND i.locality = 'local'");
    }
    if f.lost_only {
        sql.push_str(" AND ");
        sql.push_str(LOST_PREDICATE);
    }
    if let Some(cid) = f.collection_id {
        sql.push_str(" AND i.id IN (SELECT image_id FROM collection_images WHERE collection_id = ?)");
        params.push(Value::Integer(cid));
    }
    if let Some(pid) = f.person_id {
        sql.push_str(" AND i.id IN (SELECT image_id FROM face_detections WHERE person_id = ?)");
        params.push(Value::Integer(pid));
    }
    (sql, params)
}

/// `FROM … WHERE …` for an unfiltered (no text) listing, plus its params.
pub(crate) fn all_from_where(entry: Entry, f: &Filters) -> (String, Vec<rusqlite::types::Value>) {
    let (extra, params) = filter_clauses(f);
    let sql = format!(
        "{}
         WHERE i.status = 'present'
           AND {STACK_COVER_PREDICATE}{extra}",
        entry.images()
    );
    (sql, params)
}

/// `FROM … WHERE …` for a text listing, plus its params. `None` when `text`
/// holds no usable tokens (the caller returns an empty result).
fn text_from_where(
    text: &str,
    entry: Entry,
    f: &Filters,
) -> Option<(String, Vec<rusqlite::types::Value>)> {
    use rusqlite::types::Value;

    let like_patterns: Vec<String> = text
        .split_whitespace()
        .map(|t| format!("%{}%", escape_like_token(t)))
        .collect();
    if like_patterns.is_empty() {
        return None;
    }

    // Each token must match somewhere in the combined EXIF fields OR
    // in any AI description OR in any assigned person name OR in any
    // comprehensive EXIF tag value (shutter speed, GPS, flash, …).
    let exif_expr = "LOWER(COALESCE(i.filename,'') || ' ' || \
               COALESCE(i.make,'')     || ' ' || \
               COALESCE(i.model,'')    || ' ' || \
               COALESCE(i.lens,''))";
    let ai_expr = "LOWER(COALESCE(ad.description,''))";
    let person_expr = "LOWER(COALESCE(p.name,''))";
    let exif_tags_expr = "EXISTS (SELECT 1 FROM image_exif_tags t \
                           WHERE t.image_id = i.id AND LOWER(t.value) LIKE ? ESCAPE '\\')";

    let token_conditions: String = like_patterns
        .iter()
        .map(|_| {
            format!(
                "({exif_expr} LIKE ? ESCAPE '\\' \
                  OR {ai_expr} LIKE ? ESCAPE '\\' \
                  OR {person_expr} LIKE ? ESCAPE '\\' \
                  OR {exif_tags_expr})"
            )
        })
        .collect::<Vec<_>>()
        .join(" AND ");

    let (extra, extra_params) = filter_clauses(f);
    let sql = format!(
        "{}
         LEFT JOIN ai_descriptions ad ON ad.image_id = i.id
         LEFT JOIN face_detections fd ON fd.image_id = i.id
         LEFT JOIN persons p ON p.id = fd.person_id
         WHERE i.status = 'present'
           AND {token_conditions}
           AND {STACK_COVER_PREDICATE}{extra}",
        entry.images()
    );

    // Each token pattern appears four times: EXIF, AI desc, person name, EXIF tags.
    let params: Vec<Value> = like_patterns
        .into_iter()
        .flat_map(|p| {
            [
                Value::Text(p.clone()),
                Value::Text(p.clone()),
                Value::Text(p.clone()),
                Value::Text(p),
            ]
        })
        .chain(extra_params)
        .collect();

    Some((sql, params))
}

// ── Stack grouping ───────────────────────────────────────────────

/// Pull every stack in `rows` together at the position the grid draws it.
///
/// `rows` arrive in display order with stacks scattered by their own sort
/// keys. A stack is placed where its cover sits when the cover is among
/// `rows`, otherwise where its first member sits; inside the group the cover
/// leads and the rest keep their relative order. Unstacked rows do not move.
fn group_stacks(rows: Vec<LibraryImage>, covers: &HashMap<i64, i64>) -> Vec<LibraryImage> {
    let present: std::collections::HashSet<i64> = rows.iter().map(|r| r.id).collect();
    // Anchor id per stack: the row whose position the whole stack takes.
    let mut anchor: HashMap<i64, i64> = HashMap::new();
    for r in &rows {
        if let Some(sid) = r.stack_id {
            let cover = covers.get(&sid).copied().filter(|c| present.contains(c));
            anchor.entry(sid).or_insert_with(|| cover.unwrap_or(r.id));
        }
    }
    let mut groups: HashMap<i64, Vec<LibraryImage>> = HashMap::new();
    let mut order: Vec<Result<LibraryImage, i64>> = Vec::with_capacity(rows.len());
    for r in rows {
        match r.stack_id {
            None => order.push(Ok(r)),
            Some(sid) => {
                if anchor.get(&sid) == Some(&r.id) {
                    order.push(Err(sid));
                    groups.entry(sid).or_default().insert(0, r);
                } else {
                    groups.entry(sid).or_default().push(r);
                }
            }
        }
    }
    let mut out = Vec::with_capacity(order.len());
    for slot in order {
        match slot {
            Ok(r) => out.push(r),
            Err(sid) => out.extend(groups.remove(&sid).unwrap_or_default()),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn search_does_not_guess_a_match_when_exif_or_description_rows_are_unreadable() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let path = Path::new("one.jpg");
        db.insert_image(path, &[1; 32], 10).unwrap();
        let id = db.image_id_for_path(path).unwrap().unwrap();
        let query = SearchQuery::default().with_text("sunset");
        db.insert_ai_description(id, "a", "Orange sunset.").unwrap();
        db.conn.execute(
            "INSERT INTO image_exif_tags(image_id, tag, value) VALUES (?1, x'ff', 'sunset')",
            [id],
        ).unwrap();
        // An unreadable EXIF field must not shift attribution to a description.
        assert!(db.search_images(&query).is_err());
        db.conn.execute("DELETE FROM image_exif_tags", []).unwrap();

        // A description still matches the SQL predicate, but SQLite cannot
        // decode it as text. It must not be reported as a person-name match.
        db.conn.execute("UPDATE ai_descriptions SET description = CAST('sunset' AS BLOB)", []).unwrap();
        assert_eq!(db.count_images(&query).unwrap(), Some(1));
        assert!(db.search_images(&query).is_err());
        db.insert_ai_description(id, "a", "Orange sunset.").unwrap();
        let images = db.search_images(&query).unwrap();
        assert!(matches!(
            &images[0].search_hit,
            Some(SearchHit::Direct { field, snippet: Some(text) })
                if field == "description" && text == "Orange sunset."
        ));
    }
}
