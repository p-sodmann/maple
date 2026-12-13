//! Per-photo edits remembered across exports, keyed by content hash.
//!
//! A session's drafts die with the session, so exporting the same collection
//! a second time used to start every photo from scratch. This keeps the part
//! of a draft that is a decision about *that photo* — its **look**: framing
//! (turns, flips, straightening, crop, aspect) and manual adjustments — and
//! hands it to the next interactive session that contains the same photo.
//!
//! Three rules, each for a reason:
//!
//! * **Keyed by the display file's BLAKE3**, not the library id. A rotation in
//!   Maple rewrites the file and mints a new hash, and a crop stored as
//!   fractions of the old frame would land somewhere else on the new one, so
//!   a changed file simply has nothing remembered.
//! * **Enhancement and size are not carried.** They are chosen in the setup
//!   window *for this export*; a remembered "Off" overriding a freshly picked
//!   model would make the setup lie.
//! * **Only interactive sessions read or write it.** An automatic export
//!   applies the same settings to every photo with no framing, and absorbing
//!   one would record "no crop" over every crop the user ever drew.
//!
//! A photo is recorded once the user has dealt with it (reviewed or
//! submitted). A look equal to the session defaults removes the entry, so
//! "Reset" forgets, and the file holds only photos someone actually changed.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::session::{Draft, Mode, Session};
use crate::settings::{Adjustments, Edits, Geometry};

/// The per-photo part of [`Edits`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Look {
    pub geometry: Geometry,
    pub adjustments: Adjustments,
}

impl Look {
    pub fn of(e: &Edits) -> Look {
        Look { geometry: e.geometry, adjustments: e.adjustments }
    }

    /// `base` with this look's framing and colour.
    pub fn onto(&self, mut base: Edits) -> Edits {
        base.geometry = self.geometry;
        base.adjustments = self.adjustments;
        base
    }
}

/// Remembered looks by content hash (hex BLAKE3 of the display file).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Looks {
    pub by_hash: BTreeMap<String, Look>,
}

impl Looks {
    pub fn get(&self, hash: &str) -> Option<&Look> {
        self.by_hash.get(hash)
    }

    pub fn len(&self) -> usize {
        self.by_hash.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_hash.is_empty()
    }

    /// Give every photo of a new interactive session that has a remembered
    /// look a draft starting from it. The draft is not marked reviewed:
    /// the user has not seen it in *this* export. Returns how many photos
    /// were seeded.
    pub fn seed(&self, s: &mut Session) -> usize {
        if s.mode != Mode::Interactive {
            return 0;
        }
        let mut n = 0;
        for i in 0..s.len() {
            if s.drafts.contains_key(&i) {
                continue;
            }
            if let Some(look) = self.by_hash.get(&s.sources[i].hash) {
                s.drafts.insert(i, Draft { edits: look.onto(s.defaults), reviewed: false });
                n += 1;
            }
        }
        n
    }

    /// Record the looks of every photo the user has dealt with in `s`.
    /// Returns whether anything changed, so the caller writes only then.
    pub fn absorb(&mut self, s: &Session) -> bool {
        if s.mode != Mode::Interactive {
            return false;
        }
        let neutral = Look::of(&s.defaults);
        let mut changed = false;
        for (&i, d) in &s.drafts {
            if !d.reviewed && !s.submitted.contains_key(&i) {
                continue;
            }
            let Some(src) = s.sources.get(i) else { continue };
            let look = Look::of(&d.edits);
            if look == neutral {
                changed |= self.by_hash.remove(&src.hash).is_some();
            } else if self.by_hash.get(&src.hash) != Some(&look) {
                self.by_hash.insert(src.hash.clone(), look);
                changed = true;
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::tests::session;
    use crate::session::JobId;
    use crate::settings::SrBackend;

    fn cropped(s: &Session, i: usize) -> Edits {
        let mut e = s.draft(i).edits;
        e.geometry.quarter_turns = 1;
        e.geometry.angle_deg = 2.5;
        e.adjustments.brightness = 20.0;
        e
    }

    #[test]
    fn a_reviewed_look_starts_the_next_export_of_the_same_photo() {
        let mut first = session(3);
        let e = cropped(&first, 1);
        first.set_edits(1, e);
        first.mark_reviewed(1);
        let mut looks = Looks::default();
        assert!(looks.absorb(&first));
        assert!(!looks.absorb(&first), "nothing new the second time");

        // The next export picks a model in setup: the look travels, the
        // enhancement is the new setup's.
        let mut second = session(3);
        second.defaults.enhancement.backend = SrBackend::Kandinsky;
        assert_eq!(looks.seed(&mut second), 1);
        let d = second.draft(1);
        assert_eq!(d.edits.geometry, e.geometry);
        assert_eq!(d.edits.adjustments, e.adjustments);
        assert_eq!(d.edits.enhancement.backend, SrBackend::Kandinsky);
        assert!(!d.reviewed);
        assert_eq!(second.draft(0).edits, second.defaults);
    }

    #[test]
    fn a_changed_file_has_nothing_remembered() {
        let mut first = session(1);
        let e = cropped(&first, 0);
        first.set_edits(0, e);
        first.mark_reviewed(0);
        let mut looks = Looks::default();
        looks.absorb(&first);
        let mut second = session(1);
        second.sources[0].hash = "f".repeat(64); // rotated in Maple: new bytes
        assert_eq!(looks.seed(&mut second), 0);
    }

    #[test]
    fn only_photos_the_user_dealt_with_are_recorded_and_reset_forgets() {
        let mut s = session(3);
        let e = cropped(&s, 0);
        s.set_edits(0, e); // edited but neither reviewed nor submitted
        let mut looks = Looks::default();
        assert!(!looks.absorb(&s));
        s.record_submission(0, JobId(1));
        assert!(looks.absorb(&s));
        assert_eq!(looks.len(), 1);
        let reset = s.defaults;
        s.set_edits(0, reset);
        assert!(looks.absorb(&s));
        assert!(looks.is_empty());
    }

    #[test]
    fn automatic_exports_neither_read_nor_overwrite() {
        let mut first = session(1);
        let e = cropped(&first, 0);
        first.set_edits(0, e);
        first.mark_reviewed(0);
        let mut looks = Looks::default();
        looks.absorb(&first);

        let mut auto = session(1);
        auto.mode = Mode::Automatic;
        assert_eq!(looks.seed(&mut auto), 0);
        auto.record_submission(0, JobId(2)); // exported with no framing
        assert!(!looks.absorb(&auto));
        assert_eq!(looks.len(), 1);
    }
}
