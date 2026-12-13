//! Which photos an export covers.
//!
//! An export starts from a collection, but the Library may be showing less
//! than the whole of it: "Hide Remote" narrows the listing, and select-mode
//! can mark a handful of tiles. The setup modal must say which of those it
//! is about to export, so the choices are computed here, each with an exact
//! member list, rather than guessed from what happens to be on screen (the
//! grid pages 500 rows at a time and collapses stacks, so its tiles are
//! never a reliable count).

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

/// One collection member, as the snapshot needs it for scoping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeMember {
    pub id: i64,
    pub stack_id: Option<i64>,
    /// `false` for a row whose bytes live on another device.
    pub local: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScopeKind {
    /// Every member, stacks expanded.
    Collection,
    /// What the Library's filters leave visible (today: "Hide Remote").
    Visible,
    /// The tiles selected in select-mode, each stack cover standing for
    /// its whole stack — selecting a collapsed burst selects the burst.
    Selected,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeChoice {
    pub kind: ScopeKind,
    /// Member ids in export (display) order.
    pub ids: Vec<i64>,
}

/// The scopes worth offering, whole collection first.
///
/// `members` is the full collection in display order. `local_only` is the
/// Library's "Hide Remote" state. `selected` is the grid's selection, or
/// `None` when the selection does not describe a subset of this collection
/// (select-mode off, or its target *is* this collection — then the ticks
/// mirror membership rather than choosing anything).
///
/// A narrower scope is offered only when it is non-empty and genuinely
/// narrower; offering "Visible (42)" beside "Whole collection (42)" would ask
/// a question with no difference behind it.
pub fn scope_choices(
    members: &[ScopeMember],
    local_only: bool,
    selected: Option<&[i64]>,
) -> Vec<ScopeChoice> {
    let all: Vec<i64> = members.iter().map(|m| m.id).collect();
    let mut out = vec![ScopeChoice { kind: ScopeKind::Collection, ids: all.clone() }];

    if local_only {
        let ids: Vec<i64> = members.iter().filter(|m| m.local).map(|m| m.id).collect();
        if !ids.is_empty() && ids.len() < all.len() {
            out.push(ScopeChoice { kind: ScopeKind::Visible, ids });
        }
    }

    if let Some(selected) = selected {
        let picked: HashSet<i64> = selected.iter().copied().collect();
        let stacks: HashSet<i64> = members
            .iter()
            .filter(|m| picked.contains(&m.id))
            .filter_map(|m| m.stack_id)
            .collect();
        let ids: Vec<i64> = members
            .iter()
            .filter(|m| picked.contains(&m.id) || m.stack_id.is_some_and(|s| stacks.contains(&s)))
            // A selection made with "Hide Remote" on cannot contain hidden rows,
            // but a stack expanded from it can; keep them out for the same reason.
            .filter(|m| !local_only || m.local)
            .map(|m| m.id)
            .collect();
        if !ids.is_empty() && ids.len() < all.len() {
            out.push(ScopeChoice { kind: ScopeKind::Selected, ids });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(id: i64, stack: Option<i64>, local: bool) -> ScopeMember {
        ScopeMember { id, stack_id: stack, local }
    }

    #[test]
    fn an_unfiltered_collection_offers_only_itself() {
        let ms = vec![m(1, None, true), m(2, None, false)];
        let c = scope_choices(&ms, false, None);
        assert_eq!(c, vec![ScopeChoice { kind: ScopeKind::Collection, ids: vec![1, 2] }]);
    }

    #[test]
    fn an_empty_collection_offers_an_empty_scope() {
        let c = scope_choices(&[], true, Some(&[]));
        assert_eq!(c.len(), 1);
        assert!(c[0].ids.is_empty());
    }

    #[test]
    fn hide_remote_offers_the_visible_subset() {
        let ms = vec![m(1, None, true), m(2, None, false), m(3, None, true)];
        let c = scope_choices(&ms, true, None);
        assert_eq!(c[1], ScopeChoice { kind: ScopeKind::Visible, ids: vec![1, 3] });
    }

    #[test]
    fn hide_remote_with_nothing_remote_offers_nothing_more() {
        let ms = vec![m(1, None, true)];
        assert_eq!(scope_choices(&ms, true, None).len(), 1);
    }

    #[test]
    fn a_selected_cover_brings_its_collapsed_stack() {
        // 5 covers stack 9 whose other members are 6 and 7.
        let ms = vec![
            m(1, None, true),
            m(5, Some(9), true),
            m(6, Some(9), true),
            m(7, Some(9), true),
            m(8, None, true),
        ];
        let c = scope_choices(&ms, false, Some(&[5, 8]));
        assert_eq!(c[1], ScopeChoice { kind: ScopeKind::Selected, ids: vec![5, 6, 7, 8] });
    }

    #[test]
    fn a_selection_of_everything_is_not_a_subset() {
        let ms = vec![m(1, None, true), m(2, None, true)];
        assert_eq!(scope_choices(&ms, false, Some(&[1, 2])).len(), 1);
    }

    #[test]
    fn selection_outside_the_collection_is_ignored() {
        let ms = vec![m(1, None, true), m(2, None, true)];
        let c = scope_choices(&ms, false, Some(&[1, 99]));
        assert_eq!(c[1].ids, vec![1]);
    }
}
