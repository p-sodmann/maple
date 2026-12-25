//! maple-export — collection export, independent of Slint and the database.
//!
//! See `docs/collection-export.md` for the design and `export.md` for the
//! implementation plan. The UI (`maple-ui/src/export*.rs`) owns windows and
//! callbacks; everything that decides *what* is exported, and how, lives here.

pub mod adaint;
pub mod adjust;
pub mod enhance_env;
pub mod export;
pub mod geometry;
pub mod looks;
pub mod naming;
pub mod preflight;
pub mod queue;
pub mod render;
pub mod scope;
pub mod session;
pub mod settings;
pub mod store;
pub mod worker;

pub use scope::{scope_choices, ScopeChoice, ScopeKind, ScopeMember};
pub use session::{Draft, Job, JobId, JobState, Mode, Session, SourceRef};
pub use settings::{
    Adjustments, Aspect, CropRect, Edits, Enhancement, Geometry, JpegRepair, MetadataPolicy,
    OutputFormat, OutputSettings, Size, SrBackend,
};
pub use queue::{Counts, JobQueue, Resubmit, SubmitError};
