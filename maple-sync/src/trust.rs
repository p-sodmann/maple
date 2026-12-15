//! The trust file: `config_dir()/sync_trust.json`, mode `0600` on unix.
//!
//! One long-term key per paired device, plus that device's last-known
//! address. Nothing else — all the non-secret peer state (display name, sync
//! mode, watermarks, last-seen) lives in the `sync_peers` table, where it can
//! be updated in the same transaction as the rows it describes.
//!
//! # Why not `settings.toml`
//!
//! Two reasons, both concrete:
//!
//! * `Settings::save` serialises the whole struct and writes it back
//!   wholesale, which destroys the comments a user put in the file. A
//!   credential store gets rewritten on every pairing; the settings file
//!   should not be collateral damage.
//! * That write is also non-atomic — a crash mid-write leaves a truncated
//!   file. Losing settings means falling back to defaults; losing the trust
//!   file means every paired device needs re-pairing by hand.
//!
//! So this file is written atomically (temp file in the same directory, then
//! rename) and is not user-editable by design.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// A long-term pairing key: 32 bytes shared with exactly one peer.
///
/// After pairing this value never crosses the wire again — it is only ever
/// used as a MAC key (see [`crate::auth`]).
#[derive(Clone, PartialEq, Eq)]
pub struct PeerKey([u8; 32]);

impl PeerKey {
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Redacted on purpose: this type ends up inside structs that get `{:?}`'d
/// into `tracing` output, and a key in a log file is a key on disk in
/// plaintext, in a file nobody remembered to chmod.
impl std::fmt::Debug for PeerKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PeerKey(<redacted>)")
    }
}

impl Serialize for PeerKey {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use base64::Engine;
        s.serialize_str(&base64::engine::general_purpose::STANDARD.encode(self.0))
    }
}

impl<'de> Deserialize<'de> for PeerKey {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use base64::Engine;
        use serde::de::Error as _;
        let text = String::deserialize(d)?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&text)
            .map_err(D::Error::custom)?;
        let bytes: [u8; 32] = bytes
            .try_into()
            .map_err(|_| D::Error::custom("peer key must be 32 bytes"))?;
        Ok(Self(bytes))
    }
}

/// One paired device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrustedPeer {
    pub device_id: String,
    pub key: PeerKey,
    /// Last address this peer was reached at, `host:port`. Advisory only —
    /// mDNS re-resolution (P8) overrides it, and a DHCP lease change makes it
    /// stale without making the pairing invalid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub address: Option<String>,
}

/// The whole file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrustFile {
    pub device_id: String,
    pub device_name: String,
    #[serde(default)]
    pub peers: Vec<TrustedPeer>,
}

impl TrustFile {
    /// Default location: alongside `settings.toml` and `session.json`.
    pub fn path() -> PathBuf {
        maple_state::config_dir().join("sync_trust.json")
    }

    pub fn new(device_id: impl Into<String>, device_name: impl Into<String>) -> Self {
        Self {
            device_id: device_id.into(),
            device_name: device_name.into(),
            peers: Vec::new(),
        }
    }

    /// Load from the default path. `Ok(None)` means "not paired yet".
    pub fn load() -> anyhow::Result<Option<Self>> {
        Self::load_from(&Self::path())
    }

    /// Load from a specific path.
    ///
    /// A missing file is `Ok(None)`, but a *malformed* one is an error rather
    /// than a silent default — unlike `Session::load`, which shrugs and
    /// starts fresh. Shrugging here would drop every stored key and present
    /// as "all your devices need re-pairing", hiding the real cause. Better
    /// to surface it and leave the file untouched for the user to inspect.
    pub fn load_from(path: &Path) -> anyhow::Result<Option<Self>> {
        let json = match std::fs::read_to_string(path) {
            Ok(json) => json,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(anyhow::Error::from(e)),
        };
        let parsed = serde_json::from_str(&json)
            .map_err(|e| anyhow::anyhow!("{} is corrupt: {e}", path.display()))?;
        Ok(Some(parsed))
    }

    /// Persist to the default path.
    pub fn save(&self) -> anyhow::Result<()> {
        self.save_to(&Self::path())
    }

    /// Persist to a specific path, atomically and (on unix) `0600`.
    ///
    /// The temp file is created in the *same directory* as the target, since
    /// `rename` is only atomic within a filesystem, and it is created with
    /// the restrictive mode from the start — creating it world-readable and
    /// chmod'ing afterwards leaves a window where the key is readable.
    pub fn save_to(&self, path: &Path) -> anyhow::Result<()> {
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;
        // An exclusive, randomly named file starts owner-only on Unix.
        // Dropping it cleans up on every error, including a failed rename.
        let mut staged = tempfile::NamedTempFile::new_in(parent)?;
        staged.write_all(serde_json::to_string_pretty(self)?.as_bytes())?;
        staged.as_file().sync_all()?;
        staged.persist(path).map_err(|error| error.error)?;
        Ok(())
    }

    pub fn peer(&self, device_id: &str) -> Option<&TrustedPeer> {
        self.peers.iter().find(|p| p.device_id == device_id)
    }

    /// Add a peer, or replace the entry for a device that re-paired.
    ///
    /// Re-pairing mints a fresh key, so the old one must go rather than
    /// accumulate — two entries for one device would make verification
    /// depend on iteration order.
    pub fn upsert_peer(&mut self, peer: TrustedPeer) {
        match self.peers.iter_mut().find(|p| p.device_id == peer.device_id) {
            Some(existing) => *existing = peer,
            None => self.peers.push(peer),
        }
    }

    /// Forget a peer. Returns whether it was there.
    pub fn remove_peer(&mut self, device_id: &str) -> bool {
        let before = self.peers.len();
        self.peers.retain(|p| p.device_id != device_id);
        self.peers.len() != before
    }
}


// ── The store ───────────────────────────────────────────────────

/// A [`TrustFile`] that remembers where it came from.
///
/// `TrustFile::save` writes to [`TrustFile::path`], which is derived from
/// `config_dir()` and therefore from `HOME`. That is right for the running
/// app and wrong for everything else: a test that exercised pairing would
/// quietly overwrite the developer's own keys, and a second library opened
/// from a different directory would share one credential store with the
/// first.
///
/// Pairing writes secrets, so "remember to call `save_to` with the right
/// path" is not a safe interface. This one carries the path with the data and
/// persists on every mutation, so there is no unsaved state to lose and no
/// path to get wrong.
pub struct TrustStore {
    path: PathBuf,
    file: TrustFile,
    unavailable_reason: Option<String>,
}

impl TrustStore {
    /// Load the store at `path`, creating an empty one for this device if the
    /// file does not exist yet.
    ///
    /// A *corrupt* file is still an error — see [`TrustFile::load_from`].
    /// Starting fresh there would present as "every device needs re-pairing"
    /// while hiding the reason.
    pub fn open(
        path: PathBuf,
        device_id: impl Into<String>,
        device_name: impl Into<String>,
    ) -> anyhow::Result<Self> {
        let file = TrustFile::load_from(&path)?
            .unwrap_or_else(|| TrustFile::new(device_id, device_name));
        Ok(Self { path, file, unavailable_reason: None })
    }

    /// Keep the local identity available after a load error, with no trusted
    /// peers and no permission to overwrite the unreadable file.
    pub fn unavailable(device_id: &str, device_name: &str, reason: String) -> Self {
        Self {
            path: TrustFile::path(),
            file: TrustFile::new(device_id, device_name),
            unavailable_reason: Some(reason),
        }
    }

    pub fn unavailable_reason(&self) -> Option<&str> {
        self.unavailable_reason.as_deref()
    }

    /// The store at the default location.
    pub fn open_default(
        device_id: impl Into<String>,
        device_name: impl Into<String>,
    ) -> anyhow::Result<Self> {
        Self::open(TrustFile::path(), device_id, device_name)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn device_id(&self) -> &str {
        &self.file.device_id
    }

    pub fn peer(&self, device_id: &str) -> Option<&TrustedPeer> {
        self.file.peer(device_id)
    }

    pub fn peers(&self) -> &[TrustedPeer] {
        &self.file.peers
    }

    /// Publish a changed snapshot in memory only after its file is in place.
    /// Even no-op mutations must report an unavailable store to their callers.
    fn edit(&mut self, change: impl FnOnce(&mut TrustFile) -> bool) -> anyhow::Result<bool> {
        if let Some(reason) = self.unavailable_reason() {
            anyhow::bail!("trust store unavailable: {reason}");
        }
        let mut next = self.file.clone();
        let changed = change(&mut next);
        if changed {
            next.save_to(&self.path)?;
            self.file = next;
        }
        Ok(changed)
    }

    /// Store a peer's key and persist immediately.
    pub fn upsert_peer(&mut self, peer: TrustedPeer) -> anyhow::Result<()> {
        self.edit(|file| {
            file.upsert_peer(peer);
            true
        })?;
        Ok(())
    }

    /// Forget a peer. Returns whether it was there.
    pub fn remove_peer(&mut self, device_id: &str) -> anyhow::Result<bool> {
        self.edit(|file| file.remove_peer(device_id))
    }

    /// Record the address a peer was last reached at, if it changed.
    ///
    /// Skips the write when nothing moved: this is called after every
    /// successful pass, and rewriting a key file every few minutes for no
    /// reason is a needless chance to be interrupted mid-rename.
    pub fn note_address(&mut self, device_id: &str, address: &str) -> anyhow::Result<()> {
        self.edit(|file| {
            let Some(peer) = file.peers.iter_mut().find(|p| p.device_id == device_id) else {
                return false;
            };
            if peer.address.as_deref() == Some(address) {
                return false;
            }
            peer.address = Some(address.to_owned());
            true
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> TrustFile {
        let mut file = TrustFile::new("dev-a", "Workstation");
        file.upsert_peer(TrustedPeer {
            device_id: "dev-b".into(),
            key: PeerKey::from_bytes([7u8; 32]),
            address: Some("192.168.1.31:7645".into()),
        });
        file
    }

    #[test]
    fn round_trips_through_disk() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sync_trust.json");
        sample().save_to(&path).unwrap();

        let loaded = TrustFile::load_from(&path).unwrap().expect("file exists");
        assert_eq!(loaded.device_id, "dev-a");
        assert_eq!(loaded.device_name, "Workstation");
        let peer = loaded.peer("dev-b").expect("peer survived the round trip");
        assert_eq!(peer.key.as_bytes(), &[7u8; 32]);
        assert_eq!(peer.address.as_deref(), Some("192.168.1.31:7645"));
    }

    #[cfg(unix)]
    #[test]
    fn is_written_owner_only() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sync_trust.json");
        sample().save_to(&path).unwrap();

        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "trust file must not be group- or world-readable");
    }

    #[cfg(unix)]
    #[test]
    fn overwrite_keeps_owner_only_mode() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sync_trust.json");
        sample().save_to(&path).unwrap();
        // Re-pairing rewrites the file; the rename must not import a looser
        // mode from anywhere.
        sample().save_to(&path).unwrap();

        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn save_never_reuses_a_preexisting_staging_path() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sync_trust.json");
        let old_temp = path.with_extension("json.tmp");
        std::fs::write(&old_temp, b"unrelated file").unwrap();
        sample().save_to(&path).unwrap();
        assert_eq!(std::fs::read(old_temp).unwrap(), b"unrelated file");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn missing_file_is_not_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nope.json");
        assert!(TrustFile::load_from(&missing).unwrap().is_none());
    }

    #[test]
    fn corrupt_file_is_an_error_not_a_silent_reset() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sync_trust.json");
        std::fs::write(&path, "{ not json").unwrap();
        assert!(
            TrustFile::load_from(&path).is_err(),
            "a corrupt trust file must surface, not present as 'never paired'"
        );
    }

    #[test]
    fn re_pairing_replaces_the_key_rather_than_duplicating_the_peer() {
        let mut file = sample();
        file.upsert_peer(TrustedPeer {
            device_id: "dev-b".into(),
            key: PeerKey::from_bytes([9u8; 32]),
            address: None,
        });
        assert_eq!(file.peers.len(), 1);
        assert_eq!(file.peer("dev-b").unwrap().key.as_bytes(), &[9u8; 32]);
    }

    #[test]
    fn removing_a_peer_reports_whether_it_existed() {
        let mut file = sample();
        assert!(file.remove_peer("dev-b"));
        assert!(!file.remove_peer("dev-b"));
        assert!(file.peer("dev-b").is_none());
    }

    #[test]
    fn key_is_redacted_in_debug_output() {
        let rendered = format!("{:?}", sample());
        assert!(!rendered.contains("BwcH"), "base64 of the key leaked into Debug");
        assert!(rendered.contains("<redacted>"));
    }

    #[test]
    fn a_wrong_length_key_is_rejected_on_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sync_trust.json");
        std::fs::write(
            &path,
            r#"{"device_id":"a","device_name":"A",
                "peers":[{"device_id":"b","key":"c2hvcnQ="}]}"#,
        )
        .unwrap();
        assert!(TrustFile::load_from(&path).is_err());
    }
}

#[cfg(test)]
mod store_tests {
    use super::*;

    fn store(dir: &tempfile::TempDir) -> TrustStore {
        TrustStore::open(dir.path().join("sync_trust.json"), "dev-a", "Workstation").expect("open")
    }

    #[test]
    fn a_missing_file_opens_as_an_empty_store_for_this_device() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(&dir);
        assert_eq!(store.device_id(), "dev-a");
        assert!(store.peers().is_empty());
        assert!(!store.path().exists(), "opening must not create the file");
    }

    #[test]
    fn upsert_persists_immediately_and_survives_a_reopen() {
        // The point of the type: there is no unsaved state to lose, so a
        // pairing completed a millisecond before a crash is still a pairing.
        let dir = tempfile::tempdir().unwrap();
        let mut first = store(&dir);
        first
            .upsert_peer(TrustedPeer {
                device_id: "dev-b".into(),
                key: PeerKey::from_bytes([9u8; 32]),
                address: None,
            })
            .unwrap();
        drop(first);

        let reopened = store(&dir);
        assert_eq!(
            reopened.peer("dev-b").expect("peer survived").key.as_bytes(),
            &[9u8; 32]
        );
    }

    #[test]
    fn writes_land_at_the_stores_own_path_not_the_config_dir() {
        // The regression this guards: `TrustFile::save` keys off HOME, so a
        // test exercising pairing would overwrite the developer's own keys.
        let dir = tempfile::tempdir().unwrap();
        let mut store = store(&dir);
        store
            .upsert_peer(TrustedPeer {
                device_id: "dev-b".into(),
                key: PeerKey::from_bytes([1u8; 32]),
                address: None,
            })
            .unwrap();
        assert!(dir.path().join("sync_trust.json").exists());
    }

    #[test]
    fn note_address_only_writes_when_something_moved() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = store(&dir);
        store
            .upsert_peer(TrustedPeer {
                device_id: "dev-b".into(),
                key: PeerKey::from_bytes([2u8; 32]),
                address: None,
            })
            .unwrap();

        store.note_address("dev-b", "192.168.1.31:7645").unwrap();
        let stamp = std::fs::metadata(store.path()).unwrap().modified().unwrap();

        // A no-op update must not rewrite the file at all.
        store.note_address("dev-b", "192.168.1.31:7645").unwrap();
        assert_eq!(
            std::fs::metadata(store.path()).unwrap().modified().unwrap(),
            stamp
        );
        assert_eq!(
            store.peer("dev-b").unwrap().address.as_deref(),
            Some("192.168.1.31:7645")
        );
    }

    #[test]
    fn failed_publication_keeps_the_last_persisted_trust_and_cleans_up() {
        let dir = tempfile::tempdir().unwrap();
        let mut trust = store(&dir);
        let mut peer = TrustedPeer {
            device_id: "dev-b".into(),
            key: PeerKey::from_bytes([1; 32]),
            address: None,
        };
        trust.upsert_peer(peer.clone()).unwrap();
        // Force publication to fail even when tests run with elevated privileges.
        let saved = dir.path().join("saved");
        std::fs::rename(trust.path(), &saved).unwrap();
        std::fs::create_dir(trust.path()).unwrap();
        peer.key = PeerKey::from_bytes([9; 32]);
        assert!(trust.upsert_peer(peer.clone()).is_err());
        assert_eq!(trust.peer("dev-b").unwrap().key.as_bytes(), &[1; 32]);
        peer.device_id = "dev-c".into();
        assert!(trust.upsert_peer(peer).is_err());
        assert!(trust.peer("dev-c").is_none());
        assert!(trust.note_address("dev-b", "127.0.0.1:1234").is_err());
        assert!(trust.peer("dev-b").unwrap().address.is_none());
        assert!(trust.remove_peer("dev-b").is_err());
        assert!(trust.peer("dev-b").is_some());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);

        std::fs::remove_dir(trust.path()).unwrap();
        std::fs::rename(saved, trust.path()).unwrap();
        trust.note_address("dev-b", "127.0.0.1:1234").unwrap();
        let reopened = store(&dir);
        assert_eq!(reopened.peers().len(), 1);
        let peer = reopened.peer("dev-b").unwrap();
        assert_eq!(peer.key.as_bytes(), &[1; 32]);
        assert_eq!(peer.address.as_deref(), Some("127.0.0.1:1234"));
    }

    #[test]
    fn unavailable_store_rejects_all_mutations_and_preserves_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let mut trust = TrustStore::unavailable("dev-a", "Workstation", "corrupt file".into());
        trust.path = dir.path().join("sync_trust.json");
        std::fs::write(trust.path(), b"corrupt").unwrap();
        assert_eq!(trust.device_id(), "dev-a");
        assert_eq!(trust.unavailable_reason(), Some("corrupt file"));
        assert!(trust.remove_peer("unknown").is_err());
        assert!(trust.note_address("unknown", "127.0.0.1:1234").is_err());
        assert!(trust.upsert_peer(TrustedPeer {
            device_id: "dev-b".into(),
            key: PeerKey::from_bytes([9; 32]),
            address: None,
        }).is_err());
        assert!(trust.peers().is_empty());
        assert_eq!(std::fs::read(trust.path()).unwrap(), b"corrupt");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn removing_an_unknown_peer_neither_errors_nor_writes() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = store(&dir);
        assert!(!store.remove_peer("nobody").unwrap());
        assert!(!store.path().exists());
    }
}
