//! No device backend on this platform: nothing is ever attached.

use std::time::Duration;

use crate::{DeviceInfo, OpenStatus, RemoteFile};

pub fn start_watching() {}

pub fn devices() -> Vec<DeviceInfo> {
    Vec::new()
}

pub fn generation() -> u64 {
    0
}

pub struct Session {
    device: DeviceInfo,
}

impl Session {
    pub fn open(
        _id: &str,
        _timeout: Duration,
        _on_status: &mut dyn FnMut(OpenStatus),
        _cancelled: &dyn Fn() -> bool,
    ) -> anyhow::Result<Self> {
        anyhow::bail!("importing from attached devices is not supported on this platform yet")
    }

    pub fn device(&self) -> &DeviceInfo {
        &self.device
    }

    pub fn files(&self) -> &[RemoteFile] {
        &[]
    }

    pub fn read(&self, _index: usize, _timeout: Duration) -> anyhow::Result<Vec<u8>> {
        anyhow::bail!("no device backend on this platform")
    }
}
