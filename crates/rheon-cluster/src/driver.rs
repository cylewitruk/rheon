//! What drives a device, as a description says it.

use serde_json::{Map, Value};

/// What drives a device: its name, and which of the devices that it drives is meant. It opens nothing, so a device can be described where
/// nothing could drive it.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't drive a device",
    note = "a backend's crate has its driver"
)]
pub trait Driver {
    /// Its name, as a device's `backend` says it.
    const NAME: &'static str;

    /// Returns the default name of the device: [`NAME`](Self::NAME), unless the driver overrides it. Include the ordinal if the driver supports
    /// several devices, as in `cuda0`, and don't use dots.
    fn label(&self) -> String {
        Self::NAME.to_owned()
    }

    /// What tells one device from another, such as an ordinal. It is written beside `backend`, `memory` and `own_memory_gib`, so none of
    /// it is called so.
    fn options(&self) -> Map<String, Value> {
        Map::new()
    }
}
