//! When a measured decision may be reused, and when it must be re-taken.
//!
//! Measuring is what makes Blaze correct; **not re-measuring** is what makes it
//! affordable. A plan chosen for one shape on one device under one revision is
//! not automatically right for another, and reusing it blindly would trade the
//! project's whole argument for a cache hit.
//!
//! The contract is the record of what a choice depended on. Reuse is permitted
//! only while every condition still holds; anything else re-opens selection.
//!
//! This is also the layer that keeps the cost claim honest. Selection pays for
//! itself in about fourteen seconds of training on the measured workload — but
//! only if it happens once. A contract too loose reuses a stale winner and
//! quietly loses the speedup it claims; one too tight re-selects constantly and
//! spends more than it saves. Both failures are silent, which is why the
//! conditions are enumerated explicitly rather than hashed into one opaque key.

pub mod check_contract_holds;
pub mod define_validity_contract;

pub use check_contract_holds::{BreakReason, ContractCheck, check};
pub use define_validity_contract::{DeviceIdentity, ValidityContract, WorkloadShape};
