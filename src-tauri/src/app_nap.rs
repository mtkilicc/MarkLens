//! Keeps macOS from slowing the process down while a long job runs behind other windows (App Nap).

/// Held for the duration of the job; dropping it lets the system manage the app as usual again.
pub struct Activity {
    #[cfg(target_os = "macos")]
    token: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_foundation::NSObjectProtocol>>,
}

// SAFETY: the token is opaque and only handed back to NSProcessInfo, which is thread-safe; an activity
// may be ended on another thread than the one that began it.
#[cfg(target_os = "macos")]
unsafe impl Send for Activity {}

/// The Mac may still go to sleep when idle.
pub fn prevent(reason: &str) -> Activity {
    #[cfg(target_os = "macos")]
    {
        use objc2_foundation::{NSActivityOptions, NSProcessInfo, NSString};
        let token = NSProcessInfo::processInfo().beginActivityWithOptions_reason(
            NSActivityOptions::UserInitiatedAllowingIdleSystemSleep,
            &NSString::from_str(reason),
        );
        Activity { token }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = reason;
        Activity {}
    }
}

impl Drop for Activity {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        // SAFETY: `token` came from beginActivityWithOptions and is ended exactly once.
        unsafe {
            objc2_foundation::NSProcessInfo::processInfo().endActivity(&self.token);
        }
    }
}
