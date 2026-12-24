//! File and folder operations of the Files panel.
//! Nothing here overwrites a file or deletes one for good: an existing name is an error, and "delete" means the Trash.
use crate::navigator::{is_readable_note_path, should_skip_dir};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

/// Checks a name typed by the user and returns it trimmed.
fn check_name(name: &str) -> Result<&str, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("Enter a name.".to_string());
    }
    if name.starts_with('.') {
        return Err("Names that start with a dot are hidden in Files. Choose another name.".to_string());
    }
    let forbidden = |c: char| {
        matches!(c, '/' | '\\' | ':') || c.is_control() || (cfg!(windows) && matches!(c, '<' | '>' | '"' | '|' | '?' | '*'))
    };
    if let Some(c) = name.chars().find(|c| forbidden(*c)) {
        return Err(if c.is_control() {
            "The name contains a control character.".to_string()
        } else {
            format!("A name cannot contain “{c}”.")
        });
    }
    if cfg!(windows) {
        let stem = name.split('.').next().unwrap_or("").trim_end().to_ascii_uppercase();
        let numbered = |prefix: &str| {
            stem.strip_prefix(prefix)
                .is_some_and(|n| n.len() == 1 && n.chars().all(|c| c.is_ascii_digit()))
        };
        if name.ends_with('.')
            || ["CON", "PRN", "AUX", "NUL"].contains(&stem.as_str())
            || numbered("COM")
            || numbered("LPT")
        {
            return Err(format!("Windows does not allow the name “{name}”."));
        }
    }
    Ok(name)
}

fn check_folder_name(name: &str) -> Result<&str, String> {
    let name = check_name(name)?;
    if should_skip_dir(name) {
        return Err(format!("Files does not show folders named “{name}”. Choose another name."));
    }
    Ok(name)
}

/// Files shows only notes, so a name without a note extension gets `ext`.
fn note_name(name: &str, ext: &str) -> Result<String, String> {
    let name = check_name(name)?;
    if is_readable_note_path(Path::new(name)) {
        return Ok(name.to_string());
    }
    Ok(format!("{}.{ext}", name.trim_end_matches('.')))
}

fn display_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| path.to_string_lossy().to_string())
}

fn already_exists(path: &Path) -> String {
    format!("“{}” already exists in this folder.", display_name(path))
}

/// Refuses a disk root and the home folder.
fn check_source(path: &Path) -> Result<PathBuf, String> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    let (Some(parent), Some(name)) = (parent, path.file_name()) else {
        return Err("This folder cannot be changed.".to_string());
    };
    std::fs::symlink_metadata(path).map_err(|_| format!("“{}” no longer exists.", display_name(path)))?;
    // Resolve the parent only: a symlink itself is changed, never its target.
    let real = std::fs::canonicalize(parent).map_err(|e| e.to_string())?.join(name);
    if dirs::home_dir().is_some_and(|h| std::fs::canonicalize(&h).unwrap_or(h) == real) {
        return Err("The home folder cannot be changed.".to_string());
    }
    Ok(real)
}

fn check_target_dir(dir: &Path) -> Result<PathBuf, String> {
    let dir = std::fs::canonicalize(dir).map_err(|_| format!("“{}” no longer exists.", display_name(dir)))?;
    if !dir.is_dir() {
        return Err(format!("“{}” is not a folder.", display_name(&dir)));
    }
    Ok(dir)
}

/// `a.md` and `A.md` are one file on most Mac and Windows disks, so the new name seems to exist already.
fn only_case_differs(from: &Path, to: &Path) -> bool {
    from.parent() == to.parent()
        && display_name(from).to_lowercase() == display_name(to).to_lowercase()
        && std::fs::canonicalize(from).ok() == std::fs::canonicalize(to).ok()
}

fn move_without_overwrite(from: &Path, to: &Path) -> Result<PathBuf, String> {
    if from == to {
        return Ok(to.to_path_buf());
    }
    if std::fs::symlink_metadata(to).is_ok() && !only_case_differs(from, to) {
        return Err(already_exists(to));
    }
    std::fs::rename(from, to).map_err(|e| match e.kind() {
        ErrorKind::CrossesDevices => "Moving to another disk is not supported.".to_string(),
        _ => format!("Could not move “{}”: {e}", display_name(from)),
    })?;
    Ok(to.to_path_buf())
}

/// Creates a note that starts with its name as the heading.
pub fn create_note(dir: &Path, name: &str) -> Result<PathBuf, String> {
    let path = check_target_dir(dir)?.join(note_name(name, "md")?);
    let mut file = create_new(&path)?;
    let title = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    file.write_all(format!("# {title}\n\n").as_bytes()).map_err(|e| e.to_string())?;
    Ok(path)
}

fn create_new(path: &Path) -> Result<File, String> {
    OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| match e.kind() {
        ErrorKind::AlreadyExists => already_exists(path),
        _ => format!("Could not create “{}”: {e}", display_name(path)),
    })
}

pub fn create_folder(dir: &Path, name: &str) -> Result<PathBuf, String> {
    let path = check_target_dir(dir)?.join(check_folder_name(name)?);
    std::fs::create_dir(&path).map_err(|e| match e.kind() {
        ErrorKind::AlreadyExists => already_exists(&path),
        _ => format!("Could not create “{}”: {e}", display_name(&path)),
    })?;
    Ok(path)
}

/// Renames in place. A file keeps its extension when the new name has none that Files shows.
pub fn rename(path: &Path, new_name: &str) -> Result<PathBuf, String> {
    let from = check_source(path)?;
    let name = if from.is_dir() {
        check_folder_name(new_name)?.to_string()
    } else {
        let ext = from.extension().map(|e| e.to_string_lossy().to_string()).unwrap_or_else(|| "md".to_string());
        note_name(new_name, &ext)?
    };
    move_without_overwrite(&from, &from.with_file_name(name))
}

pub fn move_into(path: &Path, dir: &Path) -> Result<PathBuf, String> {
    let from = check_source(path)?;
    let dir = check_target_dir(dir)?;
    if dir.starts_with(&from) {
        return Err("A folder cannot be moved into itself.".to_string());
    }
    let to = dir.join(from.file_name().unwrap_or_default());
    move_without_overwrite(&from, &to)
}

/// Undoes a rename, a move, or (where the system tells the place in the Trash) a delete.
pub fn put_back(from: &Path, to: &Path) -> Result<PathBuf, String> {
    let from = check_source(from)?;
    let (Some(parent), Some(name)) = (to.parent(), to.file_name()) else {
        return Err("This place cannot be used.".to_string());
    };
    let to = check_target_dir(parent)?.join(name);
    if to.starts_with(&from) && to != from {
        return Err("A folder cannot be moved into itself.".to_string());
    }
    move_without_overwrite(&from, &to)
}

/// Copies a file next to itself: `a copy.md`, `a copy 2.md`, ...
pub fn duplicate(path: &Path) -> Result<PathBuf, String> {
    let from = check_source(path)?;
    let mut source = File::open(&from).map_err(|e| e.to_string())?;
    if !from.is_file() {
        return Err("Only files can be duplicated.".to_string());
    }
    let stem = from.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let ext = from.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
    for n in 1..1000 {
        let suffix = if n == 1 { " copy".to_string() } else { format!(" copy {n}") };
        let to = from.with_file_name(format!("{stem}{suffix}{ext}"));
        match OpenOptions::new().write(true).create_new(true).open(&to) {
            Ok(mut out) => {
                std::io::copy(&mut source, &mut out).map_err(|e| e.to_string())?;
                return Ok(to);
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("Could not create “{}”: {e}", display_name(&to))),
        }
    }
    Err("There are too many copies of this file.".to_string())
}

/// Files under a folder, also those that Files does not show. Stops counting at `limit`.
pub fn count_files(dir: &Path, limit: usize) -> usize {
    let mut count = 0;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            match entry.file_type() {
                Ok(t) if t.is_dir() => stack.push(entry.path()),
                _ => count += 1,
            }
            if count >= limit {
                return count;
            }
        }
    }
    count
}

/// Moves to the Trash. Returns the new place when the system tells it, so that it can be put back.
pub fn trash(path: &Path) -> Result<Option<PathBuf>, String> {
    let path = check_source(path)?;
    move_to_trash(&path).map_err(|e| format!("Could not move “{}” to the Trash: {e}", display_name(&path)))
}

#[cfg(target_os = "macos")]
fn move_to_trash(path: &Path) -> Result<Option<PathBuf>, String> {
    use objc2_foundation::{NSFileManager, NSString, NSURL};
    let url = NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
    let mut place = None;
    NSFileManager::defaultManager()
        .trashItemAtURL_resultingItemURL_error(&url, Some(&mut place))
        .map_err(|e| e.localizedDescription().to_string())?;
    Ok(place.and_then(|u| u.path()).map(|p| PathBuf::from(p.to_string())))
}

#[cfg(target_os = "linux")]
fn move_to_trash(path: &Path) -> Result<Option<PathBuf>, String> {
    use gio::prelude::FileExt;
    gio::File::for_path(path)
        .trash(gio::Cancellable::NONE)
        .map_err(|e| e.message().to_string())?;
    Ok(None)
}

#[cfg(windows)]
fn move_to_trash(path: &Path) -> Result<Option<PathBuf>, String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    // The path goes through the environment, so PowerShell never reads it as code.
    let script = "$ErrorActionPreference='Stop'; Add-Type -AssemblyName Microsoft.VisualBasic; \
        $p=$env:MARKLENS_TRASH_PATH; $fs=[Microsoft.VisualBasic.FileIO.FileSystem]; \
        if (Test-Path -LiteralPath $p -PathType Container) { $fs::DeleteDirectory($p,'OnlyErrorDialogs','SendToRecycleBin') } \
        else { $fs::DeleteFile($p,'OnlyErrorDialogs','SendToRecycleBin') }";
    let plain = path.to_string_lossy().trim_start_matches(r"\\?\").to_string();
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .env("MARKLENS_TRASH_PATH", plain)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| e.to_string())?;
    if out.status.success() && std::fs::symlink_metadata(path).is_err() {
        Ok(None)
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("marklens-file-ops-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::canonicalize(dir).unwrap()
    }
    fn read(p: &Path) -> String {
        std::fs::read_to_string(p).unwrap()
    }

    #[test]
    fn creates_notes_and_folders_but_never_over_something() {
        let d = temp("create");
        let note = create_note(&d, "  Toplantı notu ").unwrap();
        assert_eq!(note, d.join("Toplantı notu.md"));
        assert_eq!(read(&note), "# Toplantı notu\n\n");
        assert_eq!(create_note(&d, "plan v1.2").unwrap(), d.join("plan v1.2.md"));
        assert_eq!(create_note(&d, "liste.txt").unwrap(), d.join("liste.txt"));
        std::fs::write(&note, "mine").unwrap();
        assert!(create_note(&d, "Toplantı notu").unwrap_err().contains("already exists"));
        assert_eq!(read(&note), "mine");

        let sub = create_folder(&d, "Fikirler").unwrap();
        assert!(sub.is_dir());
        assert!(create_folder(&d, "Fikirler").unwrap_err().contains("already exists"));
        for bad in ["", "  ", "..", ".hidden", "a/b", "a\\b", "a:b", "a\nb"] {
            assert!(create_note(&d, bad).is_err(), "{bad:?}");
            assert!(create_folder(&d, bad).is_err(), "{bad:?}");
        }
        assert!(create_folder(&d, "node_modules").unwrap_err().contains("does not show"));
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 4);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn renames_without_overwriting() {
        let d = temp("rename");
        let a = create_note(&d, "a").unwrap();
        let b = create_note(&d, "b").unwrap();
        assert!(rename(&a, "b").unwrap_err().contains("already exists"));
        assert_eq!((read(&a), read(&b)), ("# a\n\n".into(), "# b\n\n".into()));
        assert_eq!(rename(&a, "a.md").unwrap(), a);
        let upper = rename(&a, "A").unwrap();
        let names: Vec<String> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        assert!(names.contains(&"A.md".to_string()) && names.len() == 2, "{names:?}");
        let txt = rename(&upper, "c.txt").unwrap();
        assert_eq!(rename(&txt, "d").unwrap(), d.join("d.txt"));
        assert!(rename(&txt, "e").unwrap_err().contains("no longer exists"));

        let sub = create_folder(&d, "x").unwrap();
        create_note(&sub, "in").unwrap();
        assert!(rename(&sub, "build").is_err());
        assert!(rename(&sub, "y").unwrap().join("in.md").is_file());
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn moves_and_puts_back() {
        let d = temp("move");
        let (x, y) = (create_folder(&d, "x").unwrap(), create_folder(&d, "y").unwrap());
        let a = create_note(&x, "a").unwrap();
        let moved = move_into(&a, &y).unwrap();
        assert_eq!(moved, y.join("a.md"));
        assert_eq!(put_back(&moved, &a).unwrap(), a);
        std::fs::write(y.join("a.md"), "other").unwrap();
        assert!(move_into(&a, &y).unwrap_err().contains("already exists"));
        assert_eq!(read(&y.join("a.md")), "other");
        assert!(move_into(&x, &x).unwrap_err().contains("into itself"));
        let deep = create_folder(&x, "deep").unwrap();
        assert!(move_into(&x, &deep).unwrap_err().contains("into itself"));
        assert!(move_into(&a, &moved).unwrap_err().contains("not a folder"));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn duplicates_with_a_free_name_and_counts_hidden_files() {
        let d = temp("dup");
        let a = create_note(&d, "a").unwrap();
        assert_eq!(duplicate(&a).unwrap(), d.join("a copy.md"));
        assert_eq!(duplicate(&a).unwrap(), d.join("a copy 2.md"));
        assert_eq!(read(&d.join("a copy 2.md")), read(&a));
        assert!(duplicate(&d).is_err());
        std::fs::create_dir(d.join(".git")).unwrap();
        std::fs::write(d.join(".git/config"), "").unwrap();
        assert_eq!((count_files(&d, 100), count_files(&d, 2)), (4, 2));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn refuses_a_disk_root_and_the_home_folder() {
        assert!(check_source(Path::new("/")).is_err());
        assert!(check_source(&dirs::home_dir().unwrap()).unwrap_err().contains("home folder"));
    }

    /// Uses the real Trash and takes the file out again.
    #[cfg(target_os = "macos")]
    #[test]
    fn trash_tells_the_place_for_undo() {
        let d = temp("trash");
        let a = create_note(&d, "marklens-trash-test").unwrap();
        let place = trash(&a).unwrap().expect("place in the Trash");
        assert!(!a.exists());
        assert_eq!(put_back(&place, &a).unwrap(), a);
        assert_eq!(read(&a), "# marklens-trash-test\n\n");
        std::fs::remove_dir_all(d).unwrap();
    }
}
