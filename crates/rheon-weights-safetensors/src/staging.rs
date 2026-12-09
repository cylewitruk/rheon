//! Folders published whole or not at all: written in a staging folder beside their destination, then renamed into place.
//!
//! One writer at a time stages under a lock file. It names its staging folder there before making it, and proves the folder its
//! own with a file holding its token; a folder a writer that died left behind is removed by the next, which finds it named there.
//! Publishing is one rename that refuses to replace anything.

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt as _;
#[cfg(any(target_os = "macos", target_os = "linux"))]
use std::{ffi::CString, os::unix::ffi::OsStrExt as _};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read as _, Seek as _, SeekFrom, Write as _},
    path::{Path, PathBuf},
    process,
};

use rheon_core::{Error, Result};

/// Where a writer stages its folders: the lock file it records in, the prefix of its staging folders' names, beside their
/// destination, and the name of the file in a staging folder that proves it the writer's.
#[derive(Clone, Copy, Debug)]
pub struct Stage<'a> {
    /// The lock file.
    pub lock: &'a Path,
    /// The staging folders' prefix.
    pub prefix: &'a str,
    /// The proving file's name.
    pub owner: &'a str,
}

/// A staging folder of this writer's, under its lock; removed when dropped unless published.
#[derive(Debug)]
pub struct Staging {
    // Before the lock, so a failed folder is removed under it.
    folder: Guard,
    lock: File,
    dest: PathBuf,
}

/// A staging folder, removed when dropped unless published.
#[derive(Debug)]
struct Guard(PathBuf, bool);

impl Drop for Guard {
    fn drop(&mut self) {
        if !self.1 {
            drop(fs::remove_dir_all(&self.0));
        }
    }
}

impl Staging {
    /// A staging folder for `dest`, which must not exist, as `stage` says: takes the lock, waiting for another writer; removes the
    /// staging folder a writer that died left behind, refusing one that holds any of `sources`; names a new one in the lock file,
    /// calling `naming` before each attempt to make it; then makes it, with its proving file, synced.
    pub fn begin(
        stage: &Stage<'_>,
        dest: &Path,
        sources: &[&Path],
        mut naming: impl FnMut(),
    ) -> Result<Self> {
        let parent = parent_of(dest);
        let mut options = OpenOptions::new();
        options.create(true).truncate(false).read(true).write(true);
        // A link in the lock's place is refused.
        #[cfg(unix)]
        options.custom_flags(libc::O_NOFOLLOW);
        let mut lock = options.open(stage.lock)?;
        lock.lock()?;
        let foreign = || {
            Error::InvalidConfig(format!(
                "the lock file for {} isn't this tool's",
                dest.display()
            ))
        };
        // The staging folder the lock file names was made by a writer that died: under the lock, none lives.
        let mut recorded = String::new();
        lock.read_to_string(&mut recorded).map_err(|_| foreign())?;
        match Record::parse(&recorded) {
            Record::Unknown => return Err(foreign()),
            Record::Staged(token) => {
                let left = parent.join(format!("{}{token}", stage.prefix));
                left_behind(&left, token, stage.owner, sources)?;
            }
            Record::None => {}
        }
        if fs::symlink_metadata(dest).is_ok() {
            return Err(Error::InvalidConfig(format!(
                "{} exists already",
                dest.display()
            )));
        }
        // A staging folder of this writer's own, named in the lock file before it exists; one already there is someone else's.
        let mut tried = 0u32;
        let (folder, token) = loop {
            // A fresh random nonce each attempt, so that no other folder, a published one's included, holds this token.
            let token = format!("{}-{tried}-{}", process::id(), nonce()?);
            let folder = parent.join(format!("{}{token}", stage.prefix));
            record(&mut lock, &token)?;
            naming();
            match fs::create_dir(&folder) {
                Ok(()) => break (folder, token),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists && tried < 64 => {
                    record(&mut lock, "")?;
                    tried += 1;
                }
                Err(error) => {
                    record(&mut lock, "")?;
                    return Err(error.into());
                }
            }
        };
        let staging = Self {
            folder: Guard(folder.clone(), false),
            lock,
            dest: dest.to_path_buf(),
        };
        // The proof that this writer made the folder, for a later one that finds it left behind.
        write_synced(&folder.join(stage.owner), token.as_bytes())?;
        File::open(&folder)?.sync_all()?;
        Ok(staging)
    }

    /// The staging folder.
    pub fn path(&self) -> &Path {
        &self.folder.0
    }

    /// Publishes the folder at its destination with one rename that refuses to replace anything, then syncs its parent. Still
    /// named in the lock file until [`Published::finish`].
    pub fn publish(mut self) -> Result<Published> {
        rename_new(&self.folder.0, &self.dest)?;
        self.folder.1 = true;
        if let Err(error) = File::open(parent_of(&self.dest)).and_then(|parent| parent.sync_all()) {
            return Err(Error::Backend(format!(
                "{} is published, but syncing its folder failed: {error}",
                self.dest.display()
            )));
        }
        Ok(Published {
            lock: self.lock,
            dest: self.dest,
        })
    }
}

/// A published folder whose staging token the lock file still names.
#[derive(Debug)]
pub struct Published {
    lock: File,
    dest: PathBuf,
}

impl Published {
    /// Clears the lock file's record.
    pub fn finish(mut self) -> Result<()> {
        record(&mut self.lock, "").map_err(|error| {
            Error::Backend(format!(
                "{} is published, but clearing its lock file's record failed: {error}",
                self.dest.display()
            ))
        })
    }
}

/// A random number from the system.
pub fn nonce() -> Result<u64> {
    let mut bytes = [0; 8];
    File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

/// Writes `bytes` to a new file at `path`, and syncs it.
pub fn write_synced(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = File::create(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

/// The folder `path` is in, and its own name: a folder's, so UTF-8.
pub fn parent_and_name(path: &Path) -> Result<(PathBuf, String)> {
    let name = (path.file_name())
        .and_then(|name| name.to_str())
        .ok_or_else(|| Error::InvalidConfig(format!("{} names no folder", path.display())))?;
    Ok((parent_of(path).to_path_buf(), name.to_owned()))
}

/// The folder `path` is in: the working folder if it names none.
fn parent_of(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

/// Names the staging folder of token `token` in the lock file, synced, as a line `staging TOKEN`; none if empty: the folder a
/// later writer removes if this one dies.
fn record(lock: &mut File, token: &str) -> Result<()> {
    lock.set_len(0)?;
    lock.seek(SeekFrom::Start(0))?;
    if !token.is_empty() {
        lock.write_all(format!("staging {token}\n").as_bytes())?;
    }
    lock.sync_all()?;
    Ok(())
}

/// Removes the staging folder `left` of token `token`, which a writer that died left behind: whole if its proving file `owner`
/// proves it that writer's, or if it is empty, since the writer may have died before writing that file; otherwise it is someone
/// else's, and is kept. One that holds any of `sources` is refused.
fn left_behind(left: &Path, token: &str, owner: &str, sources: &[&Path]) -> Result<()> {
    let found = match fs::symlink_metadata(left) {
        Ok(found) => found,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    // A file or a link in its place was never a staging folder.
    if !found.is_dir() {
        return Ok(());
    }
    for source in sources {
        if fs::canonicalize(source)?.starts_with(fs::canonicalize(left)?) {
            return Err(Error::InvalidConfig(format!(
                "the checkpoint {} is in a staging folder left behind",
                source.display()
            )));
        }
    }
    if fs::read_to_string(left.join(owner)).is_ok_and(|proof| proof == token) {
        fs::remove_dir_all(left)?;
    } else if fs::read_dir(left)?.next().is_none() {
        fs::remove_dir(left)?;
    }
    Ok(())
}

/// What a lock file says.
#[derive(Debug, PartialEq, Eq)]
enum Record<'a> {
    /// No staging folder: empty, or a record cut short by a writer that died while writing it, before it made the folder.
    None,
    /// A staging folder, by its token, `PID-N-NONCE`.
    Staged(&'a str),
    /// Something this code doesn't write.
    Unknown,
}

impl<'a> Record<'a> {
    /// A lock file's contents, `staging PID-N-NONCE` and a newline as [`record`] writes them, or a prefix of that.
    fn parse(contents: &'a str) -> Self {
        const HEAD: &str = "staging ";
        // A token, or the start of one: three runs of digits joined by dashes, each but the last whole.
        let token = |token: &str, whole: bool| {
            let parts: Vec<&str> = token.split('-').collect();
            let (last, before) = parts.split_last().expect("split yields one at least");
            parts.len() <= 3
                && parts
                    .iter()
                    .all(|part| part.bytes().all(|b| b.is_ascii_digit()))
                && before.iter().all(|part| !part.is_empty())
                && (!whole || (parts.len() == 3 && !last.is_empty()))
        };
        if contents.is_empty() || HEAD.starts_with(contents) {
            return Self::None;
        }
        let Some(rest) = contents.strip_prefix(HEAD) else {
            return Self::Unknown;
        };
        match rest.strip_suffix('\n') {
            Some(whole) if token(whole, true) => Self::Staged(whole),
            None if token(rest, false) => Self::None,
            _ => Self::Unknown,
        }
    }
}

/// Renames `from` to `to`, refusing to replace anything at `to`.
#[cfg(target_os = "macos")]
pub fn rename_new(from: &Path, to: &Path) -> Result<()> {
    let c = |path: &Path| {
        CString::new(path.as_os_str().as_bytes()).map_err(|e| Error::InvalidConfig(e.to_string()))
    };
    let (from, to) = (c(from)?, c(to)?);
    // SAFETY: both paths are NUL-terminated strings that live through the call.
    if unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), libc::RENAME_EXCL) } != 0 {
        return Err(io::Error::last_os_error().into());
    }
    Ok(())
}

/// The same, on Linux.
#[cfg(target_os = "linux")]
pub fn rename_new(from: &Path, to: &Path) -> Result<()> {
    let c = |path: &Path| {
        CString::new(path.as_os_str().as_bytes()).map_err(|e| Error::InvalidConfig(e.to_string()))
    };
    let (from, to) = (c(from)?, c(to)?);
    // SAFETY: both paths are NUL-terminated strings that live through the call, relative to the working folder.
    let done = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            libc::AT_FDCWD,
            from.as_ptr(),
            libc::AT_FDCWD,
            to.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if done != 0 {
        return Err(io::Error::last_os_error().into());
    }
    Ok(())
}

/// The same, elsewhere: refused, for want of a rename that never replaces.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn rename_new(_: &Path, to: &Path) -> Result<()> {
    Err(Error::InvalidConfig(format!(
        "no rename that refuses to replace {} here",
        to.display()
    )))
}

#[cfg(test)]
mod tests {
    use super::Record;

    #[test]
    fn a_lock_files_record_is_whole_cut_short_or_not_this_tools() {
        assert_eq!(Record::parse(""), Record::None);
        assert_eq!(
            Record::parse("staging 12-0-99\n"),
            Record::Staged("12-0-99")
        );
        // Cut short while it was written: before the folder was made.
        for cut in [
            "st",
            "staging ",
            "staging 1",
            "staging 12-",
            "staging 12-0",
            "staging 12-0-",
            "staging 12-0-9",
        ] {
            assert_eq!(Record::parse(cut), Record::None, "{cut}");
        }
        for other in [
            "notes",
            "staging notes",
            "staging notes\n",
            "staging -",
            "staging -7",
            "staging 12--",
            "staging 12-0\n",
            "staging 1-2-3-4\n",
            "staging 12-0-9\nmore",
        ] {
            assert_eq!(Record::parse(other), Record::Unknown, "{other}");
        }
    }
}
