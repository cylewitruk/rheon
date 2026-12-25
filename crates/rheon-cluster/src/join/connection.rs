//! A joining connection: whoever has it can say something, and it says by itself that this host is there.

use std::{
    io::{self, Write as _},
    net::{Shutdown, TcpStream},
    sync::{
        Arc, Mutex, PoisonError, TryLockError,
        mpsc::{self, RecvTimeoutError, Sender},
    },
    thread,
    time::{Duration, Instant},
};

use super::{
    state::Patience,
    wire::{self, Message, Within},
};

/// How long saying the last may take, and hearing it.
pub const LAST: Duration = Duration::from_millis(500);

/// One end of it. As it goes, it says nothing more, and the other end hears that it has ended after what was said before. Whoever reads it
/// hears that it has ended too, soon after.
pub struct Connection {
    writer: Arc<Mutex<TcpStream>>,
    /// The same, to end it while somebody writes.
    whole: TcpStream,
    patience: Patience,
    /// The thread that says that this host is there ends as this goes.
    _lives: Sender<()>,
}

impl Connection {
    /// Over `stream`, from which others read: nothing for as long as `patience` says is a failure there.
    pub fn new(stream: &TcpStream, patience: Patience) -> io::Result<Self> {
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(patience.silent))?;
        stream.set_write_timeout(Some(patience.silent))?;
        let writer = Arc::new(Mutex::new(stream.try_clone()?));
        let (lives, ended) = mpsc::channel();
        let connection = Self {
            writer: Arc::clone(&writer),
            whole: stream.try_clone()?,
            patience,
            _lives: lives,
        };

        let whole = stream.try_clone()?;
        thread::Builder::new()
            .name("rheon-join lives".into())
            .spawn(move || {
                while ended.recv_timeout(patience.every) == Err(RecvTimeoutError::Timeout) {
                    if say(&writer, &Message::Lives).is_err() {
                        // Whoever reads hears of it.
                        drop(whole.shutdown(Shutdown::Both));
                        return;
                    }
                }
                // This host has let go. The other end has as long to say its last, whatever it says, and is heard no longer.
                thread::sleep(LAST);
                drop(whole.shutdown(Shutdown::Both));
            })?;
        Ok(connection)
    }

    /// Says `message`, after what others are saying.
    pub fn say(&self, message: &Message) -> io::Result<()> {
        say(&self.writer, message)
    }

    /// Says `message` by `until`, after what others are saying. If it can't, or not whole, the connection ends.
    pub fn say_by(&self, message: &Message, until: Instant) -> io::Result<()> {
        let framed = wire::framed(message).inspect_err(|_| self.close())?;
        let writer = loop {
            match self.writer.try_lock() {
                Ok(writer) => break writer,
                Err(TryLockError::Poisoned(poisoned)) => break poisoned.into_inner(),
                Err(TryLockError::WouldBlock) if Instant::now() < until => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(TryLockError::WouldBlock) => {
                    self.close();
                    return Err(io::ErrorKind::TimedOut.into());
                }
            }
        };
        let stream = &*writer;
        let said = Within { stream, until }.write_all(&framed);
        let said = said.and_then(|()| stream.set_write_timeout(Some(self.patience.silent)));
        said.inspect_err(|_| self.close())
    }

    /// Says `message`, and nothing more, which takes no longer than [`LAST`].
    pub fn say_last(&self, message: &Message) {
        if self.say_by(message, Instant::now() + LAST).is_ok() {
            drop(self.whole.shutdown(Shutdown::Write));
        }
    }

    /// Ends it both ways, at once, whoever is saying or hearing something.
    pub fn close(&self) {
        drop(self.whole.shutdown(Shutdown::Both));
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        // Only this way: what the other end still says is read until it goes too, as closing on it could take back what was said last.
        drop(self.whole.shutdown(Shutdown::Write));
    }
}

fn say(writer: &Mutex<TcpStream>, message: &Message) -> io::Result<()> {
    // Before it is this one's turn: a large one takes a while, in which this host still says that it is there.
    let framed = wire::framed(message)?;
    let writer = writer.lock().unwrap_or_else(PoisonError::into_inner);
    (&*writer).write_all(&framed)
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, net::TcpListener};

    use super::*;

    /// The last is said also if somebody is saying something at that moment, and not waited with for good if they are held up.
    #[test]
    fn the_last_waits_for_whoever_is_speaking() {
        for (held, said) in [(LAST / 5, true), (LAST * 3, false)] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let here = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (mut there, _) = listener.accept().unwrap();
            let connection = Connection::new(&here, Patience::default()).unwrap();

            let speaking = Arc::clone(&connection.writer);
            let (speaks, spoken) = mpsc::channel();
            let holding = thread::spawn(move || {
                let speaking = speaking.lock();
                speaks.send(()).unwrap();
                thread::sleep(held);
                drop(speaking);
            });
            spoken.recv().unwrap();
            let began = Instant::now();
            connection.say_last(&Message::Ends);
            assert!(began.elapsed() < LAST * 2);

            there.set_read_timeout(Some(LAST * 10)).unwrap();
            if said {
                assert_matches!(wire::read(&mut there), Ok(Message::Ends));
            }
            // Either way nothing more comes.
            let error = wire::read(&mut there).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
            holding.join().unwrap();
        }
    }
}
