use std::thread;

/// Chunk length that splits `len` items over `threads`.
#[must_use]
pub fn chunk_len(len: usize, threads: usize) -> usize {
    len.div_ceil(threads).max(1)
}

/// Runs `f` on each chunk on its own scoped thread.
pub fn for_each<I, F>(chunks: I, f: F)
where
    I: Iterator,
    I::Item: Send,
    F: Fn(I::Item) + Sync,
{
    let f = &f;
    thread::scope(|s| {
        for chunk in chunks {
            s.spawn(move || f(chunk));
        }
    });
}
