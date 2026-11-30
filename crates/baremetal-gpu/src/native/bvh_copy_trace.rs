//! `BAREMETAL_TRACE_BVH_COPIES=1` (#496): every copy between ray-tracing structures that the
//! title's structure builder runs, and every post-build size it reports. Diagnostic only; off,
//! each compute dispatch pays one load of a `OnceLock`.
//!
//! Why: one port traced a world-load crash like #227 to compaction. The title reads a structure's
//! compacted size a frame or two late and sizes the destination from it. With late submissions it
//! can read another structure's size, and the copy that follows runs past the destination. Our
//! title memory is the GPU's memory, so such a copy lands in title data.
//!
//! Which programs: six of the builder's 52 compute programs take exactly a root SRV in parameter 0
//! (the source structure), a root UAV in parameter 1 (the destination) and root constants. That is
//! the shape of a structure copy and of a post-build info write. They are picked by that shape
//! when their pipeline is made (`pipeline::is_builder_copy`), not by hash; the log names each
//! program's hash.
//!
//! What it does: right after each such dispatch, the host copies on the GPU, in queue order, the
//! first 16 bytes of the source and of the destination into a small texture of its own. Two
//! presents later (the GPU is done with that frame) it reads them back and decides:
//! - **copy**: the destination now starts with the source's first two header dwords. The copy
//!   covers `dword 1 * 64 + 64` bytes (the copy program reads its length that way, #227). The
//!   line gives the source, the destination range, the size the title last reported for that
//!   source, and every known structure the range overlaps.
//! - **info**: anything else. The first qword of the destination is the reported size, kept per
//!   source for the copies that follow.
//!
//! Known structures are the sources and destinations seen so far, with their sizes and first two
//! header dwords. One whose header no longer matches when a range meets it has been freed or
//! written over; the line says which (`intact` or `changed`). An `overflow` line means a copy ran
//! past the size the title last reported for its source, or met another structure.

use super::glue::{MetalList, MetalTitle};
use super::list::Root;
use super::list::View;
use std::collections::BTreeMap;

/// Bytes of each end read back: the header (a post-build size is the first 8).
const HEAD_BYTES: usize = 16;
/// Width of the snapshot texture in dwords: the head plus the 16-byte alignment below it.
const ROW_WORDS: usize = (HEAD_BYTES + 16) / 4;
/// What the snapshot texture holds before the copies land.
const UNWRITTEN: u32 = 0xA5A5_A5A5;
/// Event lines logged at most; overflow lines have a limit of their own.
const MAX_LINES: u64 = 5000;
const MAX_OVERFLOW_LINES: u64 = 1000;
/// Snapshots kept waiting at most; more in the same window are counted, not taken.
const MAX_PENDING: usize = 1024;
/// Known structures at most; past it the oldest are forgotten.
const MAX_STRUCTURES: usize = 1 << 16;

/// Whether a pipeline's root views have the copy shape: a root SRV in parameter 0 and a root UAV
/// in parameter 1, and no other root view.
pub(crate) fn is_copy_shape(views: &[(u8, View)]) -> bool {
    let mut v: Vec<(u8, View)> = views.to_vec();
    v.sort_by_key(|&(slot, _)| slot);
    v == [(0, View::Srv), (1, View::Uav)]
}

/// The bytes the copy program moves for a source whose header dword 1 is `dword1`.
pub(crate) fn header_size(dword1: u32) -> u64 {
    u64::from(dword1) * 64 + 64
}

/// The size bound: whether a copy of `size` bytes runs past the size the title last reported for
/// its source. Without a report there is nothing to compare.
pub(crate) fn past_reported(size: u64, reported: Option<u64>) -> bool {
    reported.is_some_and(|r| size > r)
}

/// Whether `[a, a + a_len)` and `[b, b + b_len)` share a byte.
pub(crate) fn ranges_overlap(a: u64, a_len: u64, b: u64, b_len: u64) -> bool {
    a_len > 0 && b_len > 0 && a < b.saturating_add(b_len) && b < a.saturating_add(a_len)
}

/// One known structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Structure {
    pub(crate) size: u64,
    /// Its first two header dwords when last seen.
    pub(crate) head: [u32; 2],
    /// The present count when last seen.
    pub(crate) frame: u64,
}

/// A known structure a range meets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Met {
    pub(crate) at: u64,
    pub(crate) structure: Structure,
    /// Its header still reads as when it was last seen.
    pub(crate) intact: bool,
}

/// The structures seen so far, by address.
#[derive(Default)]
pub(crate) struct Structures {
    map: BTreeMap<u64, Structure>,
}

impl Structures {
    /// Records (or refreshes) the structure at `at`.
    pub(crate) fn note(&mut self, at: u64, structure: Structure) {
        if at == 0 || structure.size == 0 {
            return;
        }
        if self.map.len() >= MAX_STRUCTURES && !self.map.contains_key(&at) {
            let oldest = self
                .map
                .iter()
                .min_by_key(|(_, s)| s.frame)
                .map(|(&a, _)| a);
            if let Some(a) = oldest {
                self.map.remove(&a);
            }
        }
        self.map.insert(at, structure);
    }

    /// The known structures, other than the one at `at` itself, that `[at, at + size)` meets.
    /// `head_now` reads a structure's first two header dwords as they are now (`None`: unreadable).
    /// A structure whose header changed is reported once and forgotten.
    pub(crate) fn meets(
        &mut self,
        at: u64,
        size: u64,
        head_now: impl Fn(u64) -> Option<[u32; 2]>,
    ) -> Vec<Met> {
        let end = at.saturating_add(size);
        let mut met = Vec::new();
        for (&a, s) in self.map.range(..end) {
            if a == at || !ranges_overlap(at, size, a, s.size) {
                continue;
            }
            met.push(Met {
                at: a,
                structure: *s,
                intact: head_now(a) == Some(s.head),
            });
        }
        for m in met.iter().filter(|m| !m.intact) {
            self.map.remove(&m.at);
        }
        met
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }
}

/// What a dispatch of the copy shape turned out to be, from the heads read back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The destination starts with the source's header: `size` bytes copied.
    Copy { size: u64 },
    /// A post-build size written to the destination.
    Info { reported: u64 },
}

/// Classifies one dispatch from the first dwords of its source and destination after it ran.
pub(crate) fn classify(src: &[u32], dst: &[u32]) -> Option<Kind> {
    let (Some(&s0), Some(&s1), Some(&d0), Some(&d1)) =
        (src.first(), src.get(1), dst.first(), dst.get(1))
    else {
        return None;
    };
    Some(if [s0, s1] == [d0, d1] {
        Kind::Copy {
            size: header_size(s1),
        }
    } else {
        Kind::Info {
            reported: u64::from(d0) | u64::from(d1) << 32,
        }
    })
}

mod hooks {
    use super::*;
    use crate::object::This;
    use baremetal_backend::resources::{Format, ResourceBackend, TextureDesc};
    use baremetal_metal::metal::Metal;
    use std::rc::Rc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    type Texture = <Metal as ResourceBackend>::Texture;

    fn on() -> bool {
        baremetal_core::switch_on!(baremetal_core::switches::TRACE_BVH_COPIES)
    }

    pub(crate) fn is_enabled() -> bool {
        on()
    }

    struct Snap {
        frame: u64,
        seq: u64,
        program: String,
        how: String,
        src: u64,
        dst: u64,
        constants: Vec<u32>,
        tex: Rc<Texture>,
        /// Bytes from each row's start to the address (the copy starts 16-byte aligned).
        skip: [usize; 2],
    }

    #[derive(Default)]
    struct State {
        snaps: Vec<Snap>,
        structures: Structures,
        /// The size last reported for each source, and the present count it was read at.
        reported: std::collections::HashMap<u64, (u64, u64)>,
        copies: u64,
        infos: u64,
        overflows: u64,
        unsampled: u64,
        unreadable: u64,
    }

    // SAFETY: only touched while the title is held (`with_title`), like the title's own `Rc`s.
    unsafe impl Send for State {}

    static STATE: Mutex<Option<State>> = Mutex::new(None);
    static PRESENTS: AtomicU64 = AtomicU64::new(0);
    static SEQ: AtomicU64 = AtomicU64::new(0);
    static LINES: AtomicU64 = AtomicU64::new(0);
    static OVERFLOW_LINES: AtomicU64 = AtomicU64::new(0);

    /// Right after a compute dispatch on `l`, run as `how`.
    pub(crate) fn after(t: &mut MetalTitle, l: &mut MetalList, how: &str) {
        if !on() || !crate::pipeline::is_builder_copy(l.pipeline as This) {
            return;
        }
        let root = l.list.compute_args();
        let view = |slot: usize| match root.get(slot) {
            Some(Some(Root::View(a))) => Some(*a),
            _ => None,
        };
        let (Some(src), Some(dst)) = (view(0), view(1)) else {
            return;
        };
        let constants = match root.get(2) {
            Some(Some(Root::Constants(c))) => c.clone(),
            _ => Vec::new(),
        };
        let program = crate::pipeline::native_stages(l.pipeline as This)
            .and_then(|(stages, _)| stages.first().map(|(_, s)| s.hash.clone()))
            .unwrap_or_default();
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let st = guard.get_or_insert_with(State::default);
        if st.snaps.len() >= MAX_PENDING {
            st.unsampled += 1;
            return;
        }
        let mut desc = TextureDesc::d2(Format::R32Uint, ROW_WORDS, 2);
        desc.mips = 1;
        let Ok(tex) = t.host.texture(&desc) else {
            return;
        };
        let fill: Vec<u8> = std::iter::repeat_n(UNWRITTEN.to_le_bytes(), ROW_WORDS * 2)
            .flatten()
            .collect();
        t.host
            .backend
            .upload_texture(&tex, 0, 0, &fill, ROW_WORDS * 4, fill.len());
        let mut skip = [0; 2];
        for (row, at) in [src, dst].into_iter().enumerate() {
            let start = at & !15;
            skip[row] = (at - start) as usize;
            let len = (HEAD_BYTES + skip[row] + 15) & !15;
            l.list.copy_buffer_to_texture(
                start,
                len,
                len,
                len,
                [len / 4, 1, 1],
                &tex,
                0,
                0,
                [0, row, 0],
            );
        }
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let frame = PRESENTS.load(Ordering::Relaxed);
        st.snaps.push(Snap {
            frame,
            seq,
            program,
            how: how.to_owned(),
            src,
            dst,
            constants,
            tex,
            skip,
        });
    }

    /// The dwords of row `row` read back as `raw`, from the address on, and whether the copy landed.
    fn row_words(raw: &[u8], row: usize, skip: usize) -> (Vec<u32>, bool) {
        let bytes = &raw[row * ROW_WORDS * 4..][..ROW_WORDS * 4];
        let landed = !bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|w| u32::from_le_bytes(*w) == UNWRITTEN);
        let words = bytes[skip..][..HEAD_BYTES]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        (words, landed)
    }

    /// A structure's first two header dwords in title memory now.
    fn head_now(at: u64) -> Option<[u32; 2]> {
        let mut b = [0u8; 8];
        if !super::super::safe_read(at as *const u8, &mut b) {
            return None;
        }
        Some([
            u32::from_le_bytes(b[..4].try_into().ok()?),
            u32::from_le_bytes(b[4..].try_into().ok()?),
        ])
    }

    /// At each present: read back the snapshots the GPU is done with (two presents ago) and log them.
    pub(crate) fn present(t: &mut MetalTitle) {
        if !on() {
            return;
        }
        let frame = PRESENTS.fetch_add(1, Ordering::Relaxed) + 1;
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let st = guard.get_or_insert_with(State::default);
        let (done, keep): (Vec<Snap>, Vec<Snap>) = std::mem::take(&mut st.snaps)
            .into_iter()
            .partition(|s| s.frame + 2 <= frame);
        st.snaps = keep;
        for s in done {
            let mut raw = vec![0u8; ROW_WORDS * 4 * 2];
            let n = raw.len();
            t.host
                .backend
                .read_texture(&s.tex, 0, 0, &mut raw, ROW_WORDS * 4, n);
            let (src, src_landed) = row_words(&raw, 0, s.skip[0]);
            let (dst, dst_landed) = row_words(&raw, 1, s.skip[1]);
            if !src_landed || !dst_landed {
                st.unreadable += 1;
                log_line(&format!(
                    "unread frame={} seq={} program={} how={} src={:#x} dst={:#x} src_landed={src_landed} dst_landed={dst_landed}",
                    s.frame, s.seq, s.program, s.how, s.src, s.dst
                ));
                continue;
            }
            match classify(&src, &dst) {
                Some(Kind::Info { reported }) => {
                    st.infos += 1;
                    st.reported.insert(s.src, (reported, s.frame));
                    if src[1] != 0 {
                        st.structures.note(
                            s.src,
                            Structure {
                                size: header_size(src[1]),
                                head: [src[0], src[1]],
                                frame: s.frame,
                            },
                        );
                    }
                    log_line(&format!(
                        "info frame={} seq={} program={} how={} src={:#x} src_head={:08x?} src_size={:#x} dst={:#x} reported={reported:#x} constants={:x?}",
                        s.frame,
                        s.seq,
                        s.program,
                        s.how,
                        s.src,
                        &src[..4],
                        header_size(src[1]),
                        s.dst,
                        s.constants
                    ));
                }
                Some(Kind::Copy { size }) => {
                    st.copies += 1;
                    let reported = st.reported.get(&s.src).copied();
                    let structure = Structure {
                        size,
                        head: [src[0], src[1]],
                        frame: s.frame,
                    };
                    st.structures.note(s.src, structure);
                    let met = st.structures.meets(s.dst, size, head_now);
                    st.structures.note(s.dst, structure);
                    let past = past_reported(size, reported.map(|r| r.0));
                    let met_text: Vec<String> = met
                        .iter()
                        .map(|m| {
                            format!(
                                "{:#x}+{:#x}/{}/age{}",
                                m.at,
                                m.structure.size,
                                if m.intact { "intact" } else { "changed" },
                                s.frame.saturating_sub(m.structure.frame)
                            )
                        })
                        .collect();
                    let line = format!(
                        "copy frame={} seq={} program={} how={} src={:#x} src_head={:08x?} size={size:#x} dst={:#x}..{:#x} reported={} reported_age={} past_reported={past} meets=[{}] constants={:x?}",
                        s.frame,
                        s.seq,
                        s.program,
                        s.how,
                        s.src,
                        &src[..4],
                        s.dst,
                        s.dst.saturating_add(size),
                        reported.map_or("none".to_owned(), |r| format!("{:#x}", r.0)),
                        reported.map_or("none".to_owned(), |r| s
                            .frame
                            .saturating_sub(r.1)
                            .to_string()),
                        met_text.join(" "),
                        s.constants
                    );
                    if past || !met.is_empty() {
                        st.overflows += 1;
                        if OVERFLOW_LINES.fetch_add(1, Ordering::Relaxed) < MAX_OVERFLOW_LINES {
                            tracing::warn!("BAREMETAL_TRACE_BVH_COPIES overflow {line}");
                        }
                    } else {
                        log_line(&line);
                    }
                }
                None => {}
            }
        }
        if frame.is_multiple_of(300) && st.copies + st.infos + st.unsampled > 0 {
            tracing::info!(
                frame,
                copies = st.copies,
                infos = st.infos,
                overflows = st.overflows,
                unsampled = st.unsampled,
                unreadable = st.unreadable,
                "BAREMETAL_TRACE_BVH_COPIES so far"
            );
        }
    }

    fn log_line(line: &str) {
        if LINES.fetch_add(1, Ordering::Relaxed) < MAX_LINES {
            tracing::info!("BAREMETAL_TRACE_BVH_COPIES {line}");
        }
    }
}

pub(crate) use hooks::{after, is_enabled, present};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_source_view_and_a_destination_view_is_the_copy_shape() {
        assert!(is_copy_shape(&[(0, View::Srv), (1, View::Uav)]));
        assert!(is_copy_shape(&[(1, View::Uav), (0, View::Srv)]));
        // The builder's update pass has one of each, in other parameters.
        assert!(!is_copy_shape(&[(4, View::Uav), (5, View::Srv)]));
        assert!(!is_copy_shape(&[(0, View::Uav), (1, View::Uav)]));
        assert!(!is_copy_shape(&[
            (0, View::Srv),
            (1, View::Uav),
            (2, View::Uav)
        ]));
        assert!(!is_copy_shape(&[(0, View::Srv)]));
        assert!(!is_copy_shape(&[]));
    }

    #[test]
    fn a_copy_moves_dword_1_times_64_plus_a_header() {
        assert_eq!(header_size(0), 64);
        assert_eq!(header_size(45), 45 * 64 + 64);
        assert_eq!(header_size(u32::MAX), u64::from(u32::MAX) * 64 + 64);
    }

    #[test]
    fn the_size_bound_flags_a_copy_larger_than_the_reported_size() {
        assert!(!past_reported(0x1000, None));
        assert!(!past_reported(0x1000, Some(0x1000)));
        assert!(!past_reported(0x0fc0, Some(0x1000)));
        assert!(past_reported(0x1040, Some(0x1000)));
        // A stale report of a smaller structure: the copy runs past the destination.
        assert!(past_reported(header_size(200), Some(header_size(3))));
    }

    #[test]
    fn ranges_meet_only_when_they_share_a_byte() {
        assert!(ranges_overlap(0x1000, 0x100, 0x10ff, 0x10));
        assert!(!ranges_overlap(0x1000, 0x100, 0x1100, 0x10));
        assert!(!ranges_overlap(0x1100, 0x10, 0x1000, 0x100));
        assert!(ranges_overlap(0x1000, 0x1000, 0x1400, 0x10));
        assert!(!ranges_overlap(0x1000, 0, 0x1000, 0x10));
        assert!(!ranges_overlap(u64::MAX - 4, 0x100, 0, 0x10));
    }

    #[test]
    fn heads_tell_a_copy_from_a_reported_size() {
        assert_eq!(
            classify(&[0xaa, 5, 1, 2], &[0xaa, 5, 9, 9]),
            Some(Kind::Copy {
                size: header_size(5)
            })
        );
        assert_eq!(
            classify(&[0xaa, 5], &[0x1c0, 0]),
            Some(Kind::Info { reported: 0x1c0 })
        );
        assert_eq!(
            classify(&[0xaa, 5], &[0, 1]),
            Some(Kind::Info { reported: 1 << 32 })
        );
        assert_eq!(classify(&[0xaa], &[0xaa, 5]), None);
    }

    fn at(size: u64, head: [u32; 2], frame: u64) -> Structure {
        Structure { size, head, frame }
    }

    #[test]
    fn a_copy_that_runs_into_the_next_structure_meets_it() {
        let mut s = Structures::default();
        s.note(0x1000, at(0x400, [1, 15], 1));
        s.note(0x1400, at(0x200, [2, 7], 1));
        let intact = |a: u64| Some(if a == 0x1000 { [1, 15] } else { [2, 7] });
        // Within its own room: nothing met.
        assert!(s.meets(0x1000, 0x400, intact).is_empty());
        // A copy of 0x500 bytes to 0x1000 runs 0x100 into the structure at 0x1400.
        let met = s.meets(0x1000, 0x500, intact);
        assert_eq!(
            met,
            [Met {
                at: 0x1400,
                structure: at(0x200, [2, 7], 1),
                intact: true
            }]
        );
        // A copy to 0xf00 runs into the structure at 0x1000 and stops short of the next.
        let met: Vec<u64> = s.meets(0xf00, 0x200, intact).iter().map(|m| m.at).collect();
        assert_eq!(met, [0x1000]);
        // Ending exactly where the next one starts meets nothing.
        assert!(s.meets(0x1600, 0x100, intact).is_empty());
    }

    #[test]
    fn a_structure_whose_header_changed_is_reported_once_and_forgotten() {
        let mut s = Structures::default();
        s.note(0x2000, at(0x100, [3, 3], 4));
        let changed = |_: u64| Some([0x4228_0000, 0xc3a4_4000]);
        let met = s.meets(0x1f80, 0x100, changed);
        assert_eq!(met.len(), 1);
        assert!(!met[0].intact);
        assert_eq!(s.len(), 0);
        assert!(s.meets(0x1f80, 0x100, changed).is_empty());
        // Unreadable counts as changed.
        s.note(0x2000, at(0x100, [3, 3], 4));
        assert!(!s.meets(0x1f80, 0x100, |_| None)[0].intact);
    }

    #[test]
    fn seeing_a_structure_again_refreshes_it_and_empty_ones_are_not_kept() {
        let mut s = Structures::default();
        s.note(0x3000, at(0x100, [1, 3], 1));
        s.note(0x3000, at(0x200, [1, 7], 9));
        s.note(0, at(0x100, [1, 3], 1));
        s.note(0x5000, at(0, [0, 0], 1));
        assert_eq!(s.len(), 1);
        let met = s.meets(0x3100, 0x10, |_| Some([1, 7]));
        assert_eq!(
            met,
            [Met {
                at: 0x3000,
                structure: at(0x200, [1, 7], 9),
                intact: true
            }]
        );
    }
}
