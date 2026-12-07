//! Segmentation by a range of values: the histogram of the whole volume,
//! on which a range is selected with the mouse. The voxels whose value is
//! in the range are the segment: they alone are shown, in the slices and in
//! the 3-D view, with the colorscale of the display — the voxels outside
//! the range are hidden. The segment is counted, and saved as a mask (one
//! 8-bit TIFF per slice, 255 in the segment, 0 outside).
//!
//! The histogram is computed once per volume, on a background thread, over
//! every voxel. The selection is kept from one volume to the next (another
//! TOF bin of a rehydrated file, a reload), so they compare.

use crate::logger;
use crate::volume::Volume;
use egui::{Color32, Pos2, Rect, RichText, Sense, Stroke};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};

/// Bins of the histogram, over the value range of the volume.
pub const BINS: usize = 512;
/// Height of the histogram, and of the panel that holds it.
const HIST_H: f32 = 120.0;
pub const PANEL_H: f32 = HIST_H + 92.0;
/// How close to an end of the selection (pixels) the pointer is on that end.
const GRAB_PX: f32 = 10.0;

/// The histogram of a volume: `counts[i]` voxels in bin `i` of `lo … hi`.
/// The values outside (the range of a volume is sampled) are counted in
/// the end bins; the non-finite ones are left out.
pub struct Histogram {
    pub counts: Vec<u64>,
    pub lo: f32,
    pub hi: f32,
    /// Finite voxels, and all of them.
    pub finite: u64,
    pub voxels: u64,
}

impl Histogram {
    pub fn compute(vol: &Volume) -> Self {
        Self::of(vol.data.as_slice().expect("volume is standard layout"), vol.vmin, vol.vmax)
    }

    pub fn of(values: &[f32], lo: f32, hi: f32) -> Self {
        let hi = if hi > lo { hi } else { lo + 1.0 };
        let scale = BINS as f32 / (hi - lo);
        let counts = values
            .par_chunks(1 << 20)
            .map(|chunk| {
                let mut counts = vec![0u64; BINS];
                for v in chunk {
                    if v.is_finite() {
                        counts[(((v - lo) * scale) as usize).min(BINS - 1)] += 1;
                    }
                }
                counts
            })
            .reduce(
                || vec![0u64; BINS],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        let finite = counts.iter().sum();
        Self { counts, lo, hi, finite, voxels: values.len() as u64 }
    }

    /// Voxels with a value in `lo … hi`, as the bins tell: the bins the
    /// range covers in part count for that part.
    pub fn count_in(&self, lo: f32, hi: f32) -> f64 {
        let width = (self.hi - self.lo) / BINS as f32;
        let a = ((lo - self.lo) / width) as f64;
        let b = ((hi - self.lo) / width) as f64;
        self.counts
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let covered = (b.min(i as f64 + 1.0) - a.max(i as f64)).clamp(0.0, 1.0);
                *c as f64 * covered
            })
            .sum()
    }
}

/// The range selected (both ends included): the voxels outside are hidden.
#[derive(Clone, Copy, PartialEq)]
pub struct Selection {
    pub lo: f32,
    pub hi: f32,
}

/// The color of the selection on the histogram.
const ACCENT: Color32 = Color32::from_rgb(255, 140, 40);

/// What a drag on the histogram moves.
#[derive(Clone, Copy)]
enum Drag {
    /// A new range, from the value where the button went down.
    New(f32),
    Low,
    High,
    /// The whole range, grabbed at this value above its low end.
    Move(f32),
}

/// Where a range is grabbed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Grab {
    Low,
    Middle,
    High,
}

/// What a drag that starts at `x` grabs of the range drawn from `x_lo` to
/// `x_hi` (pixels): on an end, or outside the range, the nearest end — the
/// range is resized, never started again —; inside, the whole range.
fn grab(x: f32, x_lo: f32, x_hi: f32) -> Grab {
    let (d_lo, d_hi) = ((x - x_lo).abs(), (x - x_hi).abs());
    if x > x_lo + GRAB_PX && x < x_hi - GRAB_PX {
        Grab::Middle
    } else if d_lo < d_hi || (d_lo == d_hi && x <= x_lo) {
        Grab::Low
    } else {
        Grab::High
    }
}

/// The mask being written, or just written.
enum ExportMsg {
    Done(Result<(PathBuf, u64, usize), String>),
}

pub struct Segment {
    /// The panel is shown, and the segment with it.
    pub open: bool,
    range: Option<(f32, f32)>,
    /// The colorscale spans the range selected, instead of the display
    /// range of the whole volume.
    stretch: bool,
    log_counts: bool,
    drag: Option<Drag>,
    /// The histogram and the volume it is of (its address: a new volume is
    /// a new `Arc`).
    hist: Option<(usize, Histogram)>,
    job: Option<(usize, Receiver<Histogram>)>,
    export: Option<Receiver<ExportMsg>>,
    /// The last thing to tell about the mask.
    message: Option<Result<String, String>>,
}

impl Default for Segment {
    fn default() -> Self {
        Self {
            open: false,
            range: None,
            stretch: false,
            log_counts: true,
            drag: None,
            hist: None,
            job: None,
            export: None,
            message: None,
        }
    }
}

fn fmt_value(v: f32) -> String {
    let a = v.abs();
    if a != 0.0 && !(1e-3..1e5).contains(&a) { format!("{v:.3e}") } else { format!("{v:.5}") }
}

impl Segment {
    /// The segment to draw: none while the panel is closed or nothing is
    /// selected.
    pub fn selection(&self) -> Option<Selection> {
        let (lo, hi) = self.range.filter(|_| self.open)?;
        Some(Selection { lo, hi })
    }

    /// The display range the segment asks for: the range selected, when the
    /// colorscale is to span it (and it has a width).
    pub fn colorscale_range(&self) -> Option<(f32, f32)> {
        let s = self.selection().filter(|_| self.stretch)?;
        (s.hi > s.lo).then_some((s.lo, s.hi))
    }

    /// Compute the histogram of `vol` when the one at hand is of another
    /// volume, and take it when it is ready.
    fn poll_histogram(&mut self, vol: &Arc<Volume>, ctx: &egui::Context) {
        let key = Arc::as_ptr(vol) as usize;
        if let Some((job_key, rx)) = &self.job {
            if let Ok(hist) = rx.try_recv() {
                logger::log(format!(
                    "Segmentation: histogram ready ({} bins over {} … {}, {} finite voxels of {})",
                    BINS, hist.lo, hist.hi, hist.finite, hist.voxels
                ));
                self.hist = Some((*job_key, hist));
                self.job = None;
            }
        }
        let current = self.hist.as_ref().map(|(k, _)| *k) == Some(key);
        let running = self.job.as_ref().map(|(k, _)| *k) == Some(key);
        if !current && !running {
            let vol = Arc::clone(vol);
            let ctx = ctx.clone();
            let (tx, rx) = channel();
            std::thread::spawn(move || {
                let _ = tx.send(Histogram::compute(&vol));
                ctx.request_repaint();
            });
            self.job = Some((key, rx));
        }
    }

    fn poll_export(&mut self) {
        let Some(rx) = &self.export else { return };
        let Ok(ExportMsg::Done(result)) = rx.try_recv() else { return };
        self.export = None;
        self.message = Some(match result {
            Ok((dir, voxels, slices)) => {
                let text = format!("Mask saved: {slices} TIFF files, {voxels} voxels in the segment — {}", dir.display());
                logger::log(format!("Segmentation: {text}"));
                Ok(text)
            }
            Err(e) => {
                logger::error(format!("Segmentation: mask not saved: {e}"));
                Err(format!("The mask could not be saved: {e}"))
            }
        });
    }

    /// The panel: the histogram, the range and what is done with it.
    /// `start_dir`: where the folder browser of the mask opens.
    pub fn ui(&mut self, ui: &mut egui::Ui, vol: &Arc<Volume>, start_dir: &Path) {
        let ctx = ui.ctx().clone();
        self.poll_histogram(vol, &ctx);
        self.poll_export();
        let key = Arc::as_ptr(vol) as usize;

        ui.horizontal(|ui| {
            ui.strong("Segmentation");
            ui.label(
                RichText::new(
                    "drag over the histogram to select the values shown (the others are hidden) — then drag an end \
                     to resize it, its middle to move it, wheel to widen or narrow; double-click \
                     clears it",
                )
                .small()
                .weak(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.checkbox(&mut self.log_counts, "log counts")
                    .on_hover_text("Heights in log scale: the small peaks show next to the big ones");
            });
        });

        // The histogram of this volume — or the previous one, greyed, while
        // the new one is computed (another TOF bin).
        let stale = self.hist.as_ref().is_some_and(|(k, _)| *k != key);
        match &self.hist {
            None => {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), HIST_H), Sense::hover());
                ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, "Computing the histogram of the volume…", egui::FontId::proportional(14.0), ui.visuals().weak_text_color());
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
                return;
            }
            Some((_, hist)) => {
                let (data_lo, data_hi) = (hist.lo, hist.hi);
                if let Some(range) = histogram_plot(ui, hist, self.range, self.log_counts, stale, &mut self.drag) {
                    self.range = range;
                    if self.drag.is_none() {
                        match range {
                            Some((lo, hi)) => logger::log(format!("Segmentation: range {lo} … {hi}")),
                            None => logger::log("Segmentation: range cleared"),
                        }
                    }
                }
                self.controls(ui, vol, start_dir, (data_lo, data_hi));
            }
        }
    }

    /// The line under the histogram: the ends of the range, how much of the
    /// volume it is, the mask.
    fn controls(&mut self, ui: &mut egui::Ui, vol: &Arc<Volume>, start_dir: &Path, data: (f32, f32)) {
        ui.horizontal(|ui| {
            let Some((mut lo, mut hi)) = self.range else {
                ui.label(RichText::new("No range selected.").weak());
                return;
            };
            let speed = ((data.1 - data.0) / 1000.0).max(f32::MIN_POSITIVE) as f64;
            ui.label("from");
            let a = ui.add(egui::DragValue::new(&mut lo).speed(speed).max_decimals(6));
            ui.label("to");
            let b = ui.add(egui::DragValue::new(&mut hi).speed(speed).max_decimals(6));
            if a.changed() || b.changed() {
                if hi < lo {
                    if a.changed() { hi = lo } else { lo = hi }
                }
                self.range = Some((lo, hi));
            }
            if a.drag_stopped() || b.drag_stopped() || a.lost_focus() || b.lost_focus() {
                logger::log(format!("Segmentation: range {lo} … {hi}"));
            }
            ui.separator();
            if ui
                .checkbox(&mut self.stretch, "full colorscale over the range")
                .on_hover_text("The range selected becomes the display range: its low end is the bottom of the colorscale, its high end the top, so the whole colorscale is spent on the segment. Unticked, the display range is back to what it was.")
                .changed()
            {
                logger::log(format!("Segmentation: full colorscale over the range {}", if self.stretch { "on" } else { "off" }));
            }
            ui.separator();
            if let Some((_, hist)) = &self.hist {
                let n = hist.count_in(lo, hi);
                let pct = if hist.voxels > 0 { 100.0 * n / hist.voxels as f64 } else { 0.0 };
                ui.label(format!("≈ {:.0} voxels ({pct:.2} % of the volume)", n))
                    .on_hover_text("Counted from the histogram; the exact number is given when the mask is saved");
            }
        });
        ui.horizontal(|ui| {
            let Some((lo, hi)) = self.range else { return };
            if self.export.is_some() {
                ui.spinner();
                ui.label("Saving the mask…");
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
            } else if ui
                .button("💾 Save the mask…")
                .on_hover_text("One 8-bit TIFF per slice (255 in the segment, 0 outside), in a new folder, with a text file that says how it was made. The slices are as shown here (oriented as on load).")
                .clicked()
            {
                let picked = rfd::FileDialog::new().set_title("Choose where to create the folder of the mask").set_directory(start_dir).pick_folder();
                match picked {
                    Some(parent) => {
                        logger::log(format!("Segmentation: saving the mask of {lo} … {hi} under {}", parent.display()));
                        self.message = None;
                        let vol = Arc::clone(vol);
                        let ctx = ui.ctx().clone();
                        let (tx, rx) = channel();
                        std::thread::spawn(move || {
                            let _ = tx.send(ExportMsg::Done(save_mask(&vol, lo, hi, &parent)));
                            ctx.request_repaint();
                        });
                        self.export = Some(rx);
                    }
                    None => logger::log("Segmentation: save the mask: dialog cancelled"),
                }
            }
            match &self.message {
                Some(Ok(text)) => ui.label(RichText::new(text).small()),
                Some(Err(text)) => ui.colored_label(Color32::from_rgb(235, 90, 80), text),
                None => ui.label(""),
            };
        });
    }
}

/// Draw the histogram and handle the selection with the mouse. Returns the
/// new range when the mouse changed it (`Some(None)`: cleared).
fn histogram_plot(
    ui: &mut egui::Ui,
    hist: &Histogram,
    range: Option<(f32, f32)>,
    log_counts: bool,
    stale: bool,
    drag: &mut Option<Drag>,
) -> Option<Option<(f32, f32)>> {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(ui.available_width(), HIST_H), Sense::click_and_drag());
    let plot = Rect::from_min_max(Pos2::new(rect.left() + 4.0, rect.top() + 14.0), Pos2::new(rect.right() - 4.0, rect.bottom() - 14.0));
    if plot.width() < 20.0 {
        return None;
    }
    let painter = ui.painter_at(rect);
    let text_color = ui.visuals().text_color();
    let seg = ACCENT;
    let x_of = |v: f32| plot.left() + (v - hist.lo) / (hist.hi - hist.lo) * plot.width();
    let v_of = |x: f32| (hist.lo + (x - plot.left()) / plot.width() * (hist.hi - hist.lo)).clamp(hist.lo, hist.hi);

    painter.rect_filled(plot, 2.0, ui.visuals().extreme_bg_color);
    if let Some((lo, hi)) = range {
        let band = Rect::from_min_max(Pos2::new(x_of(lo).max(plot.left()), plot.top()), Pos2::new(x_of(hi).min(plot.right()), plot.bottom()));
        if band.width() > 0.0 {
            painter.rect_filled(band, 0.0, seg.gamma_multiply(0.18));
        }
    }

    // One bar per pixel column: the tallest of the bins it covers.
    let height_of = |c: u64| if log_counts { ((c + 1) as f32).ln() } else { c as f32 };
    let top = hist.counts.iter().copied().map(height_of).fold(0.0f32, f32::max).max(1e-9);
    let columns = plot.width().floor() as usize;
    let idle = if stale { text_color.gamma_multiply(0.25) } else { text_color.gamma_multiply(0.6) };
    for col in 0..columns {
        let b0 = col * BINS / columns;
        let b1 = ((col + 1) * BINS / columns).clamp(b0 + 1, BINS);
        let c = hist.counts[b0..b1].iter().copied().max().unwrap_or(0);
        if c == 0 {
            continue;
        }
        let x = plot.left() + col as f32 + 0.5;
        let v = v_of(x);
        let inside = range.is_some_and(|(lo, hi)| v >= lo && v <= hi);
        let h = (height_of(c) / top * plot.height()).max(1.0);
        painter.line_segment([Pos2::new(x, plot.bottom()), Pos2::new(x, plot.bottom() - h)], Stroke::new(1.0, if inside && !stale { seg } else { idle }));
    }

    // The value axis, and the ends of the selection.
    let font = egui::FontId::proportional(10.0);
    painter.text(Pos2::new(plot.left(), plot.bottom() + 2.0), egui::Align2::LEFT_TOP, fmt_value(hist.lo), font.clone(), text_color);
    painter.text(Pos2::new(plot.right(), plot.bottom() + 2.0), egui::Align2::RIGHT_TOP, fmt_value(hist.hi), font.clone(), text_color);
    if let Some((lo, hi)) = range {
        for (v, align) in [(lo, egui::Align2::RIGHT_BOTTOM), (hi, egui::Align2::LEFT_BOTTOM)] {
            let x = x_of(v).clamp(plot.left(), plot.right());
            painter.line_segment([Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())], Stroke::new(1.5, seg));
            // A handle on each end says it can be dragged.
            let handle = Rect::from_center_size(Pos2::new(x, plot.center().y), egui::vec2(7.0, 26.0));
            painter.rect_filled(handle, 2.0, seg);
            painter.rect_stroke(handle, 2.0, Stroke::new(1.0, text_color), egui::StrokeKind::Middle);
            painter.text(Pos2::new(x, plot.top() - 1.0), align, fmt_value(v), font.clone(), seg);
        }
    }

    // ----- selection with the mouse -----
    let span = hist.hi - hist.lo;
    let grab_at = |x: f32| range.map(|(lo, hi)| grab(x, x_of(lo), x_of(hi)));
    let mut changed = None;
    if response.drag_started()
        && let Some(p) = response.interact_pointer_pos()
    {
        *drag = Some(match (grab_at(p.x), range) {
            (Some(Grab::Low), _) => Drag::Low,
            (Some(Grab::High), _) => Drag::High,
            (Some(Grab::Middle), Some((lo, _))) => Drag::Move(v_of(p.x) - lo),
            _ => Drag::New(v_of(p.x)),
        });
    }
    if response.dragged()
        && let Some(what) = *drag
        && let Some(p) = response.interact_pointer_pos()
    {
        let v = v_of(p.x);
        let new = match (what, range) {
            (Drag::New(anchor), _) => (anchor.min(v), anchor.max(v)),
            (Drag::Low, Some((_, hi))) => (v.min(hi), hi),
            (Drag::High, Some((lo, _))) => (lo, v.max(lo)),
            // The whole range follows the pointer, and stops at the ends
            // of the data with its width.
            (Drag::Move(offset), Some((lo, hi))) => {
                let width = hi - lo;
                let nlo = (v - offset).clamp(hist.lo, (hist.hi - width).max(hist.lo));
                (nlo, nlo + width)
            }
            (_, None) => (v, v),
        };
        if Some(new) != range {
            changed = Some(Some(new));
        }
        ui.ctx().set_cursor_icon(if matches!(what, Drag::Move(_)) { egui::CursorIcon::Grabbing } else { egui::CursorIcon::ResizeHorizontal });
    }
    if response.drag_stopped() {
        *drag = None;
        // Said once more, for the range to be logged now that it is set.
        changed = changed.or(Some(range));
    }
    if response.double_clicked() {
        *drag = None;
        changed = Some(None);
    }
    if drag.is_none()
        && let Some(p) = response.hover_pos()
    {
        ui.ctx().set_cursor_icon(match grab_at(p.x) {
            Some(Grab::Middle) => egui::CursorIcon::Grab,
            Some(_) => egui::CursorIcon::ResizeHorizontal,
            None => egui::CursorIcon::Crosshair,
        });
        // The wheel widens or narrows the range around its center.
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0
            && let Some((lo, hi)) = range
        {
            let half = ((hi - lo) * 0.5 * (scroll * 0.005).exp()).max(span / BINS as f32 * 0.5);
            let center = (lo + hi) * 0.5;
            let new = ((center - half).max(hist.lo), (center + half).min(hist.hi));
            if new != (lo, hi) {
                changed = Some(Some(new));
            }
        }
        if plot.x_range().contains(p.x) {
            let bin = (((p.x - plot.left()) / plot.width() * BINS as f32) as usize).min(BINS - 1);
            painter.text(Pos2::new(plot.center().x, plot.bottom() + 2.0), egui::Align2::CENTER_TOP, format!("value {}   {} voxels", fmt_value(v_of(p.x)), hist.counts[bin]), font, text_color);
        }
    }
    changed
}

/// Write the mask of `lo … hi` under `parent`, in a new folder named after
/// the volume: one 8-bit TIFF per slice and a text file that says how it
/// was made. Returns the folder, the voxels in the segment and the files.
pub fn save_mask(vol: &Volume, lo: f32, hi: f32, parent: &Path) -> Result<(PathBuf, u64, usize), String> {
    let name = vol.folder.file_stem().map(|n| n.to_string_lossy().into_owned()).filter(|n| !n.is_empty()).unwrap_or_else(|| "volume".to_owned());
    // Never into a folder that is there already.
    let dir = (1..)
        .map(|i| parent.join(if i == 1 { format!("{name}_segmentation_mask") } else { format!("{name}_segmentation_mask_{i}") }))
        .find(|d| !d.exists())
        .expect("an unused folder name");
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let (nz, ny, nx) = vol.data.dim();
    let src = vol.data.as_slice().expect("volume is standard layout");
    let counts: Result<Vec<u64>, String> = src
        .par_chunks(ny * nx)
        .enumerate()
        .map(|(z, slice)| {
            let mask: Vec<u8> = slice.iter().map(|v| if *v >= lo && *v <= hi { 255 } else { 0 }).collect();
            let path = dir.join(format!("mask_{z:04}.tiff"));
            let file = std::fs::File::create(&path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
            let mut enc = tiff::encoder::TiffEncoder::new(std::io::BufWriter::new(file)).map_err(|e| format!("{}: {e}", path.display()))?;
            enc.write_image::<tiff::encoder::colortype::Gray8>(nx as u32, ny as u32, &mask).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(mask.iter().filter(|m| **m != 0).count() as u64)
        })
        .collect();
    let voxels: u64 = counts?.iter().sum();
    let total = (nz * ny * nx) as u64;
    let notes = format!(
        "Segmentation mask written by the VENUS 3-D Volume Viewer\n\nsource       : {}\nvalues       : {lo} … {hi} (both ends included)\nmask         : 255 in the segment, 0 outside; mask_<z>.tiff is slice z\nsize         : {nx} × {ny} × {nz} (X × Y × Z)\norientation  : {} (the slices are as shown in the viewer)\nin the segment: {voxels} voxels of {total} ({:.4} %)\nwritten      : {} by {}\n",
        vol.folder.display(),
        vol.orientation.label(),
        if total > 0 { 100.0 * voxels as f64 / total as f64 } else { 0.0 },
        chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
        logger::user_id(),
    );
    let notes_path = dir.join("segmentation.txt");
    std::fs::write(&notes_path, notes).map_err(|e| format!("cannot write {}: {e}", notes_path.display()))?;
    Ok((dir, voxels, nz))
}

#[cfg(test)]
mod tests {
    use super::*;
    use detector_orientation::Selection as Detector;
    use ndarray::Array3;

    #[test]
    fn the_histogram_counts_every_finite_voxel() {
        let mut values: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        values.push(f32::NAN);
        let hist = Histogram::of(&values, 0.0, 999.0);
        assert_eq!(hist.counts.len(), BINS);
        assert_eq!((hist.finite, hist.voxels), (1000, 1001));
        // The largest value is in the last bin, not past it.
        assert!(hist.counts[BINS - 1] > 0);
        // All of it, half of it, none of it.
        assert!((hist.count_in(0.0, 999.0) - 1000.0).abs() < 1.0);
        assert!((hist.count_in(0.0, 499.5) - 500.0).abs() < 3.0);
        assert_eq!(hist.count_in(2000.0, 3000.0), 0.0);
    }

    #[test]
    fn a_drag_resizes_or_moves_the_range_and_never_starts_it_again() {
        // The range is drawn from 100 to 300.
        assert_eq!(grab(100.0, 100.0, 300.0), Grab::Low);
        assert_eq!(grab(105.0, 100.0, 300.0), Grab::Low);
        assert_eq!(grab(296.0, 100.0, 300.0), Grab::High);
        assert_eq!(grab(200.0, 100.0, 300.0), Grab::Middle);
        // Outside: the nearest end comes along.
        assert_eq!(grab(20.0, 100.0, 300.0), Grab::Low);
        assert_eq!(grab(500.0, 100.0, 300.0), Grab::High);
        // A range too narrow to have a middle: left of it the low end,
        // right of it the high end.
        assert_eq!(grab(99.0, 100.0, 102.0), Grab::Low);
        assert_eq!(grab(103.0, 100.0, 102.0), Grab::High);
    }

    #[test]
    fn a_flat_volume_has_a_histogram() {
        let hist = Histogram::of(&[2.0; 10], 2.0, 2.0);
        assert_eq!(hist.finite, 10);
    }

    #[test]
    fn the_mask_is_255_in_the_range_and_is_never_written_over() {
        let data = Array3::<f32>::from_shape_fn((3, 2, 4), |(z, y, x)| (z * 100 + y * 10 + x) as f32);
        let vol = Volume::new(data, PathBuf::from("/somewhere/sample_a"), 3, Detector::default());
        let parent = std::env::temp_dir().join(format!("volume_3d_viewer_segment_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&parent);
        std::fs::create_dir_all(&parent).unwrap();
        // Slice 1 holds 100 … 113: 100, 101, 102, 103 and 110 are in 100 … 110.
        let (dir, voxels, slices) = save_mask(&vol, 100.0, 110.0, &parent).unwrap();
        assert_eq!((voxels, slices), (5, 3));
        assert_eq!(dir, parent.join("sample_a_segmentation_mask"));
        let mut dec = tiff::decoder::Decoder::new(std::fs::File::open(dir.join("mask_0001.tiff")).unwrap()).unwrap();
        assert_eq!(dec.dimensions().unwrap(), (4, 2));
        let tiff::decoder::DecodingResult::U8(mask) = dec.read_image().unwrap() else { panic!("8-bit mask expected") };
        assert_eq!(mask, vec![255, 255, 255, 255, 255, 0, 0, 0]);
        assert!(std::fs::read_to_string(dir.join("segmentation.txt")).unwrap().contains("100 … 110"));
        let (second, ..) = save_mask(&vol, 0.0, 1.0, &parent).unwrap();
        assert_eq!(second, parent.join("sample_a_segmentation_mask_2"));
        std::fs::remove_dir_all(&parent).unwrap();
    }
}
