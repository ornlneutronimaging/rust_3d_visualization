//! The colorscale shown next to the views: the colormap gradient with tick
//! labels, which also edits the display range — the same gestures as in the
//! Neutron Image Viewer. Dragging its top end moves the maximum, its bottom
//! end the minimum, its middle shifts both; the wheel widens or narrows the
//! range around its center; a double-click asks for the automatic contrast.

use egui::{Color32, Pos2, Rect, Sense, Stroke};

/// Strip width and the room reserved next to it for the tick labels.
pub const BAR_W: f32 = 14.0;
pub const TEXT_W: f32 = 52.0;

/// The smallest display span kept, as a fraction of the data range.
const MIN_SPAN_FRAC: f32 = 1e-4;

/// What a gesture on the colorscale asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ContrastEdit {
    /// New minimum and maximum.
    Set(f32, f32),
    /// Back to the automatic contrast.
    Auto,
}

/// Where the bar is grabbed: its top end moves the maximum, its bottom end
/// the minimum, the middle shifts both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BarZone {
    Top,
    Middle,
    Bottom,
}

/// The zone at `frac` of the bar height (0 = top, 1 = bottom): the ends are
/// the outer quarters.
fn bar_zone(frac: f32) -> BarZone {
    if frac < 0.25 {
        BarZone::Top
    } else if frac > 0.75 {
        BarZone::Bottom
    } else {
        BarZone::Middle
    }
}

/// 1×256 vertical gradient of a colormap lookup table; row 0 (top) is the
/// maximum.
pub fn gradient_image(lut: &[[u8; 3]; 256]) -> egui::ColorImage {
    let mut rgb = vec![0u8; 256 * 3];
    for i in 0..256 {
        rgb[i * 3..i * 3 + 3].copy_from_slice(&lut[255 - i]);
    }
    egui::ColorImage::from_rgb([1, 256], &rgb)
}

/// Draw the colorscale over the whole height available: the gradient `tex`
/// from `lo` (bottom) to `hi` (top). `data` is the value range the edits
/// stay inside. Returns the edit asked for this frame, if any, and whether
/// a drag just ended (the moment to log the new range).
pub fn show(
    ui: &mut egui::Ui,
    tex: &egui::TextureHandle,
    lo: f32,
    hi: f32,
    data: (f32, f32),
) -> (Option<ContrastEdit>, bool) {
    let (rect, response) = ui.allocate_exact_size(
        egui::vec2(BAR_W + TEXT_W, ui.available_height().max(0.0)),
        Sense::click_and_drag(),
    );
    if rect.height() < 40.0 {
        return (None, false);
    }
    // Keep the ends of the bar inside the rect so the min/max labels,
    // centered on the bar ends, don't clip.
    let bar = Rect::from_min_max(
        Pos2::new(rect.left(), rect.top() + 8.0),
        Pos2::new(rect.left() + BAR_W, rect.bottom() - 8.0),
    );
    let painter = ui.painter_at(rect);
    let full_uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
    painter.image(tex.id(), bar, full_uv, Color32::WHITE);

    let text_color = ui.visuals().text_color();
    painter.rect_stroke(
        bar,
        egui::CornerRadius::ZERO,
        Stroke::new(1.0, text_color.gamma_multiply(0.5)),
        egui::StrokeKind::Middle,
    );

    let n_ticks = 5;
    for i in 0..n_ticks {
        let t = i as f32 / (n_ticks - 1) as f32; // 0 = top
        let y = bar.top() + t * bar.height();
        let v = hi + (lo - hi) * t;
        painter.line_segment(
            [Pos2::new(bar.right(), y), Pos2::new(bar.right() + 3.0, y)],
            Stroke::new(1.0, text_color),
        );
        painter.text(
            Pos2::new(bar.right() + 5.0, y),
            egui::Align2::LEFT_CENTER,
            fmt_tick(v),
            egui::FontId::proportional(10.0),
            text_color,
        );
    }

    // ----- contrast edits -----
    let id = response.id;
    let frac_of = |p: Pos2| ((p.y - bar.top()) / bar.height()).clamp(0.0, 1.0);
    let mut edit = None;
    if response.drag_started()
        && let Some(p) = response.interact_pointer_pos()
    {
        ui.data_mut(|d| d.insert_temp(id, bar_zone(frac_of(p))));
    }
    let dragging = ui.data(|d| d.get_temp::<BarZone>(id));
    if response.dragged()
        && let Some(zone) = dragging
    {
        let dy = response.drag_delta().y / bar.height();
        let (nlo, nhi) = drag(lo, hi, zone, dy, data);
        if (nlo, nhi) != (lo, hi) {
            edit = Some(ContrastEdit::Set(nlo, nhi));
        }
        ui.ctx().set_cursor_icon(match zone {
            BarZone::Middle => egui::CursorIcon::Grabbing,
            _ => egui::CursorIcon::ResizeVertical,
        });
    }
    let released = response.drag_stopped();
    if released {
        ui.data_mut(|d| d.remove::<BarZone>(id));
    }
    if response.double_clicked() {
        edit = Some(ContrastEdit::Auto);
    }
    if response.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 {
            let (nlo, nhi) = scale(lo, hi, (-scroll * 0.005).exp(), data);
            if (nlo, nhi) != (lo, hi) {
                edit = Some(ContrastEdit::Set(nlo, nhi));
            }
        }
        // Grips at the ends say the bar can be dragged.
        let grip = Stroke::new(1.5, text_color);
        for y in [bar.top() + 3.0, bar.bottom() - 3.0] {
            painter.line_segment(
                [Pos2::new(bar.left() + 3.0, y), Pos2::new(bar.right() - 3.0, y)],
                grip,
            );
        }
        if dragging.is_none()
            && let Some(p) = response.hover_pos()
        {
            let frac = frac_of(p);
            ui.ctx().set_cursor_icon(match bar_zone(frac) {
                BarZone::Middle => egui::CursorIcon::Grab,
                _ => egui::CursorIcon::ResizeVertical,
            });
            let v = hi + (lo - hi) * frac;
            response.on_hover_text(format!(
                "{}\nDrag the top end to set the maximum, the bottom end the minimum, \
                 the middle to shift both; wheel to widen or narrow; double-click for \
                 auto contrast",
                fmt_tick(v)
            ));
        }
    }
    (edit, released)
}

/// The range after dragging `zone` of a bar spanning `lo` (bottom) … `hi`
/// (top) by `dy_frac` of the bar height (positive = downwards, i.e. towards
/// lower values): a drag of the whole height moves the end by the whole
/// span. Kept inside `data` (a shift slides back in, keeping its span); the
/// edit is refused when it would leave no span.
fn drag(lo: f32, hi: f32, zone: BarZone, dy_frac: f32, data: (f32, f32)) -> (f32, f32) {
    let span = hi - lo;
    if !(span > 0.0) || !dy_frac.is_finite() {
        return (lo, hi);
    }
    let d = -dy_frac * span;
    let (mut nlo, mut nhi) = match zone {
        BarZone::Top => (lo, hi + d),
        BarZone::Bottom => (lo + d, hi),
        BarZone::Middle => (lo + d, hi + d),
    };
    if zone == BarZone::Middle {
        if nlo < data.0 {
            nhi += data.0 - nlo;
            nlo = data.0;
        }
        if nhi > data.1 {
            nlo -= nhi - data.1;
            nhi = data.1;
        }
        nlo = nlo.max(data.0);
    } else {
        nlo = nlo.clamp(data.0, data.1);
        nhi = nhi.clamp(data.0, data.1);
    }
    keep_span(lo, hi, nlo, nhi, data)
}

/// The range with its span scaled by `factor` around its center (the wheel
/// over the bar), inside `data`.
fn scale(lo: f32, hi: f32, factor: f32, data: (f32, f32)) -> (f32, f32) {
    let span = hi - lo;
    if !(span > 0.0) || !factor.is_finite() || factor <= 0.0 {
        return (lo, hi);
    }
    let c = (lo + hi) / 2.0;
    let half = span / 2.0 * factor;
    let nlo = (c - half).clamp(data.0, data.1);
    let nhi = (c + half).clamp(data.0, data.1);
    keep_span(lo, hi, nlo, nhi, data)
}

/// `(nlo, nhi)` unless they leave less than the minimum span, in which case
/// the previous range stands.
fn keep_span(lo: f32, hi: f32, nlo: f32, nhi: f32, data: (f32, f32)) -> (f32, f32) {
    let min_span = (data.1 - data.0).abs() * MIN_SPAN_FRAC;
    if nlo.is_finite() && nhi.is_finite() && nhi - nlo >= min_span && nlo < nhi {
        (nlo, nhi)
    } else {
        (lo, hi)
    }
}

/// Compact tick label: scientific notation for very large or very small
/// values, plain decimals otherwise.
fn fmt_tick(v: f32) -> String {
    let a = v.abs();
    if a >= 1e5 || (a > 0.0 && a < 1e-2) {
        format!("{v:.2e}")
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.2}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drags_move_one_end_or_shift_both_inside_the_data() {
        let data = (0.0, 100.0);
        // Dragging the top end down by a quarter of the bar lowers the max
        // by a quarter of the span.
        assert_eq!(drag(20.0, 60.0, BarZone::Top, 0.25, data), (20.0, 50.0));
        // Dragging the bottom end up raises the min.
        assert_eq!(drag(20.0, 60.0, BarZone::Bottom, -0.5, data), (40.0, 60.0));
        // The middle shifts both, keeping the span, and stops at the data.
        assert_eq!(drag(20.0, 60.0, BarZone::Middle, -0.5, data), (40.0, 80.0));
        assert_eq!(drag(20.0, 60.0, BarZone::Middle, -2.0, data), (60.0, 100.0));
        assert_eq!(drag(20.0, 60.0, BarZone::Middle, 2.0, data), (0.0, 40.0));
        // An end never crosses the other: the edit is refused.
        assert_eq!(drag(20.0, 60.0, BarZone::Top, 1.5, data), (20.0, 60.0));
        // An end stays inside the data range.
        assert_eq!(drag(20.0, 60.0, BarZone::Top, -2.0, data), (20.0, 100.0));
        assert_eq!(bar_zone(0.1), BarZone::Top);
        assert_eq!(bar_zone(0.5), BarZone::Middle);
        assert_eq!(bar_zone(0.9), BarZone::Bottom);
    }

    #[test]
    fn wheel_scales_the_span_around_its_center() {
        let data = (0.0, 100.0);
        assert_eq!(scale(20.0, 60.0, 0.5, data), (30.0, 50.0));
        // Widened around the center (40), clamped at the data minimum.
        assert_eq!(scale(20.0, 60.0, 2.0, data), (0.0, 80.0));
        assert_eq!(scale(20.0, 60.0, 10.0, data), (0.0, 100.0));
        // Too narrow: refused.
        assert_eq!(scale(20.0, 60.0, 1e-9, data), (20.0, 60.0));
    }

    #[test]
    fn gradient_has_the_maximum_on_top() {
        let mut lut = [[0u8; 3]; 256];
        lut[255] = [9, 9, 9];
        let img = gradient_image(&lut);
        assert_eq!(img.size, [1, 256]);
        assert_eq!(img.pixels[0], Color32::from_rgb(9, 9, 9));
    }
}
