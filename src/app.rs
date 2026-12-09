//! The viewer application: folder loading with progress, orthogonal slice
//! views (axial / coronal / sagittal) and an interactive 3-D rendering tab.

use crate::colorbar::{self, ContrastEdit};
use crate::colormap::Colormap;
use crate::hyper::{self, HyperSet};
use crate::loader::{self, Detector, Selection};
use crate::logger;
use crate::render3d::{self, Mat3, RenderMode, RendererState};
use crate::segment::{self, Segment};
use crate::volume::{TextureData, Volume};
use anyhow::Result;
use egui::{Color32, RichText, Sense, Stroke, TextureHandle, TextureOptions};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};

const TEXTURE_RESOLUTIONS: [usize; 6] = [128, 192, 256, 320, 384, 512];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    View3D,
    Slices,
}

/// Axial = fixed z, Coronal = fixed y, Sagittal = fixed x.
const SLICE_NAMES: [&str; 3] = ["Axial (Z)", "Coronal (Y)", "Sagittal (X)"];

/// Color of each slice view — its title, its frame, its line in the other
/// two views and its plane in the 3-D view (the colors of the axes: Z blue,
/// Y green, X red; the same as in the shader).
const PLANE_COLORS: [Color32; 3] = [
    Color32::from_rgb(90, 140, 240),
    Color32::from_rgb(90, 200, 90),
    Color32::from_rgb(230, 80, 80),
];

enum LoadMsg {
    Progress(usize, usize),
    Done(Result<Volume>),
    /// A rehydrated hyperspectral file: the component volumes and the
    /// basis, from which the TOF volumes are computed.
    DoneHyper(Result<HyperSet>),
}

struct LoadJob {
    rx: Receiver<LoadMsg>,
    done: usize,
    total: usize,
    /// Whether the load is a rehydrated file (the progress counts its
    /// component volumes, not slices).
    hyper: bool,
}

/// A TOF selection on a rehydrated file: the first bin and the number of
/// bins averaged.
type TofRange = (usize, usize);

pub struct ViewerApp {
    volume: Option<Arc<Volume>>,
    loading: Option<LoadJob>,
    ds_job: Option<Receiver<TextureData>>,
    status: String,
    /// Path of the last load, so a detector change can reload it.
    last_path: Option<PathBuf>,
    /// Detector chosen by the user (side-panel combobox / `--detector`),
    /// which decides how the slices are oriented on load; `None` = guess it
    /// from the folder layout (`images/tpx1`, `images/ikonxl`, …).
    detector_override: Option<Detector>,

    // The rehydrated hyperspectral data set the volume comes from, when
    // it does: the TOF range shown, the one being computed, the one asked
    // for while that computation ran.
    hyper: Option<Arc<HyperSet>>,
    tof_bin: usize,
    tof_width: usize,
    tof_shown: Option<TofRange>,
    tof_job: Option<(TofRange, Receiver<Volume>)>,
    tof_pending: Option<TofRange>,

    // Display settings shared by all views.
    cmap: Colormap,
    wmin: f32,
    wmax: f32,
    /// Gradient of the colorscale and the colormap it was built for.
    cbar_tex: Option<(Colormap, TextureHandle)>,

    tab: Tab,

    // Slice views: current index, cached texture and the (index, wmin, wmax,
    // cmap) key it was built for.
    slice_ix: [usize; 3],
    slice_tex: [Option<TextureHandle>; 3],
    slice_key: [Option<(usize, u32, u32, u8)>; 3],
    /// The segment the slice textures were built with.
    slice_seg: Option<segment::Selection>,
    slice_readout: [String; 3],
    /// Slices tab: the 3-D view next to the three slices.
    show_locator: bool,
    /// The imaging logo of the top bar (decoded on the first frame).
    logo: Option<TextureHandle>,
    /// The planes of the three slices in the 3-D view of the Slices tab,
    /// and their lines in the slice views.
    show_planes: bool,

    // 3-D view.
    renderer: Arc<Mutex<RendererState>>,
    rot: Mat3, // volume space -> view space
    zoom: f32,
    pan: [f32; 2],
    mode: RenderMode,
    steps: i32,
    density: f32,
    clip_min: [f32; 3],
    clip_max: [f32; 3],
    tex_res: usize,
    tex_dims: Option<[usize; 3]>,

    /// Segmentation by a range of values (see `segment.rs`).
    segment: Segment,
    /// The display range to go back to, while the colorscale spans the
    /// range of the segment.
    window_before_segment: Option<(f32, f32)>,
}

fn initial_rotation() -> Mat3 {
    render3d::mat3_mul(&render3d::rot_x(0.35), &render3d::rot_y(-0.55))
}

impl ViewerApp {
    pub fn new() -> Self {
        Self {
            volume: None,
            loading: None,
            ds_job: None,
            status: "Browse or drop a folder of TIFF slices, or a multi-page TIFF file."
                .to_owned(),
            last_path: None,
            detector_override: None,
            hyper: None,
            tof_bin: 0,
            tof_width: 1,
            tof_shown: None,
            tof_job: None,
            tof_pending: None,
            cmap: Colormap::Gray,
            wmin: 0.0,
            wmax: 1.0,
            cbar_tex: None,
            tab: Tab::View3D,
            slice_ix: [0; 3],
            slice_tex: [None, None, None],
            slice_key: [None; 3],
            slice_seg: None,
            slice_readout: std::array::from_fn(|_| String::new()),
            show_locator: true,
            logo: None,
            show_planes: true,
            renderer: RendererState::new(),
            rot: initial_rotation(),
            zoom: 1.5,
            pan: [0.0, 0.0],
            mode: RenderMode::Mip,
            steps: 256,
            density: 12.0,
            clip_min: [0.0; 3],
            clip_max: [1.0; 3],
            tex_res: 256,
            tex_dims: None,
            segment: Segment::default(),
            window_before_segment: None,
        }
    }

    // ----- loading ----------------------------------------------------------

    /// Force the detector (hence the orientation) the slices are loaded
    /// with, `None` to go back to the automatic guess (the `--detector`
    /// command-line option).
    pub fn set_detector_override(&mut self, detector: Option<Detector>) {
        self.detector_override = detector;
    }

    /// Detector to load `path` with: the user's override, else the folder
    /// layout.
    fn detector_for(&self, path: &Path) -> Selection {
        let mut sel = Selection::from_path(path);
        sel.manual = self.detector_override;
        sel
    }

    /// Side-panel combobox choosing the detector (hence the orientation on
    /// load): "auto" follows the folder layout, the other entries force one.
    /// Changing it reloads the volume.
    fn detector_combo(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            ui.label("Detector:").on_hover_text(
                "How the slices are oriented on load: Timepix → transposed, CCD → flipped \
                 vertically, QHY → rotated 90° counterclockwise. 'auto' recognizes the detector \
                 from the folder layout (images/tpx1, images/ikonxl, …); reconstructed \
                 slices outside those folders are shown as-is.",
            );
            let auto_text = match self.volume.as_ref() {
                Some(v) if v.detector.is_auto() => format!("auto: {}", v.detector.summary()),
                _ => "auto".to_owned(),
            };
            let current = match self.detector_override {
                None => auto_text.clone(),
                Some(d) => d.label().to_owned(),
            };
            let mut changed = false;
            egui::ComboBox::from_id_salt("detector")
                .selected_text(current)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(self.detector_override.is_none(), auto_text)
                        .on_hover_text("Guess the detector from the folder layout")
                        .clicked()
                        && self.detector_override.is_some()
                    {
                        self.detector_override = None;
                        changed = true;
                    }
                    for d in Detector::ALL {
                        if ui
                            .selectable_label(self.detector_override == Some(d), d.label())
                            .on_hover_text(d.description())
                            .clicked()
                            && self.detector_override != Some(d)
                        {
                            self.detector_override = Some(d);
                            changed = true;
                        }
                    }
                });
            if let Some(v) = self.volume.as_ref() {
                ui.label(RichText::new(v.orientation.label()).weak())
                    .on_hover_text(v.detector.detector().description());
            }
            if changed {
                logger::log(format!(
                    "Detector set to {}",
                    self.detector_override.map_or("auto", |d| d.label())
                ));
            }
            if changed && self.loading.is_none()
                && let Some(path) = self.last_path.clone()
            {
                self.start_load(path, ctx);
            }
        });
    }

    /// Start loading `path` — a folder of TIFF slices or a single
    /// (multi-page) TIFF file — on a background thread.
    pub fn start_load(&mut self, path: PathBuf, ctx: &egui::Context) {
        if hyper::is_hyper_file(&path) {
            self.start_load_hyper(path, ctx);
            return;
        }
        let detector = self.detector_for(&path);
        self.last_path = Some(path.clone());
        let (tx, rx) = channel();
        let ctx2 = ctx.clone();
        let path2 = path.clone();
        std::thread::spawn(move || {
            let progress_tx = Mutex::new(tx.clone());
            let ctx3 = ctx2.clone();
            let result = loader::load_path(&path2, detector, move |done, total| {
                let _ = progress_tx.lock().unwrap().send(LoadMsg::Progress(done, total));
                ctx3.request_repaint();
            });
            let _ = tx.send(LoadMsg::Done(result));
            ctx2.request_repaint();
        });
        self.loading = Some(LoadJob { rx, done: 0, total: 0, hyper: false });
        self.status = format!("Loading {}…", path.display());
        logger::log(format!(
            "{} (detector: {})",
            self.status,
            self.detector_override.map_or("auto", |d| d.label())
        ));
    }

    /// Start loading a rehydrated hyperspectral file (the component
    /// volumes and the basis) on a background thread; the volume of the
    /// middle TOF bin is shown first.
    fn start_load_hyper(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.last_path = Some(path.clone());
        let (tx, rx) = channel();
        let ctx2 = ctx.clone();
        let path2 = path.clone();
        std::thread::spawn(move || {
            let progress_tx = Mutex::new(tx.clone());
            let ctx3 = ctx2.clone();
            let result = HyperSet::load(&path2, move |done, total| {
                let _ = progress_tx.lock().unwrap().send(LoadMsg::Progress(done, total));
                ctx3.request_repaint();
            });
            let _ = tx.send(LoadMsg::DoneHyper(result));
            ctx2.request_repaint();
        });
        self.loading = Some(LoadJob { rx, done: 0, total: 0, hyper: true });
        self.status = format!("Loading the rehydrated file {}…", path.display());
        logger::log(&self.status);
    }

    /// The rehydrated file is in: show the volume of its middle TOF bin.
    fn apply_hyper(&mut self, set: HyperSet, ctx: &egui::Context) {
        logger::log(format!(
            "Rehydrated file loaded: {} components, {} TOF bins, volumes of {} × {} × {} (X × Y × Z){}",
            set.n_components,
            set.bins,
            set.shape[2],
            set.shape[1],
            set.shape[0],
            if set.tof_s.is_some() { ", TOF axis present" } else { ", no TOF axis" }
        ));
        self.volume = None;
        self.tex_dims = None;
        self.renderer.lock().unwrap().has_volume = false;
        self.tof_bin = set.bins / 2;
        self.tof_width = 1;
        self.tof_shown = None;
        self.tof_job = None;
        self.tof_pending = None;
        self.hyper = Some(Arc::new(set));
        self.request_tof_volume(ctx);
    }

    /// Compute the volume of the TOF range selected, on a background
    /// thread — or note it for when the computation in flight is done.
    fn request_tof_volume(&mut self, ctx: &egui::Context) {
        let Some(set) = &self.hyper else { return };
        let (first, last) = set.bin_range(self.tof_bin, self.tof_width);
        let range = (first, last - first);
        if self.tof_shown == Some(range) && self.tof_job.is_none() {
            return;
        }
        if let Some((running, _)) = &self.tof_job {
            if *running != range {
                self.tof_pending = Some(range);
            }
            return;
        }
        self.tof_pending = None;
        let set = Arc::clone(set);
        let ctx = ctx.clone();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let _ = tx.send(set.volume(range.0, range.1));
            ctx.request_repaint();
        });
        self.tof_job = Some((range, rx));
    }

    fn poll_tof_volume(&mut self, ctx: &egui::Context) {
        let Some((range, rx)) = &self.tof_job else { return };
        let range = *range;
        let Ok(vol) = rx.try_recv() else { return };
        self.tof_job = None;
        self.tof_shown = Some(range);
        if self.volume.is_none() {
            // The first volume of the file: the window and the views are
            // set from it.
            self.apply_volume(vol, ctx);
        } else {
            // Another TOF bin of the same data set: keep the window, the
            // slices and the camera, so the bins compare.
            self.status = self.hyper_status(&vol);
            self.volume = Some(Arc::new(vol));
            self.slice_key = [None; 3];
            self.spawn_downsample(ctx);
        }
        if self.tof_pending.take().is_some() {
            self.request_tof_volume(ctx);
        }
    }

    fn hyper_status(&self, vol: &Volume) -> String {
        match &self.hyper {
            Some(set) => format!(
                "{} — TOF {} — volume of {}x{}x{} (X × Y × Z), {} components",
                set.path.display(),
                set.range_label(self.tof_bin, self.tof_width),
                vol.nx(),
                vol.ny(),
                vol.nz(),
                set.n_components
            ),
            None => String::new(),
        }
    }

    fn poll_load(&mut self, ctx: &egui::Context) {
        let mut result = None;
        if let Some(job) = &mut self.loading {
            while let Ok(msg) = job.rx.try_recv() {
                match msg {
                    LoadMsg::Progress(done, total) => {
                        job.done = done;
                        job.total = total;
                    }
                    LoadMsg::Done(res) => result = Some(Ok(res)),
                    LoadMsg::DoneHyper(res) => result = Some(Err(res)),
                }
            }
        }
        if let Some(res) = result {
            self.loading = None;
            match res {
                Ok(Ok(vol)) => {
                    self.hyper = None;
                    self.tof_shown = None;
                    self.tof_job = None;
                    self.apply_volume(vol, ctx);
                }
                Err(Ok(set)) => self.apply_hyper(set, ctx),
                Ok(Err(e)) | Err(Err(e)) => {
                    self.status = format!("Load failed: {e:#}");
                    logger::error(&self.status);
                }
            }
        }
    }

    fn apply_volume(&mut self, vol: Volume, ctx: &egui::Context) {
        let vol = Arc::new(vol);
        // A new volume, a new display range to go back to.
        self.window_before_segment = None;
        self.wmin = vol.p_low;
        self.wmax = vol.p_high;
        if self.wmax <= self.wmin {
            self.wmax = self.wmin + 1.0;
        }
        self.slice_ix = [vol.nz() / 2, vol.ny() / 2, vol.nx() / 2];
        self.slice_key = [None; 3];
        self.clip_min = [0.0; 3];
        self.clip_max = [1.0; 3];
        self.reset_view();
        {
            let mut r = self.renderer.lock().unwrap();
            r.pending_cmap = Some(self.cmap.lut());
            r.has_volume = false;
        }
        self.tex_dims = None;
        self.status = if self.hyper.is_some() {
            self.hyper_status(&vol)
        } else {
            format!(
                "Loaded {} slices of {}x{} from {} — {}: {}",
                vol.nz(),
                vol.nx(),
                vol.ny(),
                vol.folder.display(),
                vol.detector.summary(),
                vol.orientation.label()
            )
        };
        logger::log(format!(
            "{} (value range {:.6} … {:.6}, auto-contrast {:.6} … {:.6})",
            self.status, vol.vmin, vol.vmax, vol.p_low, vol.p_high
        ));
        self.volume = Some(vol);
        self.spawn_downsample(ctx);
    }

    fn spawn_downsample(&mut self, ctx: &egui::Context) {
        let Some(vol) = &self.volume else { return };
        let vol = Arc::clone(vol);
        let res = self.tex_res;
        logger::log(format!("Downsampling volume to a 3-D texture of at most {res}³"));
        let ctx = ctx.clone();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let td = vol.downsample_for_texture(res);
            let _ = tx.send(td);
            ctx.request_repaint();
        });
        self.ds_job = Some(rx);
    }

    fn poll_downsample(&mut self) {
        let Some(rx) = &self.ds_job else { return };
        if let Ok(td) = rx.try_recv() {
            let [dx, dy, dz] = td.dims;
            logger::log(format!("3-D texture ready: {dx} × {dy} × {dz}"));
            self.tex_dims = Some(td.dims);
            self.renderer.lock().unwrap().pending_volume = Some(td);
            self.ds_job = None;
        }
    }

    /// Where the folder / file browsers open, as in the Neutron Image
    /// Viewer: always in a folder, never on the "Recent" page of the dialog
    /// (which lists no folder and starts in its search box). Next to the
    /// volume that is loaded, or that was asked for last; before any, in the
    /// data folder of the instrument of this machine.
    fn browser_start_dir(&self) -> PathBuf {
        let loaded = self.volume.as_ref().map(|vol| vol.folder.as_path());
        if let Some(parent) = loaded.or(self.last_path.as_deref()).and_then(|p| p.parent()).filter(|p| p.is_dir()) {
            return parent.to_path_buf();
        }
        let host = logger::hostname().to_lowercase();
        let roots = if host.contains("mars") || host.contains("cg1d") { ["/HFIR/CG1D", "/SNS/VENUS"] } else { ["/SNS/VENUS", "/HFIR/CG1D"] };
        roots
            .iter()
            .map(PathBuf::from)
            .find(|p| p.is_dir())
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("/"))
    }

    fn browse(&mut self, ctx: &egui::Context) {
        let dialog = rfd::FileDialog::new()
            .set_title("Select a folder of reconstructed TIFF slices")
            .set_directory(self.browser_start_dir());
        match dialog.pick_folder() {
            Some(dir) => {
                logger::log(format!("Browse folder: picked {}", dir.display()));
                self.start_load(dir, ctx);
            }
            None => logger::log("Browse folder: dialog cancelled"),
        }
    }

    fn browse_file(&mut self, ctx: &egui::Context) {
        let dialog = rfd::FileDialog::new()
            .set_title("Select a multi-page TIFF file")
            .add_filter("TIFF", loader::SUPPORTED_EXTENSIONS)
            .set_directory(self.browser_start_dir());
        match dialog.pick_file() {
            Some(file) => {
                logger::log(format!("Open TIFF file: picked {}", file.display()));
                self.start_load(file, ctx);
            }
            None => logger::log("Open TIFF file: dialog cancelled"),
        }
    }

    fn browse_hyper(&mut self, ctx: &egui::Context) {
        let dialog = rfd::FileDialog::new()
            .set_title("Select a rehydrated hyperspectral file (NeCTAR)")
            .add_filter("HDF5", hyper::EXTENSIONS)
            .set_directory(self.browser_start_dir());
        match dialog.pick_file() {
            Some(file) => {
                logger::log(format!("Open rehydrated file: picked {}", file.display()));
                self.start_load(file, ctx);
            }
            None => logger::log("Open rehydrated file: dialog cancelled"),
        }
    }

    /// Dim the window while TIFFs are dragged over it and start a load when
    /// a folder or TIFF file is dropped.
    fn handle_drag_and_drop(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("drop_overlay"),
            ));
            let rect = ctx.content_rect();
            painter.rect_filled(rect, 0.0, Color32::from_black_alpha(160));
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Drop a folder of TIFF slices, a multi-page TIFF file or a rehydrated .h5 file",
                egui::FontId::proportional(22.0),
                Color32::WHITE,
            );
        }

        let dropped: Option<PathBuf> =
            ctx.input(|i| i.raw.dropped_files.iter().find_map(|f| f.path.clone()));
        let Some(path) = dropped else { return };
        if self.loading.is_some() {
            logger::warn(format!(
                "Dropped {} ignored: a load is still running",
                path.display()
            ));
            return;
        }
        logger::log(format!("Dropped: {}", path.display()));
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        if path.is_dir()
            || loader::SUPPORTED_EXTENSIONS.contains(&ext.as_str())
            || hyper::EXTENSIONS.contains(&ext.as_str())
        {
            self.start_load(path, ctx);
        } else {
            self.status = format!(
                "Cannot load {}: not a TIFF file, a folder or a rehydrated .h5 file",
                path.display()
            );
            logger::error(&self.status);
        }
    }

    /// "Full colorscale over the range" of the segmentation: while it is on,
    /// the display range is the range selected — the min / max sliders and
    /// the colorscale show it, and follow it. Off again (or the panel
    /// closed), the display range is back to what it was.
    fn follow_segment_colorscale(&mut self) {
        match (self.segment.colorscale_range(), self.window_before_segment) {
            (Some((lo, hi)), before) => {
                if before.is_none() {
                    self.window_before_segment = Some((self.wmin, self.wmax));
                }
                self.wmin = lo;
                self.wmax = hi;
            }
            (None, Some((lo, hi))) => {
                self.wmin = lo;
                self.wmax = hi;
                self.window_before_segment = None;
            }
            (None, None) => {}
        }
    }

    fn reset_view(&mut self) {
        self.rot = initial_rotation();
        self.zoom = 1.5;
        self.pan = [0.0, 0.0];
    }

    // ----- left control panel ----------------------------------------------

    fn ui_controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let Some(vol) = self.volume.clone() else { return };

        ui.heading("Data");
        ui.label(RichText::new(vol.folder.display().to_string()).small().weak());
        ui.label(format!(
            "{} × {} × {}  (X × Y × Z)",
            vol.nx(),
            vol.ny(),
            vol.nz()
        ));
        if let Some(set) = self.hyper.clone() {
            ui.label(
                RichText::new(format!(
                    "4-D: {} TOF bins, {} components{}",
                    set.bins,
                    set.n_components,
                    if set.dataset_name.is_empty() {
                        String::new()
                    } else {
                        format!(" — {}", set.dataset_name)
                    }
                ))
                .small()
                .weak(),
            );
        }
        if ui.button("📂 Browse folder…").clicked() {
            self.browse(ctx);
        }
        if ui.button("🗄 Open TIFF file…").clicked() {
            self.browse_file(ctx);
        }
        if ui
            .button("🧊 Open rehydrated file…")
            .on_hover_text("a 4-D hyperspectral CT (one volume per TOF bin) written by NeCTAR's rehydration")
            .clicked()
        {
            self.browse_hyper(ctx);
        }
        if self.hyper.is_none() {
            self.detector_combo(ui, ctx);
        }

        if let Some(set) = self.hyper.clone() {
            ui.separator();
            ui.heading("TOF");
            ui.label(
                RichText::new(
                    "the volume shown is the attenuation at this TOF bin — or the mean over \
                     several bins, which is less noisy: Σ components × basis",
                )
                .small()
                .weak(),
            );
            let last_bin = set.bins.saturating_sub(1);
            let mut changed = false;
            changed |= ui
                .add(
                    egui::Slider::new(&mut self.tof_bin, 0..=last_bin)
                        .text("bin")
                        .smart_aim(false),
                )
                .changed();
            ui.horizontal(|ui| {
                ui.label("bins averaged");
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut self.tof_width)
                            .range(1..=set.bins.max(1))
                            .speed(0.2),
                    )
                    .on_hover_text("the mean of this many bins from the one selected")
                    .changed();
                if ui.small_button("◀").on_hover_text("previous bin(s)").clicked() {
                    self.tof_bin = self.tof_bin.saturating_sub(self.tof_width.max(1));
                    changed = true;
                }
                if ui.small_button("▶").on_hover_text("next bin(s)").clicked() {
                    self.tof_bin = (self.tof_bin + self.tof_width.max(1)).min(last_bin);
                    changed = true;
                }
            });
            ui.label(RichText::new(set.range_label(self.tof_bin, self.tof_width)).small());
            if changed {
                self.request_tof_volume(ctx);
            }
            if self.tof_job.is_some() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new("computing the volume…").small().weak());
                });
            }
        }

        ui.separator();
        ui.heading("Display");

        let before = self.cmap;
        egui::ComboBox::from_label("Colormap")
            .selected_text(self.cmap.label())
            .show_ui(ui, |ui| {
                for c in Colormap::ALL {
                    ui.selectable_value(&mut self.cmap, c, c.label());
                }
            });
        if before != self.cmap {
            logger::log(format!("Colormap: {}", self.cmap.label()));
            self.renderer.lock().unwrap().pending_cmap = Some(self.cmap.lut());
        }

        let (vmin, vmax) = (vol.vmin, vol.vmax.max(vol.vmin + 1e-30));
        ui.add(
            egui::Slider::new(&mut self.wmin, vmin..=vmax)
                .text("min")
                .smart_aim(false),
        );
        ui.add(
            egui::Slider::new(&mut self.wmax, vmin..=vmax)
                .text("max")
                .smart_aim(false),
        );
        if self.wmax <= self.wmin {
            self.wmax = self.wmin + (vmax - vmin).max(1e-30) * 1e-4;
        }
        ui.horizontal(|ui| {
            if ui.button("Auto contrast").clicked() {
                self.wmin = vol.p_low;
                self.wmax = vol.p_high.max(vol.p_low + 1e-30);
                logger::log(format!("Auto contrast: display range {:.6} … {:.6}", self.wmin, self.wmax));
            }
            if ui.button("Full range").clicked() {
                self.wmin = vmin;
                self.wmax = vmax;
                logger::log(format!("Full range: display range {:.6} … {:.6}", self.wmin, self.wmax));
            }
        });

        ui.separator();
        ui.heading("3-D rendering");

        let before_mode = self.mode;
        for m in RenderMode::ALL {
            ui.radio_value(&mut self.mode, m, m.label());
        }
        if before_mode != self.mode {
            logger::log(format!("Render mode: {}", self.mode.label()));
        }
        ui.add(egui::Slider::new(&mut self.steps, 64..=768).text("Quality (ray steps)"));
        ui.add_enabled(
            self.mode != RenderMode::Mip,
            egui::Slider::new(&mut self.density, 0.5..=60.0)
                .logarithmic(true)
                .text("Density / gain"),
        );

        let before_res = self.tex_res;
        egui::ComboBox::from_label("3-D texture size")
            .selected_text(format!("≤ {}³", self.tex_res))
            .show_ui(ui, |ui| {
                for r in TEXTURE_RESOLUTIONS {
                    ui.selectable_value(&mut self.tex_res, r, format!("≤ {r}³"));
                }
            });
        if before_res != self.tex_res {
            logger::log(format!("3-D texture size: ≤ {}³", self.tex_res));
            self.spawn_downsample(ctx);
        }
        match (&self.ds_job, self.tex_dims) {
            (Some(_), _) => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Downsampling volume…");
                });
            }
            (None, Some([dx, dy, dz])) => {
                ui.label(RichText::new(format!("3-D texture: {dx} × {dy} × {dz}")).small().weak());
            }
            _ => {}
        }

        egui::CollapsingHeader::new("Clip box")
            .default_open(false)
            .show(ui, |ui| {
                for (axis, label) in ["X", "Y", "Z"].iter().enumerate() {
                    ui.label(*label);
                    ui.add(
                        egui::Slider::new(&mut self.clip_min[axis], 0.0..=1.0).text("min"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.clip_max[axis], 0.0..=1.0).text("max"),
                    );
                    if self.clip_max[axis] < self.clip_min[axis] {
                        self.clip_max[axis] = self.clip_min[axis];
                    }
                }
                if ui.button("Reset clip").clicked() {
                    logger::log("Reset clip box");
                    self.clip_min = [0.0; 3];
                    self.clip_max = [1.0; 3];
                }
            });

        if ui.button("Reset view").clicked() {
            logger::log("Reset view");
            self.reset_view();
        }
    }

    /// The option showing where the three slices are: their planes in the
    /// 3-D view of the Slices tab and their lines in the slice views.
    fn planes_checkbox(&mut self, ui: &mut egui::Ui) {
        if ui
            .checkbox(&mut self.show_planes, "Show slice planes")
            .on_hover_text(
                "Where the three slices of the Slices tab are in the volume: a plane per slice \
                 in the 3-D view next to them (axial Z blue, coronal Y green, sagittal X red) and, in each \
                 slice, the lines of the other two",
            )
            .changed()
        {
            logger::log(format!("Slice planes: {}", if self.show_planes { "shown" } else { "hidden" }));
        }
    }

    // ----- colorscale -------------------------------------------------------

    /// The colorscale right of the views, shared by the 3-D rendering and
    /// the slices; the display range is edited directly on it.
    fn ui_colorbar(&mut self, ui: &mut egui::Ui) {
        let Some(vol) = self.volume.clone() else { return };
        if self.cbar_tex.as_ref().map(|(c, _)| *c) != Some(self.cmap) {
            let tex = ui.ctx().load_texture(
                "colorbar",
                colorbar::gradient_image(&self.cmap.lut()),
                TextureOptions::LINEAR,
            );
            self.cbar_tex = Some((self.cmap, tex));
        }
        let Some((_, tex)) = &self.cbar_tex else { return };
        // The edits stay inside the data — and the current range, which can
        // lie outside the volume of another TOF bin.
        let data = (vol.vmin.min(self.wmin), vol.vmax.max(self.wmax));
        let (edit, released) = colorbar::show(ui, tex, self.wmin, self.wmax, data);
        match edit {
            Some(ContrastEdit::Set(lo, hi)) => {
                self.wmin = lo;
                self.wmax = hi;
            }
            Some(ContrastEdit::Auto) => {
                self.wmin = vol.p_low;
                self.wmax = vol.p_high.max(vol.p_low + 1e-30);
                logger::log(format!(
                    "Colorscale double-click, auto contrast: display range {:.6} … {:.6}",
                    self.wmin, self.wmax
                ));
            }
            None => {}
        }
        if released {
            logger::log(format!(
                "Colorscale drag: display range {:.6} … {:.6}",
                self.wmin, self.wmax
            ));
        }
    }

    // ----- 3-D tab ----------------------------------------------------------

    fn ui_3d(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        self.ui_3d_rect(ui, rect, true);
    }

    /// The interactive 3-D view in `rect`: the whole 3-D tab, or the
    /// locator of the Slices tab (`hints` off: no line of mouse hints).
    fn ui_3d_rect(&mut self, ui: &mut egui::Ui, rect: egui::Rect, hints: bool) {
        let Some(vol) = self.volume.clone() else { return };

        if rect.width() < 10.0 || rect.height() < 10.0 {
            return;
        }
        let response = ui.allocate_rect(rect, Sense::click_and_drag());

        // Interaction: left-drag rotates, right-/shift-drag pans,
        // scroll or pinch zooms, double-click resets.
        let shift = ui.input(|i| i.modifiers.shift);
        let drag = response.drag_delta();
        if response.dragged_by(egui::PointerButton::Primary) && !shift {
            let k = 0.008;
            let q = render3d::mat3_mul(&render3d::rot_y(drag.x * k), &render3d::rot_x(drag.y * k));
            self.rot = render3d::mat3_mul(&q, &self.rot);
        } else if response.dragged_by(egui::PointerButton::Secondary)
            || (response.dragged_by(egui::PointerButton::Primary) && shift)
        {
            let s = 2.0 / (rect.height() * self.zoom);
            self.pan[0] -= drag.x * s;
            self.pan[1] += drag.y * s;
        }
        if response.double_clicked() {
            self.reset_view();
        }
        if response.hovered() {
            let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            self.zoom = (self.zoom * (scroll * 0.002).exp() * pinch).clamp(0.05, 200.0);
            // The scroll zooms: it must not also scroll the Slices tab.
            ui.input_mut(|i| i.smooth_scroll_delta = egui::Vec2::ZERO);
        }

        // Push the parameters for the paint callback.
        let (nx, ny, nz) = (vol.nx() as f32, vol.ny() as f32, vol.nz() as f32);
        let m = nx.max(ny).max(nz);
        let half = [0.5 * nx / m, 0.5 * ny / m, 0.5 * nz / m];
        // The slice planes, at the center of their voxel; box +y is image
        // row 0 upwards. Only next to the slices: the 3-D tab shows the
        // volume alone.
        let planes = (self.show_planes && !hints).then(|| {
            let f = |view: usize, n: f32| 2.0 * (self.slice_ix[view] as f32 + 0.5) / n - 1.0;
            [half[0] * f(2, nx), -half[1] * f(1, ny), half[2] * f(0, nz)]
        });
        {
            let mut r = self.renderer.lock().unwrap();
            r.params = render3d::RenderParams {
                rot_view_to_volume: render3d::mat3_transpose(&self.rot),
                zoom: self.zoom,
                pan: self.pan,
                aspect: rect.width() / rect.height(),
                half,
                wmin: self.wmin,
                wmax: self.wmax,
                mode: self.mode,
                steps: self.steps,
                density: self.density,
                clip_min: self.clip_min,
                clip_max: self.clip_max,
                segment: self.segment.selection().map(|s| (s.lo, s.hi)),
                planes,
                px: 2.0 / (rect.height() * self.zoom),
                ..Default::default()
            };
        }

        let shared = Arc::clone(&self.renderer);
        let callback = egui_glow_callback(rect, shared);
        ui.painter().add(callback);

        self.draw_overlays(ui, rect, hints);
    }

    fn draw_overlays(&self, ui: &egui::Ui, rect: egui::Rect, hints: bool) {
        let painter = ui.painter_at(rect);

        if let Some(err) = &self.renderer.lock().unwrap().error {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                format!("3-D rendering unavailable:\n{err}"),
                egui::FontId::proportional(15.0),
                Color32::LIGHT_RED,
            );
            return;
        }
        if self.ds_job.is_some() && self.tex_dims.is_none() {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Preparing 3-D texture…",
                egui::FontId::proportional(16.0),
                Color32::GRAY,
            );
        }

        // Orientation axes, bottom-left. Box +y is image-up, so the image
        // "Y" (row) axis points along box -y.
        let origin = rect.left_bottom() + egui::vec2(46.0, -46.0);
        let axes: [([f32; 3], Color32, &str); 3] = [
            ([1.0, 0.0, 0.0], Color32::from_rgb(230, 80, 80), "X"),
            ([0.0, -1.0, 0.0], Color32::from_rgb(90, 200, 90), "Y"),
            ([0.0, 0.0, 1.0], Color32::from_rgb(90, 140, 240), "Z"),
        ];
        for (axis, color, label) in axes {
            let v = render3d::mat3_apply(&self.rot, axis);
            let dir = egui::vec2(v[0], -v[1]) * 30.0;
            painter.arrow(origin, dir, Stroke::new(2.0, color));
            painter.text(
                origin + dir + dir.normalized() * 8.0,
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::monospace(12.0),
                color,
            );
        }

        if !hints {
            return;
        }
        painter.text(
            rect.left_top() + egui::vec2(8.0, 6.0),
            egui::Align2::LEFT_TOP,
            "drag: rotate  •  right/shift-drag: pan  •  scroll: zoom  •  double-click: reset",
            egui::FontId::proportional(12.0),
            Color32::from_gray(140),
        );
    }

    // ----- slices tab -------------------------------------------------------

    fn ui_slices(&mut self, ui: &mut egui::Ui) {
        let Some(vol) = self.volume.clone() else { return };
        // The slice images adapt to the window, but the sliders, the readout
        // lines and the images' minimum height can outgrow a short window
        // (small displays, the large-text mode). The panel height is measured
        // before entering the scroll area — inside it the available height is
        // unbounded — and the minimum image height below is what makes the
        // scroll bar appear.
        ui.horizontal(|ui| {
            if ui
                .checkbox(&mut self.show_locator, "3-D view")
                .on_hover_text("Keep the 3-D view next to the slices, to see where they are in the volume")
                .changed()
            {
                logger::log(format!("Slices tab, 3-D view: {}", if self.show_locator { "shown" } else { "hidden" }));
            }
            self.planes_checkbox(ui);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| orientation_helper(ui));
        });
        let panel_h = ui.available_height();
        egui::ScrollArea::vertical()
            .id_salt("slices_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| self.ui_slices_content(ui, &vol, panel_h));
    }

    fn ui_slices_content(&mut self, ui: &mut egui::Ui, vol: &Arc<Volume>, panel_h: f32) {
        let lut = self.cmap.lut();
        // The segment is part of the slice images: rebuild them with it.
        let seg = self.segment.selection();
        if seg != self.slice_seg {
            self.slice_seg = seg;
            self.slice_key = [None; 3];
        }

        if !self.show_locator {
            ui.columns(3, |cols| {
                for (view, ui) in cols.iter_mut().enumerate() {
                    self.ui_slice_view(ui, vol, view, panel_h, &lut, seg);
                }
            });
            return;
        }

        // Two rows of two: the three slices and the 3-D view.
        let sp = ui.spacing().item_spacing;
        let cell = egui::vec2(
            ((ui.available_width() - sp.x) / 2.0).max(80.0),
            ((panel_h - sp.y) / 2.0).max(220.0),
        );
        for row in 0..2 {
            ui.horizontal(|ui| {
                for col in 0..2 {
                    let view = row * 2 + col;
                    ui.allocate_ui_with_layout(cell, egui::Layout::top_down(egui::Align::Center), |ui| {
                        ui.set_min_size(cell);
                        if view < 3 {
                            self.ui_slice_view(ui, vol, view, cell.y, &lut, seg);
                        } else {
                            ui.vertical_centered(|ui| {
                                ui.strong("3-D volume");
                            });
                            let rect = ui.available_rect_before_wrap();
                            self.ui_3d_rect(ui, rect, false);
                        }
                    });
                }
            });
        }
    }

    /// One slice view — title, slider, image, readout — in a column
    /// `avail_h` high.
    fn ui_slice_view(
        &mut self,
        ui: &mut egui::Ui,
        vol: &Arc<Volume>,
        view: usize,
        avail_h: f32,
        lut: &[[u8; 3]; 256],
        seg: Option<segment::Selection>,
    ) {
        let n_per_view = [vol.nz(), vol.ny(), vol.nx()];
        ui.vertical_centered(|ui| {
            let title = RichText::new(SLICE_NAMES[view]).strong();
            ui.label(if self.show_planes { title.color(PLANE_COLORS[view]) } else { title });
        });

        let n = n_per_view[view].max(1);
        self.slice_ix[view] = self.slice_ix[view].min(n - 1);
        ui.add(
            egui::Slider::new(&mut self.slice_ix[view], 0..=n - 1)
                .text(format!("/ {}", n - 1)),
        );

        // Rebuild the texture if the slice, window or colormap changed.
        let key = (
            self.slice_ix[view],
            self.wmin.to_bits(),
            self.wmax.to_bits(),
            self.cmap as u8,
        );
        if self.slice_key[view] != Some(key) {
            let image = slice_color_image(vol, view, self.slice_ix[view], lut, self.wmin, self.wmax, seg);
            self.slice_tex[view] = Some(ui.ctx().load_texture(
                format!("slice_{view}"),
                image,
                TextureOptions::NEAREST,
            ));
            self.slice_key[view] = Some(key);
        }

        if let Some(tex) = &self.slice_tex[view] {
            let img_size = tex.size_vec2();
            // 30.0 keeps room for the readout line under the image.
            let avail = egui::vec2(
                ui.available_width(),
                (avail_h - (ui.cursor().top() - ui.max_rect().top()) - ui.spacing().item_spacing.y - 30.0)
                    .max(120.0),
            );
            let scale = (avail.x / img_size.x)
                .min(avail.y / img_size.y)
                .clamp(0.001, 20.0);
            let size = img_size * scale;
            let resp = ui
                .add(egui::Image::new(tex).fit_to_exact_size(size).sense(Sense::hover()));

            if self.show_planes {
                // The frame of this slice and the lines of the other
                // two, each in the color of its plane in the 3-D view.
                let painter = ui.painter_at(resp.rect);
                let r = resp.rect;
                let (v, h) = match view {
                    0 => (2, 1),
                    1 => (2, 0),
                    _ => (1, 0),
                };
                let frac = |o: usize| (self.slice_ix[o] as f32 + 0.5) / n_per_view[o].max(1) as f32;
                painter.vline(
                    r.left() + frac(v) * r.width(),
                    r.y_range(),
                    Stroke::new(1.0, PLANE_COLORS[v].gamma_multiply(0.85)),
                );
                painter.hline(
                    r.x_range(),
                    r.top() + frac(h) * r.height(),
                    Stroke::new(1.0, PLANE_COLORS[h].gamma_multiply(0.85)),
                );
                painter.rect_stroke(r, 0.0, Stroke::new(1.5, PLANE_COLORS[view]), egui::StrokeKind::Inside);
            }

            self.slice_readout[view] = "—".to_owned();
            if let Some(pos) = resp.hover_pos() {
                let rel = pos - resp.rect.min;
                let px = ((rel.x / resp.rect.width()) * img_size.x)
                    .clamp(0.0, img_size.x - 1.0) as usize;
                let py = ((rel.y / resp.rect.height()) * img_size.y)
                    .clamp(0.0, img_size.y - 1.0) as usize;
                let idx = self.slice_ix[view];
                let (x, y, z) = match view {
                    0 => (px, py, idx),
                    1 => (px, idx, py),
                    _ => (idx, px, py),
                };
                let v = vol.data[[z, y, x]];
                self.slice_readout[view] = match &self.hyper {
                    Some(set) => format!(
                        "x={x}  y={y}  z={z}   value={v:.6}   ({})",
                        set.range_label(self.tof_bin, self.tof_width)
                    ),
                    None => format!("x={x}  y={y}  z={z}   value={v:.6}"),
                };
            }
            ui.monospace(&self.slice_readout[view]);
        }
    }

    // ----- top-level frames -------------------------------------------------

    fn ui_loading(&self, ui: &mut egui::Ui) {
        let Some(job) = &self.loading else { return };
        ui.vertical_centered(|ui| {
            ui.add_space(ui.available_height() * 0.35);
            if job.total > 0 && job.done >= job.total {
                ui.heading("Building volume & statistics…");
                ui.add_space(10.0);
                ui.spinner();
            } else if job.hyper {
                ui.heading("Loading the component volumes of the rehydrated file…");
                ui.add_space(10.0);
                let frac = if job.total > 0 {
                    job.done as f32 / job.total as f32
                } else {
                    0.0
                };
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_width(420.0)
                        .show_percentage(),
                );
                ui.label(format!("{} / {} components", job.done, job.total));
            } else {
                ui.heading("Loading reconstructed slices…");
                ui.add_space(10.0);
                let frac = if job.total > 0 {
                    job.done as f32 / job.total as f32
                } else {
                    0.0
                };
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_width(420.0)
                        .show_percentage(),
                );
                ui.label(format!("{} / {} images", job.done, job.total));
            }
        });
    }

    fn ui_welcome(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.vertical_centered(|ui| {
            ui.add_space(ui.available_height() * 0.35);
            ui.heading("VENUS 3-D Volume Viewer");
            ui.add_space(6.0);
            ui.label("Visualize a reconstructed CT volume from a folder of TIFF slices,");
            ui.label("from a single multi-page TIFF file, or a 4-D hyperspectral CT");
            ui.label("(a rehydrated .h5 file written by NeCTAR: one volume per TOF bin)");
            ui.label(RichText::new("(e.g. the output folder of rust_ct_reconstruction)").weak());
            ui.add_space(16.0);
            if ui
                .button(RichText::new("  📂 Browse for a folder…  ").size(16.0))
                .clicked()
            {
                self.browse(ctx);
            }
            ui.add_space(8.0);
            if ui
                .button(RichText::new("  🗄 Browse for a TIFF file…  ").size(16.0))
                .clicked()
            {
                self.browse_file(ctx);
            }
            ui.add_space(8.0);
            if ui
                .button(RichText::new("  🧊 Browse for a rehydrated file…  ").size(16.0))
                .clicked()
            {
                self.browse_hyper(ctx);
            }
            ui.add_space(16.0);
            ui.label(
                RichText::new(
                    "…or drag & drop a folder, a TIFF file or a rehydrated .h5 file anywhere in \
                     this window",
                )
                .weak(),
            );
        });
    }
}

fn egui_glow_callback(
    rect: egui::Rect,
    shared: Arc<Mutex<RendererState>>,
) -> egui::PaintCallback {
    let cb = eframe::egui_glow::CallbackFn::new(move |_info, painter| {
        render3d::paint(painter.gl(), &shared);
    });
    egui::PaintCallback {
        rect,
        callback: Arc::new(cb),
    }
}

/// The color of the voxels a segmentation hides in the slices: the
/// background of the 3-D view.
const HIDDEN: [u8; 3] = [20, 20, 23];

/// Extract one orthogonal slice and colorize it with the LUT.
/// A small cube with the three slice planes through its center, each in the
/// color of its view, to tell axial (Z), coronal (Y) and sagittal (X) apart.
fn orientation_helper(ui: &mut egui::Ui) {
    let size = egui::vec2(120.0, 84.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    resp.on_hover_text(
        "Axial: the plane of fixed Z (looking along the rotation axis)\n\
         Coronal: the plane of fixed Y\n\
         Sagittal: the plane of fixed X",
    );
    let painter = ui.painter_at(rect);
    let s = 44.0;
    let c = rect.center();
    // Isometric projection of (x, y, z) in -0.5..0.5: X to the lower right, Y to the lower left, Z up.
    let p = |x: f32, y: f32, z: f32| c + egui::vec2((x - y) * 0.866 * s, (x + y) * 0.5 * s - z * s * 0.95);
    let edge = ui.visuals().weak_text_color().gamma_multiply(0.6);
    let h = 0.5;
    let corner = |i: usize| p(if i & 1 == 0 { -h } else { h }, if i & 2 == 0 { -h } else { h }, if i & 4 == 0 { -h } else { h });
    for i in 0..8usize {
        for bit in [1usize, 2, 4] {
            if i & bit == 0 {
                painter.line_segment([corner(i), corner(i | bit)], Stroke::new(1.0, edge));
            }
        }
    }
    // Axial (Z), coronal (Y), sagittal (X): the plane through the center.
    let quads = [
        [p(-h, -h, 0.0), p(h, -h, 0.0), p(h, h, 0.0), p(-h, h, 0.0)],
        [p(-h, 0.0, -h), p(h, 0.0, -h), p(h, 0.0, h), p(-h, 0.0, h)],
        [p(0.0, -h, -h), p(0.0, h, -h), p(0.0, h, h), p(0.0, -h, h)],
    ];
    for (v, q) in quads.iter().enumerate() {
        painter.add(egui::Shape::convex_polygon(q.to_vec(), PLANE_COLORS[v].gamma_multiply(0.35), Stroke::new(1.5, PLANE_COLORS[v])));
    }
    let font = egui::FontId::proportional(11.0);
    painter.text(rect.left_top() + egui::vec2(2.0, 0.0), egui::Align2::LEFT_TOP, "Axial", font.clone(), PLANE_COLORS[0]);
    painter.text(rect.left_top() + egui::vec2(2.0, 13.0), egui::Align2::LEFT_TOP, "Coronal", font.clone(), PLANE_COLORS[1]);
    painter.text(rect.left_top() + egui::vec2(2.0, 26.0), egui::Align2::LEFT_TOP, "Sagittal", font, PLANE_COLORS[2]);
}

/// view 0: axial (w=nx, h=ny), 1: coronal (w=nx, h=nz), 2: sagittal (w=ny, h=nz).
fn slice_color_image(
    vol: &Volume,
    view: usize,
    idx: usize,
    lut: &[[u8; 3]; 256],
    wmin: f32,
    wmax: f32,
    seg: Option<segment::Selection>,
) -> egui::ColorImage {
    let (nz, ny, nx) = vol.data.dim();
    let (w, h) = match view {
        0 => (nx, ny),
        1 => (nx, nz),
        _ => (ny, nz),
    };
    let scale = 255.0 / (wmax - wmin).max(1e-30);
    let mut rgb = vec![0u8; w * h * 3];
    let src = vol.data.as_slice().expect("volume is standard layout");

    let mut put = |i: usize, v: f32| {
        let bin = if v.is_finite() {
            ((v - wmin) * scale).clamp(0.0, 255.0) as usize
        } else {
            0
        };
        // A segment: the voxels outside its range are hidden (the
        // background of the 3-D view); the others keep the colorscale.
        let color = match seg {
            Some(s) if !(v >= s.lo && v <= s.hi) => HIDDEN,
            _ => lut[bin],
        };
        rgb[i * 3..i * 3 + 3].copy_from_slice(&color);
    };

    match view {
        0 => {
            let base = idx.min(nz - 1) * ny * nx;
            for (i, v) in src[base..base + ny * nx].iter().enumerate() {
                put(i, *v);
            }
        }
        1 => {
            let y = idx.min(ny - 1);
            for z in 0..nz {
                let base = (z * ny + y) * nx;
                for x in 0..nx {
                    put(z * nx + x, src[base + x]);
                }
            }
        }
        _ => {
            let x = idx.min(nx - 1);
            for z in 0..nz {
                for y in 0..ny {
                    put(z * ny + y, src[(z * ny + y) * nx + x]);
                }
            }
        }
    }

    egui::ColorImage::from_rgb([w, h], &rgb)
}

impl eframe::App for ViewerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_load(&ctx);
        self.poll_tof_volume(&ctx);
        self.poll_downsample();
        self.handle_drag_and_drop(&ctx);
        self.follow_segment_colorscale();

        egui::Panel::top("top").show(ui, |ui| {
            ui.horizontal(|ui| {
                if self.logo.is_none() {
                    self.logo = image::load_from_memory(include_bytes!("../assets/imaging_logo.png")).ok().map(|img| {
                        let rgba = img.to_rgba8();
                        let size = [rgba.width() as usize, rgba.height() as usize];
                        ui.ctx().load_texture("imaging_logo", egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw()), TextureOptions::LINEAR)
                    });
                }
                if let Some(logo) = &self.logo {
                    ui.add(egui::Image::new(logo).fit_to_exact_size(egui::vec2(28.0, 28.0)));
                }
                ui.heading("VENUS 3-D Volume Viewer");
                if self.volume.is_some() {
                    ui.separator();
                    let before = self.tab;
                    ui.selectable_value(&mut self.tab, Tab::View3D, "3-D volume");
                    ui.selectable_value(&mut self.tab, Tab::Slices, "Slices");
                    if before != self.tab {
                        logger::log(match self.tab {
                            Tab::View3D => "Tab: 3-D volume",
                            Tab::Slices => "Tab: Slices",
                        });
                    }
                    ui.separator();
                    if ui
                        .selectable_label(self.segment.open, "✂ Segmentation")
                        .on_hover_text("Segment the volume by a range of values, selected on its histogram: only the voxels in the range are shown, in the slices and in the 3-D view (same colorscale), and they can be saved as a mask")
                        .clicked()
                    {
                        self.segment.open = !self.segment.open;
                        logger::log(if self.segment.open { "Segmentation panel opened" } else { "Segmentation panel closed" });
                    }
                }
                ui.separator();
                crate::theme::toggle_button(ui);
                crate::zoom::toggle_button(ui);
            });
        });

        egui::Panel::bottom("status").show(ui, |ui| {
            ui.label(RichText::new(&self.status).small());
        });

        if self.volume.is_some() && self.loading.is_none() {
            egui::Panel::left("controls")
                .resizable(false)
                .default_size(240.0)
                .show(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.ui_controls(ui, &ctx);
                    });
                });
        }

        if self.volume.is_some() && self.loading.is_none() {
            egui::Panel::right("colorscale")
                .resizable(false)
                // 16.0: the panel's inner margins.
                .exact_size(colorbar::BAR_W + colorbar::TEXT_W + 16.0)
                .show(ui, |ui| self.ui_colorbar(ui));
        }

        if self.segment.open
            && self.loading.is_none()
            && let Some(vol) = self.volume.clone()
        {
            let start_dir = self.browser_start_dir();
            egui::Panel::bottom("segmentation")
                .resizable(false)
                .exact_size(segment::PANEL_H)
                .show(ui, |ui| self.segment.ui(ui, &vol, &start_dir));
        }

        egui::CentralPanel::default().show(ui, |ui| {
            if self.loading.is_some() {
                self.ui_loading(ui);
            } else if self.volume.is_none() && self.tof_job.is_some() {
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.35);
                    ui.heading("Computing the volume of the TOF bin…");
                    ui.add_space(10.0);
                    ui.spinner();
                });
            } else if self.volume.is_none() {
                self.ui_welcome(ui, &ctx);
            } else {
                match self.tab {
                    Tab::View3D => self.ui_3d(ui),
                    Tab::Slices => self.ui_slices(ui),
                }
            }
        });
    }

    fn on_exit(&mut self, gl: Option<&eframe::glow::Context>) {
        if let Some(gl) = gl {
            render3d::destroy(gl, &self.renderer);
        }
    }
}
