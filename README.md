# 3-D Volume Viewer

Interactive viewer for reconstructed CT volumes: point it at a folder of TIFF
slices (e.g. the output folder written by `rust_ct_reconstruction`,
`image_0000.tiff`, `image_0001.tiff`, …) or at a single multi-page TIFF file
(one Z-slice per page) and explore the volume as orthogonal slices or as a
GPU-rendered 3-D volume. It also opens a 4-D hyperspectral CT — a rehydrated
`.h5` file written by NeCTAR's rehydration, one CT volume per TOF bin — with
a TOF slider that picks the volume shown.

## Usage

```bash
# With the reconstruction output folder as argument…
./launch_3d_visualization.sh /SNS/VENUS/IPTS-XXXXX/shared/.../reconstructed

# …or a single multi-page TIFF file…
./launch_3d_visualization.sh /SNS/VENUS/IPTS-XXXXX/shared/.../stack.tiff

# …or a rehydrated hyperspectral file (4-D: one volume per TOF bin)…
./launch_3d_visualization.sh /SNS/VENUS/IPTS-XXXXX/shared/.../<data set>_rehydrated.h5

# …or without: browse — or drag & drop a folder / TIFF / .h5 file onto the window.
./launch_3d_visualization.sh
```

The launch script rebuilds the binary automatically when the sources changed
(requires `cargo` on first build). A graphical session (e.g. ThinLinc) is
needed.

## What it does

- Loads every `.tif`/`.tiff` directly inside a folder, in sorted filename
  order along Z (files are decoded in parallel; any grayscale bit depth is
  accepted and converted to f32) — or all pages of a single multi-page TIFF
  file, in page order. NaN/Inf voxels from the reconstruction are handled
  gracefully. Inputs can also be drag & dropped onto the window.
- **3-D volume tab** — orthographic raycasting of the volume on the GPU:
  - modes: maximum-intensity projection (MIP), alpha compositing, X-ray (mean)
  - drag to rotate, right-drag / shift-drag to pan, scroll to zoom,
    double-click to reset the view
  - clip box (min/max per axis) to cut into the volume
  - the volume is mean-pooled down to a configurable 3-D texture size
    (default ≤ 256³) so arbitrarily large volumes render smoothly
- **Slices tab** — full-resolution axial (Z), coronal (Y) and sagittal (X)
  slices with a slider each and a cursor value readout. The 3-D view stays
  next to them (fourth quadrant, same camera and mouse controls; the
  "3-D view" checkbox goes back to three slices side by side).
- **Slice planes** — where the three slices are in the volume: a translucent
  plane per slice in the 3-D view of the Slices tab (axial Z blue, coronal Y green, sagittal
  X red — the colors of the axes), the same color on the title and frame of
  each slice, and in each slice the lines of the other two. "Show slice
  planes" (top of the Slices tab) turns them all off. The 3-D volume tab
  shows the volume alone.
- **Rehydrated hyperspectral files** (`.h5`, NeCTAR's rehydration): the
  file holds the reconstructed volume of every subspace component of the
  dehydration (`component_volumes`, (components, z, y, x)) and the basis
  spectra (`subspace_basis`, (components, TOF bins)); the attenuation
  volume of a TOF bin is Σ components × basis, computed on the fly — a
  handful of volumes in memory, never the full 4-D array. The side panel
  gets a **TOF** block: a bin slider (the TOF in ms when the file has the
  axis), **bins averaged** (the mean over several bins, less noisy) and
  ◀ ▶ steps; the display range, the slice positions and the camera are
  kept from one bin to the next, so the bins compare. The slice readout
  names the bin shown. The detector combobox does not apply (the volumes
  are shown as reconstructed).
- Shared display settings: colormap (Gray, Viridis, Inferno, …, Jet) and
  min/max display range with auto-contrast (0.5–99.5 percentiles).
- Colorscale right of the views (3-D and slices), which also edits the
  display range, as in the Neutron Image Viewer: drag its top end to set
  the maximum, its bottom end the minimum, its middle to shift both; the
  wheel widens or narrows the range; a double-click is auto-contrast.

## Segmentation

**✂ Segmentation** (top bar) opens a panel under the views with the
histogram of the whole volume (512 bins, every voxel, log counts by
default). The segment is a range of values, selected on the histogram with
the mouse:

- drag over the histogram to select a range. Once there is one it is
  resized, not started again: drag an end (each has a handle) — or anywhere
  outside the range, the nearest end comes along —, drag its middle to move
  it as a whole, turn the wheel to widen or narrow it around its center.
  A double-click clears it, to select a new one. The two ends can also be
  typed (or dragged) in the **from** / **to** boxes under the histogram;
- only the voxels in the range are shown, with the colorscale of the
  display: the others are hidden — the background color in the three slice
  views, nothing in the 3-D view (transparent in every rendering mode);
- **full colorscale over the range** makes the range selected the display
  range: its low end is the bottom of the colorscale and its high end the
  top, so the whole colorscale is spent on the segment (the min / max
  sliders and the colorscale follow the range while it is resized).
  Unticked — or the panel closed — the display range is back to what it
  was;
- the panel says how many voxels are in the range and what part of the
  volume that is (from the histogram);
- **💾 Save the mask…** asks for a folder and creates
  `<volume>_segmentation_mask` in it (`_2`, `_3`… when it exists: nothing is
  written over): one 8-bit TIFF per slice, `mask_0000.tiff`…, 255 in the
  segment and 0 outside, and `segmentation.txt` with the source, the range,
  the size and the exact number of voxels. The slices of the mask are as
  shown in the viewer (oriented as on load).

Closing the panel shows the whole volume again; the range is kept, also from one
volume to the next (another TOF bin of a rehydrated file).

## Memory note

The full-resolution volume is held in RAM as f32 (e.g. a 2048×2048×1500
reconstruction is ~25 GB); peak usage during loading is about one volume plus
a small chunk of decoded slices. Run it on an analysis node for large volumes.

## Log

Every session appends to `/SNS/VENUS/shared/log/3d_visualization_<user>.log`
(same directory, naming and line format as the other VENUS tools, so the
**log browser** shows it): the command line, every folder / TIFF file loaded
(with its shape, detector and orientation), the display and rendering options
changed, every load error shown in the status bar (`ERROR` lines) and any
crash (`PANIC`). If the file cannot be opened the application still runs,
with a warning on stderr.

## Development

```bash
cargo test           # unit tests (loader, downsampling, statistics, segmentation)
cargo build --release
```
