// Adapted from FerrisMind/candle-video ebe43c414d2519535357113cad22d15fba0ce900.
// Copyright FerrisMind. Apache-2.0; see reference/LICENSE.
// Direction-specific weight ownership for the verified LTX 0.9.8 checkpoint.
// Convolutions use upstream modules. Tiling order and blending follow the pinned backend.
use candle_core::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::VarBuilder;
use candle_video::models::ltx_video::vae::{
    AutoencoderKLLtxVideoConfig, DiagonalGaussianDistribution, DownsampleType, LtxVideoDecoder3d,
    LtxVideoEncoder3d,
};
use std::collections::HashMap;

#[derive(Clone, Copy)]
enum TilePhase {
    Decode,
    Assemble,
}

#[derive(Default)]
struct TileTiming {
    #[cfg(feature = "cuda")]
    cuda: Option<CudaTileTiming>,
}

#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::{CudaEvent, CudaStream, sys::CUevent_flags};

#[cfg(feature = "cuda")]
struct CudaTileTiming {
    stream: std::sync::Arc<CudaStream>,
    intervals: Vec<(TilePhase, CudaEvent, CudaEvent)>,
}

impl TileTiming {
    fn new(_input: &Tensor, _enabled: bool) -> Self {
        Self {
            #[cfg(feature = "cuda")]
            cuda: _input.device().as_cuda_device().ok().and_then(|device| {
                _enabled.then(|| CudaTileTiming {
                    stream: device.cuda_stream(),
                    intervals: Vec::new(),
                })
            }),
        }
    }

    fn measure<T>(&mut self, _phase: TilePhase, run: impl FnOnce() -> Result<T>) -> Result<T> {
        #[cfg(feature = "cuda")]
        if let Some(timing) = &mut self.cuda {
            let flags = Some(CUevent_flags::CU_EVENT_DEFAULT);
            let start = timing
                .stream
                .record_event(flags)
                .map_err(candle_core::Error::wrap)?;
            let tensor = run()?;
            let end = timing
                .stream
                .record_event(flags)
                .map_err(candle_core::Error::wrap)?;
            timing.intervals.push((_phase, start, end));
            return Ok(tensor);
        }
        run()
    }

    fn report(self, _stream_tiles: bool) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(timing) = self.cuda {
            timing
                .stream
                .synchronize()
                .map_err(candle_core::Error::wrap)?;
            let mut decode = 0.;
            let mut assemble = 0.;
            let mut tiles = 0;
            for (phase, start, end) in timing.intervals {
                let ms = f64::from(start.elapsed_ms(&end).map_err(candle_core::Error::wrap)?);
                match phase {
                    TilePhase::Decode => {
                        decode += ms;
                        tiles += 1;
                    }
                    TilePhase::Assemble => assemble += ms,
                }
            }
            println!(
                "profile_vae_tiles stream_tiles={_stream_tiles} tiles={tiles} decode_gpu_timeline_ms={decode:.3} assemble_gpu_timeline_ms={assemble:.3}"
            );
        }
        Ok(())
    }
}

pub struct Half<M> {
    net: M,
    pub mean: Tensor,
    pub std: Tensor,
    spatial_compression_ratio: usize,
    temporal_compression_ratio: usize,
    tile_sample_min_height: usize,
    tile_sample_min_width: usize,
    tile_sample_min_num_frames: usize,
    tile_sample_stride_height: usize,
    tile_sample_stride_width: usize,
    tile_sample_stride_num_frames: usize,
    deterministic_decoder: bool,
}

#[derive(Default)]
struct SpatialReuse {
    tiles: CachedTiles,
    budget_bytes: usize,
    computed: usize,
    reused: usize,
}

#[derive(Default)]
pub(crate) struct CachedTiles {
    tiles: HashMap<(usize, usize), CachedTile>,
    bytes: usize,
}

struct CachedTile {
    input: Vec<u32>,
    decoded: Tensor,
    bytes: usize,
}

fn spatial_geometry(small_tiles: bool) -> (usize, usize) {
    if small_tiles { (256, 192) } else { (512, 384) }
}

impl CachedTiles {
    pub(crate) fn import(
        mut data: HashMap<String, Tensor>,
        [b, c, t, h, w]: [usize; 5],
    ) -> Result<Self> {
        let (size, stride) = spatial_geometry(matches!(t, 7 | 10));
        let (size, stride) = (size / 32, stride / 32);
        let mut result = Self::default();
        for row in 0..h.div_ceil(stride) {
            for col in 0..w.div_ceil(stride) {
                let input = data.remove(&format!("{row}.{col}.input"));
                let decoded = data.remove(&format!("{row}.{col}.decoded"));
                match (input, decoded) {
                    (Some(input), Some(decoded)) => {
                        let th = size.min(h - row * stride);
                        let tw = size.min(w - col * stride);
                        let expected = b * c * t * th * tw;
                        if input.dims() != [expected]
                            || input.dtype() != DType::U32
                            || decoded.dims() != [b, 3, (t - 1) * 8 + 1, th * 32, tw * 32]
                            || decoded.dtype() != DType::BF16
                        {
                            candle_core::bail!("invalid persisted VAE tile");
                        }
                        let bytes =
                            expected * size_of::<u32>() + decoded.elem_count() * size_of::<u16>();
                        result.bytes += bytes;
                        result.tiles.insert(
                            (row, col),
                            CachedTile {
                                input: input.to_vec1()?,
                                decoded,
                                bytes,
                            },
                        );
                    }
                    (None, None) => (),
                    _ => candle_core::bail!("incomplete persisted VAE tile"),
                }
            }
        }
        if !data.is_empty() {
            candle_core::bail!("unexpected tensor in persisted VAE tiles");
        }
        Ok(result)
    }
}

impl SpatialReuse {
    fn decode(
        &mut self,
        position: (usize, usize),
        input: &Tensor,
        run: impl FnOnce() -> Result<Tensor>,
    ) -> Result<Tensor> {
        let bits: Vec<_> = input
            .contiguous()?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect();
        if let Some(entry) = self
            .tiles
            .tiles
            .get(&position)
            .filter(|entry| entry.input == bits)
        {
            self.reused += 1;
            return entry.decoded.to_device(input.device());
        }
        self.computed += 1;
        let decoded = run()?;
        if let Some(stale) = self.tiles.tiles.remove(&position) {
            self.tiles.bytes -= stale.bytes;
        }
        let bytes =
            bits.len() * size_of::<u32>() + decoded.elem_count() * decoded.dtype().size_in_bytes();
        if bytes <= self.budget_bytes - self.tiles.bytes {
            self.tiles.tiles.insert(
                position,
                CachedTile {
                    input: bits,
                    decoded: decoded.contiguous()?.to_device(&Device::Cpu)?,
                    bytes,
                },
            );
            self.tiles.bytes += bytes;
        }
        Ok(decoded)
    }
}

pub(crate) struct SpatialSession<'a> {
    decoder: &'a Half<LtxVideoDecoder3d>,
    time: &'a Tensor,
    tiles: SpatialReuse,
    shape: Option<[usize; 5]>,
}

pub(crate) struct TileCounts {
    pub computed: usize,
    pub reused: usize,
    pub cache_bytes: usize,
}

impl SpatialSession<'_> {
    pub(crate) fn restore(&mut self, tiles: CachedTiles) -> Result<()> {
        if tiles.bytes > self.tiles.budget_bytes {
            candle_core::bail!("persisted VAE tiles exceed RAM budget");
        }
        self.tiles.tiles = tiles;
        Ok(())
    }

    pub(crate) fn export(&self) -> Result<HashMap<String, Tensor>> {
        let mut tensors = HashMap::new();
        for (&(row, col), entry) in &self.tiles.tiles.tiles {
            let input = Tensor::from_slice(&entry.input, entry.input.len(), &Device::Cpu)?;
            tensors.insert(format!("{row}.{col}.input"), input);
            tensors.insert(format!("{row}.{col}.decoded"), entry.decoded.clone());
        }
        Ok(tensors)
    }

    pub(crate) fn decode(
        &mut self,
        input: &Tensor,
        stream_tiles: bool,
    ) -> Result<(Tensor, TileCounts)> {
        let (b, c, t, h, w) = input.dims5()?;
        let shape = [b, c, t, h, w];
        if input.dtype() != DType::BF16 || !input.device().same_device(self.time.device()) {
            candle_core::bail!("expected prepared BF16 latents on the decoder device");
        }
        if self.shape.is_some_and(|old| old != shape) {
            candle_core::bail!("spatial revision must keep the latent shape");
        }
        let factor = self.decoder.spatial_compression_ratio;
        if h <= self.decoder.tile_sample_min_height / factor
            && w <= self.decoder.tile_sample_min_width / factor
        {
            candle_core::bail!("spatial revision requires a tiled frame");
        }
        self.shape = Some(shape);
        self.tiles.computed = 0;
        self.tiles.reused = 0;
        let decoded = self.decoder.tiled_decode(
            input,
            Some(self.time),
            false,
            stream_tiles,
            crate::telemetry::profiling(),
            Some(&mut self.tiles),
        )?;
        Ok((
            decoded,
            TileCounts {
                computed: self.tiles.computed,
                reused: self.tiles.reused,
                cache_bytes: self.tiles.tiles.bytes,
            },
        ))
    }
}

impl<M> Half<M> {
    fn new(
        net: M,
        c: &AutoencoderKLLtxVideoConfig,
        vb: VarBuilder,
        small_tiles: bool,
    ) -> Result<Self> {
        let (size, stride) = spatial_geometry(small_tiles);
        Ok(Self {
            net,
            mean: vb.get(c.latent_channels, "latents_mean")?,
            std: vb.get(c.latent_channels, "latents_std")?,
            spatial_compression_ratio: c.spatial_compression_ratio,
            temporal_compression_ratio: c.temporal_compression_ratio,
            tile_sample_min_height: size,
            tile_sample_min_width: size,
            tile_sample_stride_height: stride,
            tile_sample_stride_width: stride,
            tile_sample_min_num_frames: 16,
            tile_sample_stride_num_frames: 8,
            deterministic_decoder: c.decoder_inject_noise.iter().all(|&noise| !noise),
        })
    }
    fn blend_h(&self, a: &Tensor, b: &Tensor, blend_extent: usize) -> Result<Tensor> {
        // python: for x in range(blend): b[..., x] = a[..., -blend+x]*(1-x/blend) + b[..., x]*(x/blend) [file:1]
        let blend = blend_extent.min(a.dims5()?.4).min(b.dims5()?.4);
        if blend == 0 {
            return Ok(b.clone());
        }

        // w: (blend,) from 0..blend-1 divided by blend
        let w = Tensor::arange(0u32, blend as u32, b.device())?
            .to_dtype(DType::F32)?
            .affine(1.0 / (blend as f64), 0.0)?;
        let w = w.reshape((1, 1, 1, 1, blend))?.to_dtype(b.dtype())?;
        let one_minus = w.neg()?.affine(1.0, 1.0)?;

        // b_head: первые blend столбцов, b_tail: остаток
        let b_head = b.i((.., .., .., .., 0..blend))?;
        let b_tail = b.i((.., .., .., .., blend..))?;

        // a_tail: последние blend столбцов
        let aw = a.dims5()?.4;
        let a_tail = a.i((.., .., .., .., (aw - blend)..aw))?;

        // mixed = a_tail*(1-w) + b_head*w
        let mixed = a_tail
            .broadcast_mul(&one_minus)?
            .add(&b_head.broadcast_mul(&w)?)?;
        Tensor::cat(&[&mixed, &b_tail], 4)
    }

    fn blend_v(&self, a: &Tensor, b: &Tensor, blend_extent: usize) -> Result<Tensor> {
        // python: for y in range(blend): b[..., y, :] = a[..., -blend+y, :]*(1-y/blend) + b[..., y, :]*(y/blend) [file:1]
        let blend = blend_extent.min(a.dims5()?.3).min(b.dims5()?.3);
        if blend == 0 {
            return Ok(b.clone());
        }

        let w = Tensor::arange(0u32, blend as u32, b.device())?
            .to_dtype(DType::F32)?
            .affine(1.0 / (blend as f64), 0.0)?;
        let w = w.reshape((1, 1, 1, blend, 1))?.to_dtype(b.dtype())?;
        let one_minus = w.neg()?.affine(1.0, 1.0)?;

        let b_head = b.i((.., .., .., 0..blend, ..))?;
        let b_tail = b.i((.., .., .., blend.., ..))?;

        let ah = a.dims5()?.3;
        let a_tail = a.i((.., .., .., (ah - blend)..ah, ..))?;

        let mixed = a_tail
            .broadcast_mul(&one_minus)?
            .add(&b_head.broadcast_mul(&w)?)?;
        Tensor::cat(&[&mixed, &b_tail], 3)
    }

    fn blend_t(&self, a: &Tensor, b: &Tensor, blend_extent: usize) -> Result<Tensor> {
        // python: for x in range(blend): b[..., x, :, :] = a[..., -blend+x, :, :]*(1-x/blend) + b[..., x, :, :]*(x/blend) [file:1]
        let blend = blend_extent.min(a.dims5()?.2).min(b.dims5()?.2);
        if blend == 0 {
            return Ok(b.clone());
        }

        let w = Tensor::arange(0u32, blend as u32, b.device())?
            .to_dtype(DType::F32)?
            .affine(1.0 / (blend as f64), 0.0)?;
        let w = w.reshape((1, 1, blend, 1, 1))?.to_dtype(b.dtype())?;
        let one_minus = w.neg()?.affine(1.0, 1.0)?;

        let b_head = b.i((.., .., 0..blend, .., ..))?;
        let b_tail = b.i((.., .., blend.., .., ..))?;

        let at = a.dims5()?.2;
        let a_tail = a.i((.., .., (at - blend)..at, .., ..))?;

        let mixed = a_tail
            .broadcast_mul(&one_minus)?
            .add(&b_head.broadcast_mul(&w)?)?;
        Tensor::cat(&[&mixed, &b_tail], 2)
    }

    fn assemble_spatial(
        &self,
        [rows, columns]: [usize; 2],
        [sample_height, sample_width]: [usize; 2],
        timing: &mut TileTiming,
        mut get_tile: impl FnMut(usize, usize, &mut TileTiming) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let stride_h = self.tile_sample_stride_height;
        let stride_w = self.tile_sample_stride_width;
        let blend_h = self.tile_sample_min_height.saturating_sub(stride_h);
        let blend_w = self.tile_sample_min_width.saturating_sub(stride_w);
        let mut prev_row_blended = Vec::new();
        let mut result_rows = Vec::with_capacity(rows);
        for row in 0..rows {
            let mut result_row = Vec::with_capacity(columns);
            let mut curr_row_blended = Vec::with_capacity(columns);
            for col in 0..columns {
                let tile = get_tile(row, col, timing)?;
                let (tile, sliced) = timing.measure(TilePhase::Assemble, || {
                    let mut tile = tile;
                    if let Some(above) = prev_row_blended.get(col) {
                        tile = self.blend_v(above, &tile, blend_h)?;
                    }
                    if let Some(left) = curr_row_blended.last() {
                        tile = self.blend_h(left, &tile, blend_w)?;
                    }
                    let h = stride_h.min(tile.dim(3)?);
                    let w = stride_w.min(tile.dim(4)?);
                    let sliced = tile.i((.., .., .., 0..h, 0..w))?;
                    Ok((tile, sliced))
                })?;
                curr_row_blended.push(tile);
                result_row.push(sliced);
            }
            result_rows.push(timing.measure(TilePhase::Assemble, || Tensor::cat(&result_row, 4))?);
            prev_row_blended = curr_row_blended;
        }
        timing.measure(TilePhase::Assemble, || {
            Tensor::cat(&result_rows, 3)?.i((.., .., .., 0..sample_height, 0..sample_width))
        })
    }
}
impl Half<LtxVideoEncoder3d> {
    pub fn encoder(c: &AutoencoderKLLtxVideoConfig, vb: VarBuilder) -> Result<Self> {
        let down = c
            .downsample_types
            .iter()
            .map(|s| DownsampleType::parse(s))
            .collect::<Vec<_>>();
        let net = LtxVideoEncoder3d::new(
            c.in_channels,
            c.latent_channels,
            &c.block_out_channels,
            &c.spatiotemporal_scaling,
            &c.layers_per_block,
            &down,
            c.patch_size,
            c.patch_size_t,
            c.resnet_eps,
            c.is_causal,
            vb.pp("encoder"),
        )?;
        Self::new(net, c, vb, false)
    }
    pub fn posterior_mode(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, _, h, w) = x.dims5()?;
        let moments = if h > self.tile_sample_min_height || w > self.tile_sample_min_width {
            self.tiled_encode(x, false)?
        } else {
            self.net.forward(x, false)?
        };
        DiagonalGaussianDistribution::new(&moments)?.mode()
    }
    fn tiled_encode(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        // python tiled_encode: loops in sample-space, blends in latent-space [file:1]
        let (_b, _c, _t, height, width) = x.dims5()?;

        let latent_height = height / self.spatial_compression_ratio;
        let latent_width = width / self.spatial_compression_ratio;

        let tile_latent_min_h = self.tile_sample_min_height / self.spatial_compression_ratio;
        let tile_latent_min_w = self.tile_sample_min_width / self.spatial_compression_ratio;

        let tile_latent_stride_h = self.tile_sample_stride_height / self.spatial_compression_ratio;
        let tile_latent_stride_w = self.tile_sample_stride_width / self.spatial_compression_ratio;

        let blend_h = tile_latent_min_h.saturating_sub(tile_latent_stride_h);
        let blend_w = tile_latent_min_w.saturating_sub(tile_latent_stride_w);

        // rows[i][j] = encoder(tile)
        let mut rows: Vec<Vec<Tensor>> = Vec::new();
        for i in (0..height).step_by(self.tile_sample_stride_height) {
            let mut row: Vec<Tensor> = Vec::new();
            for j in (0..width).step_by(self.tile_sample_stride_width) {
                let h_end = (i + self.tile_sample_min_height).min(height);
                let w_end = (j + self.tile_sample_min_width).min(width);
                let tile = x.i((.., .., .., i..h_end, j..w_end))?;
                let enc = self.net.forward(&tile, train)?;

                row.push(enc);
            }
            rows.push(row);
        }

        let mut prev_row_blended: Vec<Tensor> = Vec::new();
        let mut result_rows: Vec<Tensor> = Vec::with_capacity(rows.len());
        for (ri, row) in rows.iter().enumerate() {
            let mut result_row: Vec<Tensor> = Vec::with_capacity(row.len());
            let mut curr_row_blended: Vec<Tensor> = Vec::with_capacity(row.len());
            for (cj, tile) in row.iter().enumerate() {
                let mut tile = tile.clone();

                if ri > 0 {
                    let above = &prev_row_blended[cj];
                    tile = self.blend_v(above, &tile, blend_h)?;
                }
                if cj > 0 {
                    let left = &curr_row_blended[cj - 1];
                    tile = self.blend_h(left, &tile, blend_w)?;
                }

                // Store fully blended tile for future neighbors
                curr_row_blended.push(tile.clone());

                // Keep only the non-overlapping part for concatenation
                let h_slice = tile_latent_stride_h.min(tile.dim(3)?);
                let w_slice = tile_latent_stride_w.min(tile.dim(4)?);
                let sliced_tile = tile.i((.., .., .., 0..h_slice, 0..w_slice))?;
                result_row.push(sliced_tile);
            }
            result_rows.push(Tensor::cat(&result_row, 4)?);
            prev_row_blended = curr_row_blended;
        }

        let enc = Tensor::cat(&result_rows, 3)?;
        enc.i((.., .., .., 0..latent_height, 0..latent_width))
    }
}
impl Half<LtxVideoDecoder3d> {
    pub fn decoder(
        c: &AutoencoderKLLtxVideoConfig,
        vb: VarBuilder,
        small_tiles: bool,
    ) -> Result<Self> {
        let net = LtxVideoDecoder3d::new(
            c.latent_channels,
            c.out_channels,
            &c.decoder_block_out_channels,
            &c.decoder_spatiotemporal_scaling,
            &c.decoder_layers_per_block,
            c.patch_size,
            c.patch_size_t,
            c.resnet_eps,
            c.decoder_causal,
            &c.decoder_inject_noise,
            c.timestep_conditioning,
            &c.decoder_upsample_residual,
            &c.decoder_upsample_factor,
            vb.pp("decoder"),
        )?;
        Self::new(net, c, vb, small_tiles)
    }
    pub fn decode(
        &self,
        z: &Tensor,
        time: &Tensor,
        temporal: bool,
        stream_tiles: bool,
    ) -> Result<Tensor> {
        let (_, _, t, h, w) = z.dims5()?;
        if temporal && t > self.tile_sample_min_num_frames / self.temporal_compression_ratio {
            self.temporal_tiled_decode(z, Some(time), false)
        } else if h > self.tile_sample_min_height / self.spatial_compression_ratio
            || w > self.tile_sample_min_width / self.spatial_compression_ratio
        {
            self.tiled_decode(
                z,
                Some(time),
                false,
                stream_tiles,
                !temporal && crate::telemetry::profiling(),
                None,
            )
        } else {
            self.net.forward(z, Some(time), false)
        }
    }

    /// Hold one spatial revision of a fixed decoder/timestep. The caller
    /// supplies fully prepared latent tensors, including decode noise.
    pub(crate) fn spatial_session<'a>(
        &'a self,
        time: &'a Tensor,
        budget_bytes: usize,
    ) -> Result<SpatialSession<'a>> {
        if !self.deterministic_decoder {
            candle_core::bail!("spatial reuse requires a deterministic VAE decoder");
        }
        Ok(SpatialSession {
            decoder: self,
            time,
            tiles: SpatialReuse {
                budget_bytes,
                ..Default::default()
            },
            shape: None,
        })
    }

    fn tiled_decode(
        &self,
        z: &Tensor,
        temb: Option<&Tensor>,
        train: bool,
        stream_tiles: bool,
        profile_tiles: bool,
        mut reuse: Option<&mut SpatialReuse>,
    ) -> Result<Tensor> {
        // python tiled_decode: loops in latent-space, blends/crops in sample-space [file:1]
        let (_b, _c, _t, height, width) = z.dims5()?;

        let sample_height = height * self.spatial_compression_ratio;
        let sample_width = width * self.spatial_compression_ratio;

        let tile_latent_min_h = self.tile_sample_min_height / self.spatial_compression_ratio;
        let tile_latent_min_w = self.tile_sample_min_width / self.spatial_compression_ratio;

        let tile_latent_stride_h = self.tile_sample_stride_height / self.spatial_compression_ratio;
        let tile_latent_stride_w = self.tile_sample_stride_width / self.spatial_compression_ratio;

        let h_tiles = height.div_ceil(tile_latent_stride_h);
        let w_tiles = width.div_ceil(tile_latent_stride_w);
        let mut decode = |row: usize, col: usize, timing: &mut TileTiming| {
            let i = row * tile_latent_stride_h;
            let j = col * tile_latent_stride_w;
            let h_end = (i + tile_latent_min_h).min(height);
            let w_end = (j + tile_latent_min_w).min(width);
            let tile = z.i((.., .., .., i..h_end, j..w_end))?;
            let mut run =
                || timing.measure(TilePhase::Decode, || self.net.forward(&tile, temb, train));
            if let Some(reuse) = reuse.as_deref_mut() {
                reuse.decode((row, col), &tile, run)
            } else {
                run()
            }
        };
        let mut timing = TileTiming::new(z, profile_tiles);
        let grid = [h_tiles, w_tiles];
        let size = [sample_height, sample_width];
        let dec = if stream_tiles {
            self.assemble_spatial(grid, size, &mut timing, decode)?
        } else {
            let mut tiles = Vec::with_capacity(h_tiles * w_tiles);
            for row in 0..h_tiles {
                for col in 0..w_tiles {
                    tiles.push(decode(row, col, &mut timing)?);
                }
            }
            self.assemble_spatial(grid, size, &mut timing, |row, col, _| {
                Ok(tiles[row * w_tiles + col].clone())
            })?
        };
        timing.report(stream_tiles)?;
        Ok(dec)
    }

    // ===== temporal tiling =====

    fn temporal_tiled_decode(
        &self,
        z: &Tensor,
        temb: Option<&Tensor>,
        train: bool,
    ) -> Result<Tensor> {
        // python temporal_tiled_decode: stride in latent time, blends in sample time [file:1]
        let (_b, _c, num_frames, _h, _w) = z.dims5()?;

        let num_sample_frames = (num_frames - 1) * self.temporal_compression_ratio + 1; // python formula [file:1]

        let tile_latent_min_h = self.tile_sample_min_height / self.spatial_compression_ratio;
        let tile_latent_min_w = self.tile_sample_min_width / self.spatial_compression_ratio;

        let tile_latent_min_t = self.tile_sample_min_num_frames / self.temporal_compression_ratio;
        let tile_latent_stride_t =
            self.tile_sample_stride_num_frames / self.temporal_compression_ratio;

        // Python: blend_num_frames = tile_sample_min - tile_sample_stride = 16 - 8 = 8
        let blend_t_sample = self
            .tile_sample_min_num_frames
            .saturating_sub(self.tile_sample_stride_num_frames);

        let mut row: Vec<Tensor> = Vec::new();
        for (loop_idx, i) in (0..num_frames).step_by(tile_latent_stride_t).enumerate() {
            let t_end = (i + tile_latent_min_t + 1).min(num_frames);
            let tile = z.i((.., .., i..t_end, .., ..))?;

            let decoded =
                if tile.dims5()?.3 > tile_latent_min_h || tile.dims5()?.4 > tile_latent_min_w {
                    self.tiled_decode(&tile, temb, train, false, false, None)?
                } else {
                    self.net.forward(&tile, temb, train)?
                };

            // Python: if i > 0: decoded = decoded[:, :, :-1, :, :]
            // Remove last sample frame from all tiles except first
            let decoded = if loop_idx > 0 {
                let t = decoded.dim(2)?;
                if t > 1 {
                    decoded.i((.., .., 0..(t - 1), .., ..))?
                } else {
                    decoded
                }
            } else {
                decoded
            };

            row.push(decoded);
        }

        // Python logic:
        // for i, tile in enumerate(row):
        //     if i > 0:
        //         tile = self.blend_t(row[i - 1], tile, blend_num_frames)
        //         tile = tile[:, :, :stride, :, :]  # Take FIRST stride frames
        //     else:
        //         tile = tile[:, :, :stride+1, :, :]  # First tile: stride+1 frames
        let mut result_row: Vec<Tensor> = Vec::with_capacity(row.len());
        for (idx, tile) in row.iter().enumerate() {
            let tile = if idx > 0 {
                let blended = self.blend_t(&row[idx - 1], tile, blend_t_sample)?;
                // Take FIRST stride frames (not last!)
                let end = self.tile_sample_stride_num_frames.min(blended.dim(2)?);
                blended.i((.., .., 0..end, .., ..))?
            } else {
                // First tile: keep stride + 1 frames
                let end = (self.tile_sample_stride_num_frames + 1).min(tile.dim(2)?);
                tile.i((.., .., 0..end, .., ..))?
            };
            result_row.push(tile);
        }

        let dec = Tensor::cat(&result_row, 2)?;
        dec.i((.., .., 0..num_sample_frames, .., ..))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn spatial_cache_requires_identical_input_and_honors_budget() -> Result<()> {
        let old = Tensor::new(&[0.125_f32], &Device::Cpu)?.to_dtype(DType::BF16)?;
        let new = Tensor::new(&[0.25_f32], &Device::Cpu)?.to_dtype(DType::BF16)?;
        let mut scope = SpatialReuse {
            budget_bytes: 6,
            ..Default::default()
        };
        scope.decode((0, 0), &old, || Ok(old.clone()))?;
        scope.decode((0, 0), &old, || {
            panic!("equal inputs must skip the decoder")
        })?;
        scope.decode((0, 0), &new, || Ok(new.clone()))?;
        scope.decode((0, 1), &new, || Ok(new.clone()))?;
        scope.decode((0, 1), &new, || Ok(new.clone()))?;
        assert_eq!((scope.computed, scope.reused, scope.tiles.bytes), (4, 1, 6));
        let value = scope.decode((0, 0), &new, || panic!("changed tile should now be cached"))?;
        assert_eq!(value.to_dtype(DType::F32)?.to_vec1::<f32>()?, [0.25]);
        Ok(())
    }

    #[test]
    fn spatial_assembly_blends_both_axes_with_clipped_edge_tiles() -> Result<()> {
        let config = candle_video::models::ltx_video::configs::presets::v0_9_8_distilled_2b().vae;
        for dtype in [DType::F32, DType::BF16] {
            let vb = VarBuilder::zeros(dtype, &Device::Cpu);
            let mut half = Half::new((), &config, vb, true)?;
            half.tile_sample_min_height = 5;
            half.tile_sample_min_width = 5;
            half.tile_sample_stride_height = 3;
            half.tile_sample_stride_width = 3;
            let mut coordinates = Vec::new();
            let video = half.assemble_spatial(
                [2, 2],
                [6, 6],
                &mut TileTiming::default(),
                |row, col, _| {
                    coordinates.push((row, col));
                    let extent = [5, 3];
                    Tensor::full(
                        (8 * row + 4 * col) as f32,
                        (1, 1, 1, extent[row], extent[col]),
                        &Device::Cpu,
                    )?
                    .to_dtype(dtype)
                },
            )?;
            assert_eq!(coordinates, [(0, 0), (0, 1), (1, 0), (1, 1)]);
            assert_eq!(video.dims(), [1, 1, 1, 6, 6]);
            // At the center the vertical blend uses the already blended
            // upper row, then the horizontal blend applies the left neighbor.
            let expected = [
                [0., 0., 0., 0., 2., 4.],
                [0., 0., 0., 0., 2., 4.],
                [0., 0., 0., 0., 2., 4.],
                [0., 0., 0., 0., 1., 4.],
                [4., 4., 4., 4., 5.5, 8.],
                [8., 8., 8., 8., 10., 12.],
            ];
            assert_eq!(
                video
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                expected.concat()
            );
        }
        Ok(())
    }
}
