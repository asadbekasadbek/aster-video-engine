// Adapted from FerrisMind/candle-video ebe43c414d2519535357113cad22d15fba0ce900.
// Copyright 2025 FerrisMind. Apache-2.0; see reference/LICENSE.
// Aster modifications: token-wise temporal modulation for reference conditioning.
use candle_core::{IndexOp, Result, Tensor};
use candle_nn as nn;
use candle_video::models::ltx_video::ltx_transformer::LtxVideoTransformerBlock as TextBlock;
use candle_video::models::ltx_video::ltx_transformer::{
    AdaLayerNormSingle, FeedForward, LayerNormNoParams, LtxAttention, LtxVideoRotaryPosEmbed,
    LtxVideoTransformer3DModelConfig, PixArtAlphaTextProjection, RmsNorm,
};
use candle_video::models::ltx_video::t2v_pipeline::{TransformerConfig, VideoTransformer3D};
use nn::{Module, VarBuilder};

#[derive(Clone, Copy)]
pub(super) enum Timestep<'a> {
    Dense(&'a Tensor),
    Prefix { tokens: usize, time: f32 },
}

#[derive(Clone, Copy)]
enum TimeLayout {
    Dense,
    Prefix(usize),
}

#[derive(Clone, Copy)]
pub(super) struct ForwardInput<'a> {
    pub latents: &'a Tensor,
    pub text: &'a Tensor,
    pub timestep: Timestep<'a>,
    pub mask: Option<&'a Tensor>,
    pub grid: [usize; 3],
    pub rope_scale: Option<(f64, f64, f64)>,
    pub coords: Option<&'a Tensor>,
}

#[derive(Clone)]
struct PreparedForward {
    hidden_states: Tensor,
    text: Tensor,
    mask: Option<Tensor>,
    temb: Tensor,
    embedded_timestep: Tensor,
    cos: Tensor,
    sin: Tensor,
    layout: TimeLayout,
}

impl PreparedForward {
    fn advance(
        &mut self,
        block: &LtxVideoTransformerBlock,
        values_only: bool,
        fused_softmax: bool,
        after_submit: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let device = self.hidden_states.device();
        let next = block.forward(
            &self.hidden_states,
            &self.text,
            (self.layout, &self.temb),
            Some((&self.cos, &self.sin)),
            self.mask.as_ref(),
            (values_only, fused_softmax),
        )?;
        after_submit()?;
        device.synchronize()?;
        self.hidden_states = next;
        Ok(())
    }
}

pub(super) struct GuidancePredictions {
    pub positive: Tensor,
    pub negative: Option<Tensor>,
    pub stg: Option<Tensor>,
}

#[derive(Default)]
struct BlockRun<'a> {
    first: usize,
    value_blocks: &'a [usize],
    skip_layer_mask: Option<&'a Tensor>,
    capture: Option<(usize, &'a mut Option<PreparedForward>)>,
}

/// Owns the state from this positive forward. Resuming cannot substitute a
/// different model, text, timestep, mask, or hidden activation.
pub(super) struct StgPrefix<'a> {
    model: &'a LtxVideoTransformer3DModel,
    prepared: PreparedForward,
    first: usize,
    value_blocks: &'a [usize],
}

impl StgPrefix<'_> {
    pub fn finish(self) -> Result<Tensor> {
        self.model.run_blocks(
            self.prepared,
            BlockRun {
                first: self.first,
                value_blocks: self.value_blocks,
                ..Default::default()
            },
        )
    }
}

impl TimeLayout {
    fn apply(
        self,
        input: &Tensor,
        op: impl Fn(&Tensor, Option<usize>) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let Self::Prefix(prefix) = self else {
            return op(input, None);
        };
        let sequence = input.dim(1)?;
        let first = op(&input.narrow(1, 0, prefix)?, Some(0))?;
        let rest = op(&input.narrow(1, prefix, sequence - prefix)?, Some(1))?;
        Tensor::cat(&[first, rest], 1)
    }

    fn coefficient(tensor: &Tensor, row: Option<usize>) -> Result<Tensor> {
        match row {
            Some(row) => tensor.narrow(1, row, 1),
            None => Ok(tensor.clone()),
        }
    }

    fn modulate(self, input: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
        let scale = Tensor::ones_like(scale)?.broadcast_add(scale)?;
        self.apply(input, |part, row| {
            part.broadcast_mul(&Self::coefficient(&scale, row)?)?
                .broadcast_add(&Self::coefficient(shift, row)?)
        })
    }

    fn gate(self, input: &Tensor, gate: &Tensor) -> Result<Tensor> {
        self.apply(input, |part, row| {
            part.broadcast_mul(&Self::coefficient(gate, row)?)
        })
    }
}

#[derive(Clone, Debug)]
pub struct LtxVideoTransformerBlock {
    norm1: RmsNorm,
    attn1: super::portrait_attention::SelfAttention,
    norm2: RmsNorm,
    attn2: LtxAttention,
    ff: FeedForward,
    scale_shift_table: Tensor, // [6, dim]
}

impl LtxVideoTransformerBlock {
    fn from_config(c: &LtxVideoTransformer3DModelConfig, vb: VarBuilder) -> Result<Self> {
        Self::new(
            c.num_attention_heads * c.attention_head_dim,
            c.num_attention_heads,
            c.attention_head_dim,
            c.cross_attention_dim,
            &c.qk_norm,
            c.attention_bias,
            c.attention_out_bias,
            c.norm_eps,
            c.norm_elementwise_affine,
            vb,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        num_attention_heads: usize,
        attention_head_dim: usize,
        cross_attention_dim: usize,
        qk_norm: &str,
        attention_bias: bool,
        attention_out_bias: bool,
        eps: f64,
        elementwise_affine: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let norm1 = RmsNorm::new(dim, eps, elementwise_affine, vb.pp("norm1"))?;
        let attn1 = super::portrait_attention::SelfAttention::new(
            dim,
            num_attention_heads,
            attention_head_dim,
            attention_bias,
            attention_out_bias,
            vb.pp("attn1"),
        )?;
        let norm2 = RmsNorm::new(dim, eps, elementwise_affine, vb.pp("norm2"))?;
        let attn2 = LtxAttention::new(
            dim,
            num_attention_heads,
            num_attention_heads,
            attention_head_dim,
            0.0,
            attention_bias,
            Some(cross_attention_dim),
            attention_out_bias,
            qk_norm,
            vb.pp("attn2"),
        )?;

        let ff = FeedForward::new(dim, vb.pp("ff"))?;

        // Parameter: torch.randn(6, dim) / dim**0.5
        // In candle: we store as a trainable tensor; initialization is delegated to checkpoint loading.
        let scale_shift_table = vb.get((6, dim), "scale_shift_table")?;

        Ok(Self {
            norm1,
            attn1,
            norm2,
            attn2,
            ff,
            scale_shift_table,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,         // [B, S, dim]
        encoder_hidden_states: &Tensor, // [B, K, dim]
        (layout, temb): (TimeLayout, &Tensor),
        image_rotary_emb: Option<(&Tensor, &Tensor)>,
        encoder_attention_mask: Option<&Tensor>,
        (values_only, fused_softmax): (bool, bool),
    ) -> Result<Tensor> {
        let b = hidden_states.dim(0)?;
        let norm_hidden = self.norm1.forward(hidden_states)?;

        let (b_temb, t, temb_last) = temb.dims3()?;
        if b_temb != b {
            candle_core::bail!(
                "temb batch size {} mismatch hidden_states batch size {}",
                b_temb,
                b
            );
        }

        if temb_last % 6 != 0 {
            candle_core::bail!("temb last dim must be divisible by 6, got {temb_last}");
        }
        let dim = temb_last / 6;
        let temb_reshaped = temb.reshape((b, t, 6, dim))?;

        let table = self
            .scale_shift_table
            .unsqueeze(0)?
            .unsqueeze(0)?
            .broadcast_as((b, t, 6, dim))?;
        let ada = table.broadcast_add(&temb_reshaped)?; // [B,T,6,dim]

        let shift_msa = ada.i((.., .., 0, ..))?;
        let scale_msa = ada.i((.., .., 1, ..))?;
        let gate_msa = ada.i((.., .., 2, ..))?;
        let shift_mlp = ada.i((.., .., 3, ..))?;
        let scale_mlp = ada.i((.., .., 4, ..))?;
        let gate_mlp = ada.i((.., .., 5, ..))?;

        let norm_hidden = layout.modulate(&norm_hidden, &shift_msa, &scale_msa)?;

        // Self-attn (encoder_hidden_states=None) with RoPE
        let attn1 = if values_only {
            self.attn1.projected_values(&norm_hidden)?
        } else {
            self.attn1
                .forward(&norm_hidden, image_rotary_emb, fused_softmax)?
        };
        let mut hs = hidden_states.broadcast_add(&layout.gate(&attn1, &gate_msa)?)?;

        // Cross-attn
        let attn2 = self.attn2.forward(
            &hs,
            Some(encoder_hidden_states),
            encoder_attention_mask,
            None,
        )?;
        hs = hs.broadcast_add(&attn2)?;

        // MLP
        let norm2 = layout.modulate(&self.norm2.forward(&hs)?, &shift_mlp, &scale_mlp)?;
        let ff = self.ff.forward(&norm2)?;
        hs.broadcast_add(&layout.gate(&ff, &gate_mlp)?)
    }
}

pub struct LtxVideoTransformer3DModel {
    proj_in: nn::Linear,
    scale_shift_table: Tensor, // [2, inner_dim]
    time_embed: AdaLayerNormSingle,
    caption_projection: PixArtAlphaTextProjection,
    cached_caption: Option<std::sync::Mutex<Option<(candle_core::TensorId, Tensor)>>>,
    rope: LtxVideoRotaryPosEmbed,
    transformer_blocks: Vec<LtxVideoTransformerBlock>,
    streamed: Option<(
        crate::prefetch::Stream,
        LtxVideoTransformer3DModelConfig,
        bool,
    )>,
    norm_out: LayerNormNoParams,

    proj_out: nn::Linear,
    pub(crate) adapter: Option<crate::lora::Head>,
    pub(crate) attention_adapter: Option<crate::attention_lora::Adapter>,
    pipeline_config: TransformerConfig,
    pub(super) fused_softmax: bool,
    #[cfg(feature = "cuda")]
    pub(super) probe_h2d: bool,
    skip_block_list: Vec<usize>,
}

impl LtxVideoTransformer3DModel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(config: &LtxVideoTransformer3DModelConfig, vb: VarBuilder) -> Result<Self> {
        Self::build(config, vb, None)
    }

    pub fn from_disk(
        config: &LtxVideoTransformer3DModelConfig,
        path: &std::path::Path,
        device: &candle_core::Device,
        text_only: bool,
    ) -> crate::weights::Result<Self> {
        let file = crate::prefetch::Stream::open(path, device, config.num_layers)?;
        let vb = file.shared(device)?;
        Ok(Self::build(
            config,
            vb,
            Some((file, config.clone(), text_only)),
        )?)
    }

    fn build(
        config: &LtxVideoTransformer3DModelConfig,
        vb: VarBuilder,
        streamed: Option<(
            crate::prefetch::Stream,
            LtxVideoTransformer3DModelConfig,
            bool,
        )>,
    ) -> Result<Self> {
        let out_channels = if config.out_channels == 0 {
            config.in_channels
        } else {
            config.out_channels
        };
        let inner_dim = config.num_attention_heads * config.attention_head_dim;

        let proj_in = nn::linear(config.in_channels, inner_dim, vb.pp("proj_in"))?;

        let scale_shift_table = vb.get((2, inner_dim), "scale_shift_table")?;

        let time_embed = AdaLayerNormSingle::new(inner_dim, vb.pp("time_embed"))?;
        let caption_projection = PixArtAlphaTextProjection::new(
            config.caption_channels,
            inner_dim,
            vb.pp("caption_projection"),
        )?;

        let rope = LtxVideoRotaryPosEmbed::new(
            inner_dim,
            20,
            2048,
            2048,
            config.patch_size,
            config.patch_size_t,
            10000.0,
        );

        let mut transformer_blocks = Vec::with_capacity(config.num_layers);
        for layer_idx in 0..if streamed.is_none() {
            config.num_layers
        } else {
            0
        } {
            transformer_blocks.push(LtxVideoTransformerBlock::new(
                inner_dim,
                config.num_attention_heads,
                config.attention_head_dim,
                config.cross_attention_dim,
                &config.qk_norm,
                config.attention_bias,
                config.attention_out_bias,
                config.norm_eps,
                config.norm_elementwise_affine,
                vb.pp("transformer_blocks").pp(layer_idx.to_string()),
            )?);
        }

        let norm_out = LayerNormNoParams::new(1e-6);
        let proj_out = nn::linear(inner_dim, out_channels, vb.pp("proj_out"))?;
        let (adapter, attention_adapter) =
            crate::lora::configured(vb.device(), inner_dim, out_channels)?;

        Ok(Self {
            proj_in,
            scale_shift_table,
            time_embed,
            caption_projection,
            cached_caption: match std::env::var("ASTER_REUSE_CAPTION").as_deref() {
                Ok("1") => Some(std::sync::Mutex::new(None)),
                Ok("0") | Err(std::env::VarError::NotPresent) => None,
                _ => candle_core::bail!("ASTER_REUSE_CAPTION must be 0 or 1"),
            },
            rope,
            transformer_blocks,
            streamed,
            norm_out,
            adapter,
            attention_adapter,
            proj_out,
            pipeline_config: TransformerConfig {
                in_channels: config.in_channels,
                patch_size: config.patch_size,
                patch_size_t: config.patch_size_t,
                num_layers: config.num_layers,
            },
            fused_softmax: false,
            #[cfg(feature = "cuda")]
            probe_h2d: false,
            skip_block_list: Vec::new(),
        })
    }

    pub fn set_skip_block_list(&mut self, list: Vec<usize>) {
        self.skip_block_list = list;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: &Tensor,
        encoder_attention_mask: Option<&Tensor>,
        num_frames: usize,
        height: usize,
        width: usize,
        rope_interpolation_scale: Option<(f64, f64, f64)>,
        video_coords: Option<&Tensor>,
        skip_layer_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_with_time(
            hidden_states,
            encoder_hidden_states,
            Timestep::Dense(timestep),
            encoder_attention_mask,
            num_frames,
            height,
            width,
            rope_interpolation_scale,
            video_coords,
            skip_layer_mask,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_with_time(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: Timestep<'_>,
        encoder_attention_mask: Option<&Tensor>,
        num_frames: usize,
        height: usize,
        width: usize,
        rope_interpolation_scale: Option<(f64, f64, f64)>,
        video_coords: Option<&Tensor>,
        skip_layer_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let prepared = self.prepare(ForwardInput {
            latents: hidden_states,
            text: encoder_hidden_states,
            timestep,
            mask: encoder_attention_mask,
            grid: [num_frames, height, width],
            rope_scale: rope_interpolation_scale,
            coords: video_coords,
        })?;
        self.run_blocks(
            prepared,
            BlockRun {
                skip_layer_mask,
                ..Default::default()
            },
        )
    }

    pub(super) fn forward_guided(
        &self,
        input: ForwardInput<'_>,
        value_blocks: &[usize],
    ) -> Result<Tensor> {
        if !value_blocks.is_empty() {
            self.validate_stg_blocks(value_blocks)?;
        }
        self.run_blocks(
            self.prepare(input)?,
            BlockRun {
                value_blocks,
                ..Default::default()
            },
        )
    }

    pub(super) fn forward_with_stg_prefix<'a>(
        &'a self,
        input: ForwardInput<'_>,
        value_blocks: &'a [usize],
    ) -> Result<(Tensor, StgPrefix<'a>)> {
        let first = self.validate_stg_blocks(value_blocks)?;
        let mut saved = None;
        let positive = self.run_blocks(
            self.prepare(input)?,
            BlockRun {
                capture: Some((first, &mut saved)),
                ..Default::default()
            },
        )?;
        let prepared =
            saved.ok_or_else(|| candle_core::Error::Msg("missing STG branch state".into()))?;
        Ok((
            positive,
            StgPrefix {
                model: self,
                prepared,
                first,
                value_blocks,
            },
        ))
    }

    fn validate_stg_blocks(&self, value_blocks: &[usize]) -> Result<usize> {
        if value_blocks.is_empty()
            || value_blocks
                .iter()
                .any(|&i| i >= self.pipeline_config.num_layers)
            || !self.skip_block_list.is_empty()
            || self
                .streamed
                .as_ref()
                .is_some_and(|(_, _, text_only)| *text_only)
        {
            candle_core::bail!("STG requires valid attention-value indices and reference blocks");
        }
        Ok(*value_blocks.iter().min().expect("nonempty STG blocks"))
    }

    /// Advance each branch by one layer while its weights are resident. These
    /// are separate forwards over the original tensors, with no batching.
    pub(super) fn forward_guidance_by_layer(
        &self,
        positive: ForwardInput<'_>,
        negative: Option<ForwardInput<'_>>,
        stg: Option<&[usize]>,
        share_prefix: bool,
    ) -> Result<GuidancePredictions> {
        if !self.skip_block_list.is_empty()
            || self
                .streamed
                .as_ref()
                .is_some_and(|(_, _, text_only)| *text_only)
        {
            candle_core::bail!("layerwise guidance requires reference blocks without layer skips");
        }
        // Every active branch comes from the same diffusion step.
        let device = positive.latents.device();
        let mut positive = self.prepare(positive)?;
        let mut negative = negative.map(|input| self.prepare(input)).transpose()?;
        let stg_first = stg
            .map(|blocks| {
                self.validate_stg_blocks(blocks)
                    .map(|first| if share_prefix { first } else { 0 })
            })
            .transpose()?;
        let mut perturbed = None;
        let indices = 0..self.pipeline_config.num_layers;
        let reader = self
            .streamed
            .as_ref()
            .map(|(file, _, _)| file.start(indices.clone(), &[]))
            .transpose()
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?
            .flatten();
        let profile = crate::telemetry::profiling();
        let mut weight_us = 0;
        let mut compute_us = 0;
        let mut executed = 0;
        #[cfg(feature = "cuda")]
        let mut staged = None;
        #[cfg(feature = "cuda")]
        let mut staged_count = 0;
        #[cfg(not(feature = "cuda"))]
        let staged_count = 0;
        for index in indices {
            if stg_first == Some(index) {
                perturbed = Some(positive.clone());
            }
            let owned;
            let block = if let Some((file, config, _)) = &self.streamed {
                if profile {
                    device.synchronize()?;
                }
                let start = std::time::Instant::now();
                #[cfg(feature = "cuda")]
                let vb = if let Some(pending) = staged.take() {
                    let ready = file
                        .finish_staged(index, device, pending)
                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                    self.scope_block_weights(index, ready)?
                } else {
                    self.block_weights(file, index, device, reader.as_ref())?
                };
                #[cfg(not(feature = "cuda"))]
                let vb = self.block_weights(file, index, device, reader.as_ref())?;
                if profile {
                    device.synchronize()?;
                    weight_us += start.elapsed().as_micros();
                }
                owned = LtxVideoTransformerBlock::from_config(config, vb)?;
                &owned
            } else {
                &self.transformer_blocks[index]
            };
            let start = std::time::Instant::now();
            positive.advance(block, false, self.fused_softmax, || {
                #[cfg(feature = "cuda")]
                if index + 1 < self.pipeline_config.num_layers
                    && let Some((file, _, _)) = &self.streamed
                {
                    staged = file
                        .stage_next(index + 1, reader.as_ref())
                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                    staged_count += usize::from(staged.is_some());
                }
                Ok(())
            })?;
            executed += 1;
            if let Some(branch) = &mut negative {
                branch.advance(block, false, self.fused_softmax, || Ok(()))?;
                executed += 1;
            }
            if let Some(branch) = &mut perturbed {
                branch.advance(
                    block,
                    stg.is_some_and(|blocks| blocks.contains(&index)),
                    self.fused_softmax,
                    || Ok(()),
                )?;
                executed += 1;
            }
            if profile {
                compute_us += start.elapsed().as_micros();
            }
        }
        if profile {
            println!(
                "profile_layerwise weight_wait_upload_us={weight_us} block_forward_us={compute_us} weight_visits={} executed_blocks={executed} gpu_prefetched_blocks={staged_count}",
                self.pipeline_config.num_layers,
            );
        }
        let finish = |state: PreparedForward| {
            self.project_output(&state.hidden_states, &state.embedded_timestep, state.layout)
        };
        Ok(GuidancePredictions {
            positive: finish(positive)?,
            negative: negative.map(finish).transpose()?,
            stg: perturbed.map(finish).transpose()?,
        })
    }

    fn block_weights(
        &self,
        file: &crate::prefetch::Stream,
        index: usize,
        device: &candle_core::Device,
        reader: Option<&crate::prefetch::Reader>,
    ) -> Result<VarBuilder<'static>> {
        let vb = file
            .block(index, device, reader)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        self.scope_block_weights(index, vb)
    }

    fn scope_block_weights(
        &self,
        index: usize,
        vb: VarBuilder<'static>,
    ) -> Result<VarBuilder<'static>> {
        let vb = vb.pp("transformer_blocks").pp(index.to_string());
        match &self.attention_adapter {
            Some(adapter) => adapter.overlay(index, vb),
            None => Ok(vb),
        }
    }

    fn prepare(&self, input: ForwardInput<'_>) -> Result<PreparedForward> {
        let ForwardInput {
            latents: hidden_states,
            text: encoder_hidden_states,
            timestep,
            mask: encoder_attention_mask,
            grid: [num_frames, height, width],
            rope_scale: rope_interpolation_scale,
            coords: video_coords,
        } = input;
        let (batch, sequence, _) = hidden_states.dims3()?;
        let (layout, time_tokens, time) = match timestep {
            Timestep::Dense(tensor) => {
                let rows = match tensor.dims() {
                    [b] if *b == batch => 1,
                    [b, t] if *b == batch && (*t == 1 || *t == sequence) => *t,
                    _ => candle_core::bail!(
                        "timestep must be [batch], [batch,1] or [batch,sequence]"
                    ),
                };
                (TimeLayout::Dense, rows, tensor.clone())
            }
            Timestep::Prefix { tokens, time } => {
                if batch != 1 || tokens == 0 || tokens >= sequence || !time.is_finite() {
                    candle_core::bail!(
                        "grouped timestep requires one sample with a nonempty prefix and suffix and finite time"
                    );
                }
                (
                    TimeLayout::Prefix(tokens),
                    2,
                    Tensor::new(&[[0_f32, time]], hidden_states.device())?,
                )
            }
        };

        // Convert inputs to model dtype (BF16) if needed
        let model_dtype = self.proj_in.weight().dtype();
        let hidden_states = hidden_states.to_dtype(model_dtype)?;
        let caption_id = encoder_hidden_states.id();

        let hidden_states = self.proj_in.forward(&hidden_states)?;

        let profile = crate::telemetry::profiling();
        let time_start = if profile {
            hidden_states.device().synchronize()?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        let time = time.flatten_all()?.to_dtype(model_dtype)?;
        let (temb, embedded_timestep) = self.time_embed.forward(&time)?;
        if let Some(time_start) = time_start {
            hidden_states.device().synchronize()?;
            println!(
                "profile_timestep input_rows={} elapsed_us={}",
                batch * time_tokens,
                time_start.elapsed().as_micros()
            );
        }
        let temb = temb.reshape((batch, time_tokens, temb.dim(1)?))?;
        let embedded_timestep =
            embedded_timestep.reshape((batch, time_tokens, embedded_timestep.dim(1)?))?;

        let project = || {
            self.caption_projection
                .forward(&encoder_hidden_states.to_dtype(model_dtype)?)
        };
        let encoder_hidden_states = if let Some(cache) = &self.cached_caption {
            let mut cache = cache
                .lock()
                .map_err(|_| candle_core::Error::Msg("caption cache lock poisoned".into()))?;
            if let Some((_, result)) = cache.as_ref().filter(|(id, _)| *id == caption_id) {
                if crate::telemetry::profiling() {
                    println!("profile_caption=reused");
                }
                result.clone()
            } else {
                let result = project()?;
                *cache = Some((caption_id, result.clone()));
                result
            }
        } else {
            project()?
        };

        // convert encoder_attention_mask to a bias
        let encoder_attention_mask = if let Some(mask) = encoder_attention_mask {
            if mask.rank() == 2 {
                let mask_f = mask.to_dtype(hidden_states.dtype())?;
                // (1 - mask) * -10000.0
                let bias = (mask_f.affine(-1.0, 1.0)? * (-10000.0))?;
                Some(bias.unsqueeze(1)?)
            } else {
                Some(mask.clone())
            }
        } else {
            None
        };
        let (cos, sin) = self.rope.forward(
            &hidden_states,
            num_frames,
            height,
            width,
            rope_interpolation_scale,
            video_coords,
        )?;

        Ok(PreparedForward {
            hidden_states,
            text: encoder_hidden_states,
            mask: encoder_attention_mask,
            temb,
            embedded_timestep,
            cos,
            sin,
            layout,
        })
    }

    fn run_blocks(&self, prepared: PreparedForward, run: BlockRun<'_>) -> Result<Tensor> {
        let PreparedForward {
            mut hidden_states,
            text: encoder_hidden_states,
            mask,
            temb,
            embedded_timestep,
            cos,
            sin,
            layout,
        } = prepared;
        let BlockRun {
            first,
            value_blocks,
            skip_layer_mask,
            mut capture,
        } = run;
        let profile = crate::telemetry::profiling();
        let encoder_attention_mask = mask.as_ref();
        let image_rotary_emb = Some((&cos, &sin));

        let reader = self
            .streamed
            .as_ref()
            .map(|(stream, _, _)| {
                stream.start(
                    first..self.pipeline_config.num_layers,
                    &self.skip_block_list,
                )
            })
            .transpose()
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?
            .flatten();
        let mut weights_us = 0u128;
        let mut blocks_us = 0u128;
        let mut executed_blocks = 0;
        for index in first..self.pipeline_config.num_layers {
            if self.skip_block_list.contains(&index) {
                continue;
            }
            if let Some((before, state)) = &mut capture
                && index == *before
            {
                **state = Some(PreparedForward {
                    hidden_states: hidden_states.clone(),
                    text: encoder_hidden_states.clone(),
                    mask: mask.clone(),
                    temb: temb.clone(),
                    embedded_timestep: embedded_timestep.clone(),
                    cos: cos.clone(),
                    sin: sin.clone(),
                    layout,
                });
            }
            executed_blocks += 1;

            let original_hidden_states = if skip_layer_mask.is_some() {
                Some(hidden_states.clone())
            } else {
                None
            };

            hidden_states = if let Some((file, c, text_only)) = &self.streamed {
                let device = hidden_states.device();
                if profile {
                    device.synchronize()?;
                }
                let start = std::time::Instant::now();
                let vb = self.block_weights(file, index, device, reader.as_ref())?;
                if profile {
                    device.synchronize()?;
                    weights_us += start.elapsed().as_micros();
                }
                let compute = std::time::Instant::now();
                // Keep each backend's original attention and conditioning operations.
                if *text_only {
                    let block = TextBlock::new(
                        c.num_attention_heads * c.attention_head_dim,
                        c.num_attention_heads,
                        c.attention_head_dim,
                        c.cross_attention_dim,
                        &c.qk_norm,
                        c.attention_bias,
                        c.attention_out_bias,
                        c.norm_eps,
                        c.norm_elementwise_affine,
                        vb,
                    )?;
                    let y = block.forward(
                        &hidden_states,
                        &encoder_hidden_states,
                        &temb.squeeze(1)?,
                        image_rotary_emb,
                        encoder_attention_mask,
                    )?;
                    device.synchronize()?;
                    if profile {
                        blocks_us += compute.elapsed().as_micros();
                    }
                    y
                } else {
                    let block = LtxVideoTransformerBlock::from_config(c, vb)?;
                    let forward = || {
                        block.forward(
                            &hidden_states,
                            &encoder_hidden_states,
                            (layout, &temb),
                            image_rotary_emb,
                            encoder_attention_mask,
                            (value_blocks.contains(&index), self.fused_softmax),
                        )
                    };
                    #[cfg(feature = "cuda")]
                    if self.probe_h2d && index == 0 {
                        file.probe_transfer(1, device, forward)
                            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                    }
                    let y = forward()?;
                    device.synchronize()?;
                    if profile {
                        blocks_us += compute.elapsed().as_micros();
                    }
                    y
                }
            } else {
                self.transformer_blocks[index].forward(
                    &hidden_states,
                    &encoder_hidden_states,
                    (layout, &temb),
                    image_rotary_emb,
                    encoder_attention_mask,
                    (value_blocks.contains(&index), self.fused_softmax),
                )?
            };

            if let (Some(mask), Some(orig)) = (skip_layer_mask, original_hidden_states) {
                // mask shape: [num_layers, batch]
                // FIX: mask=1 means SKIP layer (use original), mask=0 means APPLY layer (keep processed)
                let m = mask.narrow(0, index, 1)?.flatten_all()?;
                let b_size = hidden_states.dim(0)?;
                let m = m.reshape((b_size, 1, 1))?.to_dtype(hidden_states.dtype())?;
                let one_minus_m = m.affine(-1.0, 1.0)?;
                // When m=1 (skip): use orig. When m=0 (apply): use hidden_states
                hidden_states = hidden_states
                    .broadcast_mul(&one_minus_m)? // m=0 -> keep processed hidden_states
                    .broadcast_add(&orig.broadcast_mul(&m)?)?; // m=1 -> add original (skip)
            }
        }

        if profile {
            println!(
                "profile_forward weight_wait_upload_us={weights_us} block_forward_us={blocks_us} first_block={first} executed_blocks={executed_blocks}"
            );
        }
        self.project_output(&hidden_states, &embedded_timestep, layout)
    }

    fn project_output(
        &self,
        hidden_states: &Tensor,
        embedded_timestep: &Tensor,
        layout: TimeLayout,
    ) -> Result<Tensor> {
        let table = self
            .scale_shift_table
            .to_dtype(embedded_timestep.dtype())?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let scale_shift = table.broadcast_add(&embedded_timestep.unsqueeze(2)?)?;
        let shift = scale_shift.i((.., .., 0, ..))?;
        let scale = scale_shift.i((.., .., 1, ..))?;
        let hidden_states =
            layout.modulate(&self.norm_out.forward(hidden_states)?, &shift, &scale)?;

        let base = self.proj_out.forward(&hidden_states)?;
        let hidden_states = match &self.adapter {
            Some(adapter) => adapter.apply(&hidden_states, &base)?,
            None => base,
        };

        // Residual connection? In Python:
        // output = self.proj_out(self.norm_out(hidden_states))
        // return output + residual (if configured? No usually strict functional)
        // Check if `hidden_states` (input) is added?
        // LTX models usually treat it as noise prediction (epsilon or v-prediction).
        // Let's assume just return output.
        Ok(hidden_states)
    }
}

impl VideoTransformer3D for LtxVideoTransformer3DModel {
    fn config(&self) -> &TransformerConfig {
        &self.pipeline_config
    }

    fn set_skip_block_list(&mut self, list: Vec<usize>) {
        self.set_skip_block_list(list);
    }

    fn forward(
        &mut self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: &Tensor,
        encoder_attention_mask: &Tensor,
        num_frames: usize,
        height: usize,
        width: usize,
        rope_interpolation_scale: Option<(f32, f32, f32)>,
        video_coords: Option<&Tensor>,
        skip_layer_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        // cast scale to f64
        let scale = rope_interpolation_scale.map(|s| (s.0 as f64, s.1 as f64, s.2 as f64));

        // Call inherent forward
        // Note: inherent forward takes &self, trait takes &mut self (which coerces to &self).
        LtxVideoTransformer3DModel::forward(
            self,
            hidden_states,
            encoder_hidden_states,
            timestep,
            Some(encoder_attention_mask),
            num_frames,
            height,
            width,
            scale,
            video_coords,
            skip_layer_mask,
        )
    }
}
