pub mod controlled;
pub mod latent;
pub mod multiscale;
mod portrait_attention;
pub(crate) mod regional_vae;
pub(crate) mod revision_cache;
pub(crate) mod revision_review;
pub mod scene;
pub(crate) mod scene_cache;
pub mod transformer;
mod upscaler;

#[cfg(test)]
mod tests {
    use super::transformer::{ForwardInput, LtxVideoTransformer3DModel as Adapted, Timestep};
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};
    use candle_video::models::ltx_video::ltx_transformer::{
        LtxVideoTransformer3DModel as Original, LtxVideoTransformer3DModelConfig,
    };

    #[test]
    fn token_time_preserves_scalar_path_and_changes_conditioning() -> candle_core::Result<()> {
        let device = Device::Cpu;
        let config = LtxVideoTransformer3DModelConfig {
            in_channels: 4,
            out_channels: 4,
            caption_channels: 12,
            num_layers: 1,
            num_attention_heads: 1,
            attention_head_dim: 12,
            cross_attention_dim: 12,
            ..Default::default()
        };
        let variables = VarMap::new();
        let vb = VarBuilder::from_varmap(&variables, DType::F32, &device);
        let original = Original::new(&config, vb.clone())?;
        let adapted = Adapted::new(&config, vb)?;
        let input = Tensor::ones((1, 2, 4), DType::F32, &device)?;
        let text = Tensor::ones((1, 3, 12), DType::F32, &device)?;
        let scalar = Tensor::new(&[500_f32], &device)?;
        let repeated = Tensor::new(&[[500_f32, 500.]], &device)?;
        let mixed = Tensor::new(&[[0_f32, 500.]], &device)?;
        let baseline = original.forward(&input, &text, &scalar, None, 1, 1, 2, None, None, None)?;
        let a = adapted.forward(&input, &text, &scalar, None, 1, 1, 2, None, None, None)?;
        let b = adapted.forward(&input, &text, &repeated, None, 1, 1, 2, None, None, None)?;
        let c = adapted.forward(&input, &text, &mixed, None, 1, 1, 2, None, None, None)?;
        assert!((&baseline - &a)?.abs()?.max_all()?.to_scalar::<f32>()? < 1e-5);
        assert!((&a - &b)?.abs()?.max_all()?.to_scalar::<f32>()? < 1e-5);
        assert!((&b - &c)?.abs()?.max_all()?.to_scalar::<f32>()? > 1e-7);
        let invalid = Tensor::zeros((2, 1), DType::F32, &device)?;
        assert!(
            adapted
                .forward(&input, &text, &invalid, None, 1, 1, 2, None, None, None)
                .is_err()
        );
        Ok(())
    }

    fn compare_prefix_time(device: &Device, dtype: DType) -> candle_core::Result<()> {
        let config = LtxVideoTransformer3DModelConfig {
            in_channels: 4,
            out_channels: 4,
            caption_channels: 24,
            num_layers: 2,
            num_attention_heads: 2,
            attention_head_dim: 12,
            cross_attention_dim: 24,
            ..Default::default()
        };
        let weights = VarMap::new();
        let net = Adapted::new(&config, VarBuilder::from_varmap(&weights, dtype, device))?;
        let input = Tensor::arange(0_f32, 28., device)?
            .affine(0.07, -0.8)?
            .reshape((1, 7, 4))?;
        let text = Tensor::arange(0_f32, 72., device)?
            .affine(0.02, -0.4)?
            .reshape((1, 3, 24))?;
        let mask = Tensor::new(&[[1_f32, 1., 0.]], device)?;
        let forward = |time: Timestep<'_>| {
            net.forward_with_time(&input, &text, time, Some(&mask), 1, 1, 7, None, None, None)
        };

        let timestep = 713.25_f32;
        for tokens in [1, 3, 6] {
            let mut rows = [timestep; 7];
            rows[..tokens].fill(0.);
            let dense_time = Tensor::new(&[rows], device)?;
            let dense = forward(Timestep::Dense(&dense_time))?.to_dtype(DType::F32)?;
            let grouped = forward(Timestep::Prefix {
                tokens,
                time: timestep,
            })?
            .to_dtype(DType::F32)?;
            let max_error = (&dense - &grouped)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                max_error < 1e-5,
                "prefix {tokens}, max prediction error {max_error}"
            );
        }
        for (tokens, time) in [(0, timestep), (7, timestep), (3, f32::NAN)] {
            assert!(forward(Timestep::Prefix { tokens, time }).is_err());
        }
        Ok(())
    }

    #[test]
    fn grouped_time_matches_dense_with_uneven_prefixes() -> candle_core::Result<()> {
        compare_prefix_time(&Device::Cpu, DType::F32)
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn cuda_grouped_time_matches_dense_bf16() -> candle_core::Result<()> {
        compare_prefix_time(&Device::new_cuda(0)?, DType::BF16)
    }

    fn compare_stg_prefix(device: &Device, dtype: DType) -> candle_core::Result<()> {
        let config = LtxVideoTransformer3DModelConfig {
            in_channels: 4,
            out_channels: 4,
            caption_channels: 24,
            num_layers: 4,
            num_attention_heads: 2,
            attention_head_dim: 12,
            cross_attention_dim: 24,
            ..Default::default()
        };
        let weights = VarMap::new();
        let model = Adapted::new(&config, VarBuilder::from_varmap(&weights, dtype, device))?;
        let latents = Tensor::arange(0_f32, 28., device)?
            .affine(0.07, -0.8)?
            .reshape((1, 7, 4))?;
        let text = Tensor::arange(0_f32, 72., device)?
            .affine(0.02, -0.4)?
            .reshape((1, 3, 24))?;
        let mask = Tensor::new(&[[1_f32, 1., 0.]], device)?;
        let negative = text.affine(-1., 0.3)?;
        let negative_mask = Tensor::new(&[[1_f32, 0., 1.]], device)?;
        let time = Tensor::new(&[[0_f32, 712., 712., 712., 712., 712., 712.]], device)?;
        let input = ForwardInput {
            latents: &latents,
            text: &text,
            timestep: Timestep::Dense(&time),
            mask: Some(&mask),
            grid: [1, 1, 7],
            rope_scale: None,
            coords: None,
        };
        let plain = model.forward_guided(input, &[])?;
        let max_diff = |a: &Tensor, b: &Tensor| -> candle_core::Result<f32> {
            (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar()
        };
        let cfg_input = ForwardInput {
            text: &negative,
            mask: Some(&negative_mask),
            ..input
        };
        let no_guidance = model.forward_guidance_by_layer(input, None, None, false)?;
        assert_eq!(max_diff(&no_guidance.positive, &plain)?, 0.);
        assert!(no_guidance.negative.is_none() && no_guidance.stg.is_none());
        for blocks in [&[0][..], &[3, 1][..], &[3][..]] {
            let expected_stg = model.forward_guided(input, blocks)?;
            let (positive, continuation) = model.forward_with_stg_prefix(input, blocks)?;
            let negative = model.forward_guided(cfg_input, &[])?;
            assert_eq!(max_diff(&positive, &plain)?, 0.);
            assert!(max_diff(&plain, &negative)? > 0.);
            assert!(max_diff(&plain, &expected_stg)? > 0.);
            assert_eq!(max_diff(&continuation.finish()?, &expected_stg)?, 0.);
            for share_prefix in [false, true] {
                let result = model.forward_guidance_by_layer(
                    input,
                    Some(cfg_input),
                    Some(blocks),
                    share_prefix,
                )?;
                assert_eq!(max_diff(&result.positive, &plain)?, 0.);
                assert_eq!(max_diff(&result.negative.unwrap(), &negative)?, 0.);
                assert_eq!(max_diff(&result.stg.unwrap(), &expected_stg)?, 0.);
            }
        }
        assert!(model.forward_with_stg_prefix(input, &[]).is_err());
        assert!(model.forward_with_stg_prefix(input, &[4]).is_err());
        Ok(())
    }

    #[test]
    fn stg_prefix_matches_full_for_first_middle_and_final_perturbations() -> candle_core::Result<()>
    {
        compare_stg_prefix(&Device::Cpu, DType::F32)
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn cuda_stg_prefix_matches_full_bf16() -> candle_core::Result<()> {
        compare_stg_prefix(&Device::new_cuda(0)?, DType::BF16)
    }
}
