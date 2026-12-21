//! Exact self attention in query slices: each query still sees all image tokens.
use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear_b, ops};
use candle_video::models::ltx_video::ltx_transformer::{RmsNorm, apply_rotary_emb};

#[derive(Clone, Debug)]
pub struct SelfAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    nq: RmsNorm,
    nk: RmsNorm,
    heads: usize,
    dim: usize,
    query_chunk: usize,
}
fn attend(q: &Tensor, k: &Tensor, v: &Tensor, chunk: usize, fused: bool) -> Result<Tensor> {
    let (_, _, len, dim) = q.dims4()?;
    let kt = k.transpose(2, 3)?;
    let scale = (1f32 / (dim as f32).sqrt()) as f64;
    let mut parts = Vec::new();
    for i in (0..len).step_by(chunk) {
        let scores = q
            .narrow(2, i, (len - i).min(chunk))?
            .contiguous()?
            .matmul(&kt)?
            .affine(scale, 0.)?;
        let probabilities = if fused {
            ops::softmax_last_dim(&scores)?
        } else {
            ops::softmax(&scores, D::Minus1)?
        };
        parts.push(probabilities.matmul(v)?);
    }
    Tensor::cat(&parts, 2)
}
impl SelfAttention {
    pub fn new(
        width: usize,
        heads: usize,
        dim: usize,
        bias: bool,
        out_bias: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let n = heads * dim;
        Ok(Self {
            q: linear_b(width, n, bias, vb.pp("to_q"))?,
            k: linear_b(width, n, bias, vb.pp("to_k"))?,
            v: linear_b(width, n, bias, vb.pp("to_v"))?,
            out: linear_b(n, width, out_bias, vb.pp("to_out").pp("0"))?,
            nq: RmsNorm::new(n, 1e-5, true, vb.pp("norm_q"))?,
            nk: RmsNorm::new(n, 1e-5, true, vb.pp("norm_k"))?,
            heads,
            dim,
            query_chunk: match std::env::var("ASTER_ATTENTION_QUERY_CHUNK").as_deref() {
                Ok("256") => 256,
                Ok("512") | Err(std::env::VarError::NotPresent) => 512,
                _ => candle_core::bail!("ASTER_ATTENTION_QUERY_CHUNK must be 256 or 512"),
            },
        })
    }
    pub fn projected_values(&self, x: &Tensor) -> Result<Tensor> {
        self.out.forward(&self.v.forward(x)?)
    }
    pub fn forward(
        &self,
        x: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
        fused_softmax: bool,
    ) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let mut q = self.nq.forward(&self.q.forward(x)?)?;
        let mut k = self.nk.forward(&self.k.forward(x)?)?;
        if let Some((c, s)) = rope {
            q = apply_rotary_emb(&q, c, s)?;
            k = apply_rotary_emb(&k, c, s)?;
        }
        let split = |a: Tensor| {
            a.reshape((b, s, self.heads, self.dim))?
                .transpose(1, 2)?
                .contiguous()?
                .to_dtype(DType::F32)
        };
        let y = attend(
            &split(q)?,
            &split(k)?,
            &split(self.v.forward(x)?)?,
            self.query_chunk,
            fused_softmax,
        )?;
        self.out.forward(
            &y.to_dtype(x.dtype())?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b, s, self.heads * self.dim))?,
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn editing_one_value_changes_queries_in_every_chunk() -> Result<()> {
        let device = &candle_core::Device::Cpu;
        let shape = (1, 1, 3, 1);
        let q = Tensor::ones(shape, DType::F32, device)?;
        let k = Tensor::zeros(shape, DType::F32, device)?;
        let original = Tensor::zeros(shape, DType::F32, device)?;
        let edited = Tensor::from_vec(vec![0_f32, 0., 3.], shape, device)?;
        for (values, expected) in [(&original, 0.), (&edited, 1.)] {
            let result = attend(&q, &k, values, 1, false)?;
            assert_eq!(result.flatten_all()?.to_vec1::<f32>()?, [expected; 3]);
        }
        Ok(())
    }

    #[test]
    fn uneven_slices_match_dense_across_heads() -> Result<()> {
        let q = Tensor::arange(0u32, 42, &candle_core::Device::Cpu)?
            .to_dtype(DType::F32)?
            .affine(0.05, -1.)?
            .reshape((1, 2, 7, 3))?;
        let k = q.sqr()?;
        let v = q.sin()?;
        let dense = ops::softmax(
            &q.matmul(&k.transpose(2, 3)?)?
                .affine(1. / 3f64.sqrt(), 0.)?,
            D::Minus1,
        )?
        .matmul(&v)?;
        assert!(
            (attend(&q, &k, &v, 3, false)? - dense)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?
                < 1e-5
        );
        Ok(())
    }

    #[cfg(feature = "teacher-cuda")]
    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn cuda_fused_softmax_matches_reference() -> Result<()> {
        let device = candle_core::Device::new_cuda(0)?;
        let q = Tensor::arange(0u32, 2 * 519 * 64, &device)?
            .to_dtype(DType::F32)?
            .affine(0.061, -1.)?
            .sin()?
            .reshape((1, 2, 519, 64))?;
        let k = q.affine(1.3, 2.)?.cos()?;
        let v = q.affine(-4.2, 0.1)?.sin()?;
        let reference = attend(&q, &k, &v, 256, false)?;
        let fused = attend(&q, &k, &v, 256, true)?;
        assert!(
            (&reference - &fused)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?
                < 2e-6
        );
        assert!(
            fused
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|v| v.is_finite())
        );
        Ok(())
    }

    #[cfg(feature = "teacher-cuda")]
    #[test]
    #[ignore = "CUDA benchmark for the 544x960 attention shape"]
    fn cuda_attention_5100_measurement() -> Result<()> {
        let device = candle_core::Device::new_cuda(0)?;
        let shape = (1, 32, 5100, 64);
        let q = Tensor::arange(0u32, 32 * 5100 * 64, &device)?
            .to_dtype(DType::F32)?
            .affine(0.061, -1.)?
            .sin()?
            .reshape(shape)?;
        let k = q.affine(1.3, 2.)?.cos()?;
        let v = q.affine(-4.2, 0.1)?.sin()?;
        for fused in [false, true] {
            attend(&q, &k, &v, 512, fused)?;
        }
        for fused in [false, true, true, false, false, true] {
            device.synchronize()?;
            let start = std::time::Instant::now();
            let output = attend(&q, &k, &v, 512, fused)?;
            device.synchronize()?;
            println!(
                "attention_kernel fused={fused} elapsed_us={}",
                start.elapsed().as_micros()
            );
            assert_eq!(output.dims4()?, shape);
        }
        Ok(())
    }
}
