"""Implementation of a FlashAttention2 Triton kernels.

For simplicity using the same tile size in Q and K,V dimensions, the attention matrix is square and so are its subtiles.
The number of heads and the head dimensions should be powers of 2, and so should be the tile width.
The sequence length (attention matrix size) should be divisible by tile size, otherwise it is padded.
The causal mask is supported.
"""

import math
import torch
from torch import autograd
import triton
import triton.language as tl


AUTOTUNE_CONFIGS = [
  triton.Config(kwargs={'TILE_SIZE': tile_size}, num_warps=num_warps, num_stages=num_stages)
  for tile_size in [32, 64, 128]
  for num_warps in [4, 8, 16]
  for num_stages in [1, 2, 3]
]

AUTOTUNE_KEY = ['N', 'd', 'is_causal', 'dtype_size']


# Helper function to tune to different number sizes: GPU would fit different tile sizes in memory.
def get_dtype_size(dtype: torch.dtype) -> int:
  if dtype == torch.float32:
    return 32
  else:
    # It could be that float16 and bfloat16 would result in different autotune parameters -
    # it might make sense to split those.
    return 16


@triton.autotune(configs=AUTOTUNE_CONFIGS, key=AUTOTUNE_KEY)
@triton.jit
def flash_fwd_kernel(
  Q_ptr,
  K_ptr,
  V_ptr,
  O_ptr,
  L_ptr,
  stride_qb,
  stride_qq,
  stride_qd,
  stride_kb,
  stride_kk,
  stride_kd,
  stride_vb,
  stride_vk,
  stride_vd,
  stride_ob,
  stride_oq,
  stride_od,
  stride_lb,
  stride_lq,
  N: tl.constexpr,
  # Fictious parameter to facilitate retuning if there are calls with different argument sizes.
  dtype_size: tl.constexpr,
  scale: tl.constexpr,
  d: tl.constexpr,
  TILE_SIZE: tl.constexpr,
  is_causal: tl.constexpr,
):
  # Program indices
  tile_index = tl.program_id(0)
  batch_index = tl.program_id(1)
  # Offset each pointer with the corresponding batch index
  # multiplied with the batch stride for each tensor
  Q_block_ptr = tl.make_block_ptr(
    Q_ptr + batch_index * stride_qb,
    shape=(N, d),
    strides=(stride_qq, stride_qd),
    offsets=(tile_index * TILE_SIZE, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  K_block_ptr = tl.make_block_ptr(
    K_ptr + batch_index * stride_kb,
    shape=(N, d),
    strides=(stride_kk, stride_kd),
    offsets=(0, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  V_block_ptr = tl.make_block_ptr(
    V_ptr + batch_index * stride_vb,
    shape=(N, d),
    strides=(stride_vk, stride_vd),
    offsets=(0, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  O_block_ptr = tl.make_block_ptr(
    O_ptr + batch_index * stride_ob,
    shape=(N, d),
    strides=(stride_oq, stride_od),
    offsets=(tile_index * TILE_SIZE, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )

  L_block_ptr = tl.make_block_ptr(
    L_ptr + batch_index * stride_lb,
    shape=(N,),
    strides=(stride_lq,),
    offsets=(tile_index * TILE_SIZE,),
    block_shape=(TILE_SIZE,),
    order=(0,),
  )
  log2e = 1.4426950408889634
  Qi = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option='zero')
  li = tl.zeros((TILE_SIZE,), dtype=tl.float32)
  Oi = tl.zeros((TILE_SIZE, d), dtype=tl.float32)
  m_prev = tl.full((TILE_SIZE,), value=float('-inf'), dtype=tl.float32)
  for j in range(tile_index + 1 if is_causal else tl.cdiv(N, TILE_SIZE)):  # not is_causal or tile_index >= j
    Vj = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option='zero')
    Kj = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option='zero')
    Sij = tl.dot(Qi, Kj.trans(), allow_tf32=False) * (scale * log2e)
    if is_causal and tile_index == j:
      # For attention masking.
      line = tl.arange(0, TILE_SIZE)
      Sij -= (line[:, None] < line[None, :]) * 1e6
    m_next = tl.maximum(m_prev, tl.max(Sij, axis=-1))
    Pij = tl.exp2(Sij - m_next.expand_dims(-1))
    exp_of_m_diff = tl.exp2(m_prev - m_next)
    li = exp_of_m_diff * li + tl.sum(Pij, axis=-1)
    Oi = exp_of_m_diff.expand_dims(-1) * Oi + tl.dot(Pij.to(dtype=Vj.dtype), Vj, allow_tf32=False)
    m_prev = m_next
    K_block_ptr = K_block_ptr.advance((TILE_SIZE, 0))
    V_block_ptr = V_block_ptr.advance((TILE_SIZE, 0))
  tl.store(
    O_block_ptr,
    ((1 / li)[:, None] * Oi).to(dtype=O_block_ptr.type.element_ty),
    boundary_check=(0, 1),
  )
  tl.store(
    L_block_ptr,
    ((m_prev + tl.log2(li)) / log2e).to(dtype=L_block_ptr.type.element_ty),
    boundary_check=(0,),
  )


@triton.autotune(configs=AUTOTUNE_CONFIGS, key=AUTOTUNE_KEY)
@triton.jit
def flash_bwd_kernel(
  Q_ptr,
  K_ptr,
  V_ptr,
  dOut_ptr,
  L_ptr,
  D_ptr,
  dQ_ptr,
  dK_ptr,
  dV_ptr,
  stride_qb,
  stride_qq,
  stride_qd,
  stride_kb,
  stride_kk,
  stride_kd,
  stride_vb,
  stride_vk,
  stride_vd,
  stride_ob,
  stride_oq,
  stride_od,
  stride_lb,
  stride_lq,
  stride_db,
  stride_dq,
  stride_dqb,
  stride_dqk,
  stride_dqd,
  stride_dkb,
  stride_dkk,
  stride_dkd,
  stride_dvb,
  stride_dvk,
  stride_dvd,
  N: tl.constexpr,
  dtype_size: tl.constexpr,
  scale: tl.constexpr,
  d: tl.constexpr,
  TILE_SIZE: tl.constexpr,
  is_causal: tl.constexpr,
):
  tile_index = tl.program_id(0)
  batch_index = tl.program_id(1)
  Q_block_ptr = tl.make_block_ptr(
    Q_ptr + batch_index * stride_qb,
    shape=(N, d),
    strides=(stride_qq, stride_qd),
    offsets=(0, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  K_block_ptr = tl.make_block_ptr(
    K_ptr + batch_index * stride_kb,
    shape=(N, d),
    strides=(stride_kk, stride_kd),
    offsets=(tile_index * TILE_SIZE, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  V_block_ptr = tl.make_block_ptr(
    V_ptr + batch_index * stride_vb,
    shape=(N, d),
    strides=(stride_vk, stride_vd),
    offsets=(tile_index * TILE_SIZE, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  dOut_block_ptr = tl.make_block_ptr(
    dOut_ptr + batch_index * stride_ob,
    shape=(N, d),
    strides=(stride_oq, stride_od),
    offsets=(0, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  L_block_ptr = tl.make_block_ptr(
    L_ptr + batch_index * stride_lb,
    shape=(N,),
    strides=(stride_lq,),
    offsets=(0,),
    block_shape=(TILE_SIZE,),
    order=(0,),
  )
  D_block_ptr = tl.make_block_ptr(
    D_ptr + batch_index * stride_db,
    shape=(N,),
    strides=(stride_dq,),
    offsets=(0,),
    block_shape=(TILE_SIZE,),
    order=(0,),
  )
  dK_block_ptr = tl.make_block_ptr(
    dK_ptr + batch_index * stride_dkb,
    shape=(N, d),
    strides=(stride_dkk, stride_dkd),
    offsets=(tile_index * TILE_SIZE, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  dV_block_ptr = tl.make_block_ptr(
    dV_ptr + batch_index * stride_dvb,
    shape=(N, d),
    strides=(stride_dvk, stride_dvd),
    offsets=(tile_index * TILE_SIZE, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  KjT = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option='zero').trans() * scale
  VjT = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option='zero').trans()
  dKj = tl.zeros((TILE_SIZE, d), dtype=tl.float32)
  dVj = tl.zeros((TILE_SIZE, d), dtype=tl.float32)
  log2e = 1.4426950408889634
  # For attention masking.
  line = tl.arange(0, TILE_SIZE)
  mask = (line[:, None] < line[None, :]) * 1e6
  for i in range(tl.cdiv(N, TILE_SIZE)):
    # Check if the tile should be used (not adding zeros to dV and dK).
    if not is_causal or i >= tile_index:
      Qi = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option='zero')
      dOi = tl.load(dOut_block_ptr, boundary_check=(0, 1), padding_option='zero')
      Li = tl.load(L_block_ptr, boundary_check=(0,), padding_option='zero')
      Di = tl.load(D_block_ptr, boundary_check=(0,), padding_option='zero')
      Sij = tl.dot(Qi, KjT, allow_tf32=False)  # KjT is already scaled
      if is_causal and i == tile_index:
        # Interesting tile where we need some masking.
        Sij -= mask
      Pij = tl.exp2((Sij - Li.expand_dims(-1)) * log2e)
      dVj += tl.dot(Pij.to(dtype=dOi.dtype).trans(), dOi, allow_tf32=False)
      dPij = tl.dot(dOi, VjT, allow_tf32=False)
      dSij = Pij * (dPij - Di.expand_dims(-1)) * scale
      dKj += tl.dot(dSij.to(dtype=Qi.dtype).trans(), Qi, allow_tf32=False)
    Q_block_ptr = Q_block_ptr.advance((TILE_SIZE, 0))
    dOut_block_ptr = dOut_block_ptr.advance((TILE_SIZE, 0))
    L_block_ptr = L_block_ptr.advance((TILE_SIZE,))
    D_block_ptr = D_block_ptr.advance((TILE_SIZE,))
  tl.store(
    dK_block_ptr,
    dKj.to(dtype=dK_block_ptr.type.element_ty),
    boundary_check=(0, 1),
  )
  tl.store(
    dV_block_ptr,
    dVj.to(dtype=dK_block_ptr.type.element_ty),
    boundary_check=(0, 1),
  )
  # dQ elements.
  Q_block_ptr = tl.make_block_ptr(
    Q_ptr + batch_index * stride_qb,
    shape=(N, d),
    strides=(stride_qq, stride_qd),
    offsets=(tile_index * TILE_SIZE, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  K_block_ptr = tl.make_block_ptr(
    K_ptr + batch_index * stride_kb,
    shape=(N, d),
    strides=(stride_kk, stride_kd),
    offsets=(0, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  V_block_ptr = tl.make_block_ptr(
    V_ptr + batch_index * stride_vb,
    shape=(N, d),
    strides=(stride_vk, stride_vd),
    offsets=(0, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  dOut_block_ptr = tl.make_block_ptr(
    dOut_ptr + batch_index * stride_ob,
    shape=(N, d),
    strides=(stride_oq, stride_od),
    offsets=(tile_index * TILE_SIZE, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  L_block_ptr = tl.make_block_ptr(
    L_ptr + batch_index * stride_lb,
    shape=(N,),
    strides=(stride_lq,),
    offsets=(tile_index * TILE_SIZE,),
    block_shape=(TILE_SIZE,),
    order=(0,),
  )
  D_block_ptr = tl.make_block_ptr(
    D_ptr + batch_index * stride_db,
    shape=(N,),
    strides=(stride_dq,),
    offsets=(tile_index * TILE_SIZE,),
    block_shape=(TILE_SIZE,),
    order=(0,),
  )
  dQ_block_ptr = tl.make_block_ptr(
    dQ_ptr + batch_index * stride_dqb,
    shape=(N, d),
    strides=(stride_dqk, stride_dqd),
    offsets=(tile_index * TILE_SIZE, 0),
    block_shape=(TILE_SIZE, d),
    order=(1, 0),
  )
  dOi = tl.load(dOut_block_ptr, boundary_check=(0, 1), padding_option='zero')
  Qi = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option='zero') * scale
  Li = tl.load(L_block_ptr, boundary_check=(0,), padding_option='zero').expand_dims(-1)
  Di = tl.load(D_block_ptr, boundary_check=(0,), padding_option='zero').expand_dims(-1)
  dQi = tl.zeros((TILE_SIZE, d), dtype=tl.float32)
  for j in range(tile_index + 1 if is_causal else tl.cdiv(N, TILE_SIZE)):  # not is_causal or tile_index >= j
    Kj = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option='zero')
    Vj = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option='zero')
    Sij = tl.dot(Qi, Kj.trans(), allow_tf32=False)  # * scale is already done
    if is_causal and tile_index == j:
      Sij -= mask
    Pij = tl.exp2((Sij - Li) * log2e)
    dPij = tl.dot(dOi, Vj.trans(), allow_tf32=False)
    dSij = Pij * (dPij - Di) * scale
    dQi += tl.dot(dSij.to(dtype=Kj.dtype), Kj, allow_tf32=False)
    K_block_ptr = K_block_ptr.advance((TILE_SIZE, 0))
    V_block_ptr = V_block_ptr.advance((TILE_SIZE, 0))

  tl.store(
    dQ_block_ptr,
    dQi.to(dtype=dQ_block_ptr.type.element_ty),
    boundary_check=(0, 1),
  )


class FlashAttentionFunc(autograd.Function):
  @staticmethod
  def forward(ctx, Q, K, V, is_causal=False):
    d = Q.size(-1)
    Out = torch.empty_like(V)
    L = torch.empty(V.size()[:-1], device=V.device, dtype=V.dtype)
    n = Q.size(1)
    flash_fwd_kernel[lambda meta: (triton.cdiv(n, meta['TILE_SIZE']), Q.size(0))](
      Q,
      K,
      V,
      Out,
      L,
      stride_qb=Q.stride(0),
      stride_qq=Q.stride(1),
      stride_qd=Q.stride(2),
      stride_kb=K.stride(0),
      stride_kk=K.stride(1),
      stride_kd=K.stride(2),
      stride_vb=V.stride(0),
      stride_vk=V.stride(1),
      stride_vd=V.stride(2),
      stride_ob=Out.stride(0),
      stride_oq=Out.stride(1),
      stride_od=Out.stride(2),
      stride_lb=L.stride(0),
      stride_lq=L.stride(1),
      N=n,
      dtype_size=get_dtype_size(Q.dtype),
      scale=1 / math.sqrt(d),
      d=d,
      # TILE_SIZE is computed via autotune
      is_causal=is_causal,
    )
    ctx.save_for_backward(L, Q, K, V, Out)
    ctx.is_causal = is_causal
    return Out

  @staticmethod
  def backward(ctx, dOut):
    L, Q, K, V, Out = ctx.saved_tensors
    D = (Out * dOut).sum(dim=-1)
    d = Q.size(-1)
    dQ = torch.empty_like(Q)
    dK = torch.empty_like(K)
    dV = torch.empty_like(V)
    n = Q.size(1)
    assert n == K.size(1)
    flash_bwd_kernel[lambda meta: (triton.cdiv(n, meta['TILE_SIZE']), Q.size(0))](
      Q,
      K,
      V,
      dOut,
      L,
      D,
      dQ,
      dK,
      dV,
      stride_qb=Q.stride(0),
      stride_qq=Q.stride(1),
      stride_qd=Q.stride(2),
      stride_kb=K.stride(0),
      stride_kk=K.stride(1),
      stride_kd=K.stride(2),
      stride_vb=V.stride(0),
      stride_vk=V.stride(1),
      stride_vd=V.stride(2),
      stride_ob=dOut.stride(0),
      stride_oq=dOut.stride(1),
      stride_od=dOut.stride(2),
      stride_lb=L.stride(0),
      stride_lq=L.stride(1),
      stride_db=D.stride(0),
      stride_dq=D.stride(1),
      stride_dqb=dQ.stride(0),
      stride_dqk=dQ.stride(1),
      stride_dqd=dQ.stride(2),
      stride_dkb=dK.stride(0),
      stride_dkk=dK.stride(1),
      stride_dkd=dK.stride(2),
      stride_dvb=dV.stride(0),
      stride_dvk=dV.stride(1),
      stride_dvd=dV.stride(2),
      N=n,
      dtype_size=get_dtype_size(Q.dtype),
      scale=1 / math.sqrt(d),
      d=d,
      # TILE_SIZE is computed via autotune
      is_causal=ctx.is_causal,
    )
    return dQ, dK, dV, None
