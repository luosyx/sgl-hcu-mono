"""Fuse DSpark greedy verify metadata and the BF16 Markov draft step."""

import torch

from ....common.device import is_gfx938
from ....common.lightop import aligned_tensor, log_dispatch, native


def accept_greedy(original, *, candidates, target_logits, verify_num_draft_tokens,
                  cutoff_verify_lens=None, fused_argmax=False):
    device = candidates.device
    op, _ = native()
    if (
        is_gfx938(device) and hasattr(op, "dsv41_greedy_verify")
        and candidates.dtype in (torch.int32, torch.int64)
        and aligned_tensor(candidates, candidates.dtype, 2, device)
        and 0 < candidates.shape[0] <= 65535
        and candidates.shape[1] == verify_num_draft_tokens
        and 0 < verify_num_draft_tokens <= 16
        and target_logits.device == device and target_logits.ndim == 2
        and target_logits.shape[0] == candidates.numel()
        and (
            cutoff_verify_lens is None or (
                cutoff_verify_lens.dtype in (torch.int32, torch.int64)
                and aligned_tensor(cutoff_verify_lens, cutoff_verify_lens.dtype, 1, device)
                and cutoff_verify_lens.shape == (candidates.shape[0],)
            )
        )
    ):
        from sglang.kernels.ops.speculative.dspark.dspark_accept import _row_argmax

        predicted = _row_argmax(target_logits, fused=fused_argmax).view_as(candidates)
        result = op.dsv41_greedy_verify(candidates, predicted, cutoff_verify_lens)
        log_dispatch("DSpark", "dsv41_greedy_verify", device.index)
        return result

    return original(
        candidates=candidates, target_logits=target_logits,
        verify_num_draft_tokens=verify_num_draft_tokens,
        cutoff_verify_lens=cutoff_verify_lens, fused_argmax=fused_argmax,
    )


def draft_step(original, markov_head, prev_tokens, base_logits, *, hidden_states,
               state, temperatures, noise, step, logits_out):
    device = base_logits.device
    op, _ = native()
    if (
        logits_out is None and is_gfx938(device)
        and hasattr(op, "markov_greedy_argmax")
        and getattr(markov_head, "_is_dsv41", False)
        and getattr(markov_head, "_opt_markov_w2_bf16", False)
        and getattr(markov_head, "_tp_shard", None) is None
        and markov_head.vocab_shard is None
        and base_logits.dtype == torch.float32 and base_logits.ndim == 2
        and 0 < base_logits.shape[0] <= 4 and base_logits.stride(1) == 1
        and base_logits.stride(0) >= base_logits.shape[1]
        and prev_tokens.shape == (base_logits.shape[0],) and prev_tokens.device == device
        and (prev_tokens.numel() != 1 or markov_head.greedy_w2_weight() is None)
    ):
        projection = markov_head.markov_w2
        weight = projection.weight
        if (
            getattr(projection, "quant_method", None) is None
            and aligned_tensor(weight, torch.bfloat16, 2, device)
            and weight.shape == (base_logits.shape[1], 256)
            and weight.data_ptr() % 16 == 0
        ):
            latent = markov_head.get_prev_embeddings(prev_tokens)
            if (
                aligned_tensor(latent, torch.bfloat16, 2, device)
                and latent.shape == (base_logits.shape[0], 256)
            ):
                tokens = op.markov_greedy_argmax(latent, weight, base_logits)
                log_dispatch("DSpark", "markov_greedy_argmax", device.index)
                return tokens, state

    return original(
        markov_head, prev_tokens, base_logits, hidden_states=hidden_states,
        state=state, temperatures=temperatures, noise=noise, step=step,
        logits_out=logits_out,
    )
