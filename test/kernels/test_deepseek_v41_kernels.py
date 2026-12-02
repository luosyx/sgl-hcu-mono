"""Community K1 and K2/FFN assertions for the adapted sub-operations."""

from deepseek_v41.check_engram_prefetch import test_replay_prefetches_each_layers_current_indices
from deepseek_v41.check_ffn import test_router as test_ffn_router
from deepseek_v41.check_k1 import test_compressed_kv_bytes as test_k1_compressed_kv_bytes
from deepseek_v41.check_markov import test_markov_greedy as test_markov_greedy
from deepseek_v41.check_mhc_boundary import test_dsv41_mhc_post_norm_graph
from deepseek_v41.check_k1 import test_mhc_mix as test_k1_mhc_mix
