import os

os.environ["XLA_FLAGS"] = (
    "--xla_gpu_enable_triton_gemm=false "
    "--xla_gpu_enable_cublaslt=true "
    "--xla_gpu_cublas_fallback=true "
    "--xla_gpu_enable_command_buffer="
)
os.environ["JAX_TRACEBACK_FILTERING"] = "off"

import argparse
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import train_state
from functools import partial
import time
import math
import orbax.checkpoint as ocp
import glob

from dataloader import load_sparse_dataset
from dataloader import SparseInMemoryDataLoader
from dataloader import prefetch
from architecture import ShatranjNet

# Defaults for the loss weights; override at runtime with --value-weight /
# --q-weight. Everything that calls compute_loss without weights
# (validation.py, benchmark_train.py) keeps using these.
DEFAULT_VALUE_WEIGHT = 1.0  # Scales Value loss against Policy loss
DEFAULT_Q_WEIGHT = 48.0     # Q (MCTS value MSE) relative to WDL cross-entropy


def loss_components(params, apply_fn, batch):
    """Unweighted (policy CE, WDL CE, Q MSE) scalars."""
    halfmoves = batch['halfmoves'].squeeze(-1).astype(jnp.int32)
    policy_logits, value_logits = apply_fn({'params': params}, batch['boards'], halfmoves)
    
    # 1. Masked Policy Loss (Cross Entropy)
    batch_size = policy_logits.shape[0]
    flat_policy_logits = policy_logits.reshape((batch_size, 4096))
    MIN_LOGIT = -1e9
    masked_logits = jnp.where(batch['legal_mask'], flat_policy_logits, MIN_LOGIT)
    sample_policy_loss = optax.softmax_cross_entropy(masked_logits, batch['target_pi'])
    policy_mask = (batch['target_pi'].sum(axis=-1) > 0.5).astype(jnp.float32)
    valid_positions = jnp.maximum(policy_mask.sum(), 1.0)
    policy_loss = (sample_policy_loss * policy_mask).sum() / valid_positions

    # 2. Value Loss A: Ground Truth WDL (Cross Entropy)
    z = batch['target_z'].squeeze(-1)
    wdl_indices = jnp.where(z > 0.5, 0, jnp.where(z > -0.5, 1, 2))
    wdl_targets = jax.nn.one_hot(wdl_indices, 3) 
    wdl_loss = optax.softmax_cross_entropy(value_logits, wdl_targets).mean()

    # 3. Value Loss B: MCTS Q-Value (Mean Squared Error)
    # Convert value logits to probabilities to calculate Expected Value
    wdl_probs = jax.nn.softmax(value_logits, axis=-1)
    
    # E[v] = P(Win) - P(Loss)
    expected_value = wdl_probs[:, 0] - wdl_probs[:, 2]
    q_target = batch['target_q'].squeeze(-1)
    
    q_mse_loss = jnp.square(expected_value - q_target).mean()
    return policy_loss, wdl_loss, q_mse_loss


def compute_loss(params, apply_fn, batch,
                 value_weight=DEFAULT_VALUE_WEIGHT, q_weight=DEFAULT_Q_WEIGHT):
    policy_loss, wdl_loss, q_mse_loss = loss_components(params, apply_fn, batch)

    # Blend the WDL cross-entropy with the Q MSE, then scale the whole value
    # loss against policy. The logged "Val" is the blended value loss before
    # value_weight, so it stays comparable across --value-weight settings.
    combined_value_loss = wdl_loss + (q_weight * q_mse_loss)
    total_loss = policy_loss + (value_weight * combined_value_loss)

    return total_loss, (policy_loss, combined_value_loss, wdl_loss, q_mse_loss)


def _tree_dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in
               zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def make_grad_stats(apply_fn):
    """Per-loss-term gradient diagnostics for one batch.

    One forward pass and three backward passes (vjp), each term scaled by the
    weight it actually carries in the total loss, so the numbers describe the
    update the optimiser sees:
      norm[i]   L2 norm of the weighted gradient of term i (policy, wdl, q)
      share[i]  <g_i, g_total> / |g_total|^2 -- the fraction of the total
                update direction term i supplies (sums to 1; negative means it
                pushes against the total)
      cos[i,j]  cosine between terms (conflict where negative)
      total     |g_total| before clipping (train.py clips at 1.0)
    """
    @jax.jit
    def stats(params, batch, value_weight, q_weight):
        _, vjp = jax.vjp(lambda p: loss_components(p, apply_fn, batch), params)
        one = jnp.float32(1.0)
        zero = jnp.float32(0.0)
        g_pol, = vjp((one, zero, zero))
        g_wdl, = vjp((zero, value_weight * one, zero))
        g_q, = vjp((zero, zero, value_weight * q_weight * one))
        gs = (g_pol, g_wdl, g_q)
        g_tot = jax.tree_util.tree_map(lambda a, b, c: a + b + c, *gs)
        tot_sq = _tree_dot(g_tot, g_tot)
        norms = jnp.stack([jnp.sqrt(_tree_dot(g, g)) for g in gs])
        share = jnp.stack([_tree_dot(g, g_tot) for g in gs]) / jnp.maximum(tot_sq, 1e-20)
        eps = 1e-20
        cos = jnp.stack([
            _tree_dot(g_pol, g_wdl) / jnp.maximum(norms[0] * norms[1], eps),
            _tree_dot(g_pol, g_q) / jnp.maximum(norms[0] * norms[2], eps),
            _tree_dot(g_wdl, g_q) / jnp.maximum(norms[1] * norms[2], eps),
        ])
        return jnp.sqrt(tot_sq), norms, share, cos
    return stats

# --- 2. The JIT-Compiled Training Step ---
# donate_argnums=(0,) lets XLA write the updated params and Adam moments into
# the buffers they arrived in, instead of allocating a fresh set every step.
# Safe because the caller always rebinds `state` to the return value and never
# reuses the one it passed in.
@partial(jax.jit, donate_argnums=(0,))
def train_step(state, batch, value_weight, q_weight):
    """
    Calculates gradients and updates the weights. @jax.jit makes this lightning fast.
    """
    # jax.value_and_grad computes both the loss and the gradients of the params
    # has_aux=True tells JAX that compute_loss returns a tuple, and to only differentiate the first item
    grad_fn = jax.value_and_grad(compute_loss, has_aux=True)

    # The weights are traced scalars, so changing them never recompiles.
    (loss, (p_loss, v_loss, wdl_loss, q_loss)), grads = grad_fn(
        state.params, state.apply_fn, batch, value_weight, q_weight)

    # Apply gradients using the optimizer to get the new state
    state = state.apply_gradients(grads=grads)

    return state, loss, p_loss, v_loss, wdl_loss, q_loss

# --- 3. The Main Training Engine ---
def train(checkpoint_manager, visit_temperature=1.0,
          value_weight=DEFAULT_VALUE_WEIGHT, q_weight=DEFAULT_Q_WEIGHT,
          grad_stats_every=100):
    print("Initializing ShatranjNet Training...")
    print(f"Visit temperature: {visit_temperature}")
    print(f"Loss weights: value_weight={value_weight}, q_weight={q_weight} "
          f"(total = policy + value_weight * (WDL + q_weight * Q))")
    vw = jnp.float32(value_weight)
    qw = jnp.float32(q_weight)
    
    # 1. Standard Initialization
    key = jax.random.PRNGKey(42)
    key, init_key = jax.random.split(key)
    model = ShatranjNet()
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=1e-4, weight_decay=1e-4)
    )
    
    dummy_boards = jnp.zeros((1, 64), dtype=jnp.int32)
    dummy_halfmoves = jnp.zeros((1,), dtype=jnp.int32)
    variables = model.init(init_key, dummy_boards, dummy_halfmoves)
    
    state = train_state.TrainState.create(
        apply_fn=model.apply,
        params=variables['params'],
        tx=optimizer,
    )
    
    print(f"Model parameters: {sum(x.size for x in jax.tree_util.tree_leaves(state.params)):,}")
    
    latest_step = checkpoint_manager.latest_step()
    if latest_step is not None:
        print("Weight sum BEFORE load:", jnp.sum(jax.tree_util.tree_leaves(state.params)[0]))
    
        print(f"Resuming from global step {latest_step}...")
        restored = checkpoint_manager.restore(
            latest_step,
            args=ocp.args.Composite(state=ocp.args.StandardRestore(state))
        )
        state = restored['state']
        global_offset = latest_step
        
        print("Weight sum AFTER load:", jnp.sum(jax.tree_util.tree_leaves(state.params)[0]))
    else:
        print("No checkpoint found. Starting fresh.")
        global_offset = 0
    
    print("Starting Training Loop...\n")
    
    # Load files
    data_files = glob.glob("*.data")
    full_dataset = load_sparse_dataset(data_files)
    dataloader = SparseInMemoryDataLoader(
        dataset_dict=full_dataset,
        batch_size=284,
        visit_temperature=visit_temperature
    )
    
    # --- DIAGNOSTIC CHECK ---
    # Get one single batch to test the network BEFORE the optimizer touches it
    test_iterator = dataloader.get_batches()
    test_batch = next(test_iterator)
    
    # Check the data integrity
    print("--- DATA INTEGRITY CHECK ---")
    print(f"Boards shape: {test_batch['boards'].shape}, Sum: {test_batch['boards'].sum()}")
    print(f"Target PI shape: {test_batch['target_pi'].shape}, Sum: {test_batch['target_pi'].sum()}")
    print(f"Target Z shape: {test_batch['target_z'].shape}, Sum: {test_batch['target_z'].sum()}")
    
    # Check the true checkpoint loss
    init_loss, (init_p, init_v, init_wdl, init_q) = compute_loss(
        state.params, state.apply_fn, test_batch, vw, qw)
    print("\n--- PRE-TRAIN LOSS CHECK ---")
    print(f"True Checkpoint Loss: {init_loss:.4f} [Pol: {init_p:.4f} | Val: {init_v:.4f} (WDL: {init_wdl:.4f}, Q: {init_q:.4f})]")
    print("----------------------------\n")
    
    # Reset dataloader so we don't skip this batch
    dataloader = SparseInMemoryDataLoader(
        dataset_dict=full_dataset,
        batch_size=284,
        visit_temperature=visit_temperature
    )
    
    grad_stats = make_grad_stats(state.apply_fn) if grad_stats_every > 0 else None
    batches = 300000
    local_step = 0
    start_time = time.time()
        
    # Batch assembly is pure numpy and takes real time (a Python loop over every
    # sample, plus ~6 MB of zeroed dense targets). Run it on a background thread
    # so it overlaps the GPU step instead of sitting between two of them.
    for batch in prefetch(dataloader.get_batches(), depth=3):
        # Checked on the host with numpy, and only when we are about to
        # synchronise anyway. `jnp.isnan(...).any()` in a Python `if` forces a
        # device->host sync *before* train_step is even dispatched, which alone
        # serialises the whole loop.
        if local_step % 100 == 0:
            if np.isnan(batch['target_pi']).any() or np.isnan(batch['target_z']).any():
                print(f"CRITICAL: NaN found in data at step {local_step}!")
                break

        state, loss, p_loss, v_loss, wdl_loss, q_loss = train_step(state, batch, vw, qw)
        # `state` was donated; the stats below must use the *new* params.

        local_step += 1

        # Block only here. JAX dispatches asynchronously, so blocking every step
        # stops the host from queueing the next one while the GPU is busy —
        # every batch then costs host time + device time instead of the larger
        # of the two.
        if local_step % 100 == 0:
            loss.block_until_ready()
            elapsed = time.time() - start_time
            print(f"Step {local_step:04d} | Total: {loss:.4f} "
                  f"[Pol: {p_loss:.4f} | Val: {v_loss:.4f} (WDL: {wdl_loss:.4f}, Q: {q_loss:.4f})] "
                  f"| Time: {elapsed:.2f}s")
            if grad_stats is not None and local_step % grad_stats_every == 0:
                total, norms, share, cos = jax.device_get(
                    grad_stats(state.params, batch, vw, qw))
                print(f"  Grad | |g| {total:.3f} (clip 1.0) "
                      f"| norm pol/wdl/q {norms[0]:.3f}/{norms[1]:.3f}/{norms[2]:.3f} "
                      f"| share pol/wdl/q {share[0]:.2f}/{share[1]:.2f}/{share[2]:.2f} "
                      f"| cos pol-wdl {cos[0]:+.2f} pol-q {cos[1]:+.2f} wdl-q {cos[2]:+.2f}")
            start_time = time.time()

        if local_step == batches:
            break

    print(f"Saving checkpoint for epoch {global_offset + 1}...")
    checkpoint_manager.save(
        step=global_offset + 1,
        args=ocp.args.Composite(
            state=ocp.args.StandardSave(state)
        )
    )

    checkpoint_manager.wait_until_finished()

    print("\nTraining complete!")
    return state

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Shatranj Zer0.")
    # Positional argument that defaults to your current hardcoded path
    parser.add_argument(
        "run_dir", 
        nargs="?", 
        default="./sz0_run2", 
        help="Path to the checkpoint directory for this training run (default: ./sz0_test_value)"
    )
    parser.add_argument(
        "--visit-temperature",
        type=float,
        default=1.0,
        help="Temperature applied to MCTS visit policy targets before training (default: 1.0)"
    )
    parser.add_argument(
        "--value-weight", type=float, default=DEFAULT_VALUE_WEIGHT,
        help=f"Scale of the whole value loss vs policy (default: {DEFAULT_VALUE_WEIGHT})"
    )
    parser.add_argument(
        "--q-weight", type=float, default=DEFAULT_Q_WEIGHT,
        help=f"Weight of the Q-MSE term relative to WDL cross-entropy (default: {DEFAULT_Q_WEIGHT})"
    )
    parser.add_argument(
        "--grad-stats-every", type=int, default=100,
        help="Every N steps (at log points) print per-term gradient norms, "
             "update share and cosines; 0 disables (default: 100)"
    )
    args = parser.parse_args()

    if not math.isfinite(args.visit_temperature) or args.visit_temperature < 0:
        parser.error("--visit-temperature must be finite and non-negative")
    for name in ("value_weight", "q_weight"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and non-negative")
    if args.grad_stats_every < 0 or (args.grad_stats_every and args.grad_stats_every % 100):
        parser.error("--grad-stats-every must be 0 or a multiple of 100 (the log interval)")

    # Create an absolute path for your checkpoints using the argument
    ckpt_dir = os.path.abspath(args.run_dir)
    print(f"Initializing checkpoint manager at: {ckpt_dir}")
    
    options = ocp.CheckpointManagerOptions(max_to_keep=None, create=True)
    checkpoint_manager = ocp.CheckpointManager(
        ckpt_dir, 
        options=options, 
        item_names=('state',)
    )
    
    final_state = train(checkpoint_manager, visit_temperature=args.visit_temperature,
                        value_weight=args.value_weight, q_weight=args.q_weight,
                        grad_stats_every=args.grad_stats_every)
