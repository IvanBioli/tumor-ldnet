"""LDNet training loop: Adam, then quasi-Newton (BFGS, SSBroyden) phases.

The quasi-Newton solvers come from the Optimistix fork used for the paper
(``SSBroyden`` and the ``Zoom`` line search are not in upstream Optimistix).
A phase counts *accepted* steps, so ``iters`` is the number of parameter
updates. The parameters after the last phase are kept (``keep: last``).

Losses are logged every ``log_every`` iterations to ``train_log.csv`` and the
current parameters are saved every ``save_every`` iterations to
``checkpoint.npz``.
"""

from __future__ import annotations

import csv
import time
from collections import deque
from pathlib import Path

import equinox as eqx
import jax
import jax.flatten_util  # noqa: F401  (registers jax.flatten_util)
import jax.numpy as jnp
import optax
import optimistix

from ..io import save_params


class Trainer:
    """Optimize ``params`` for ``loss_train``; ``loss_valid`` is only logged."""

    def __init__(
        self,
        params,
        loss_train,
        loss_valid,
        out_dir=None,
        log_every=10,
        save_every=100,
        jit=False,
    ):
        self.params = params
        self.train_loss_fn = loss_train
        self.valid_loss_fn = loss_valid
        self.train_loss_and_grad_fn = jax.value_and_grad(loss_train)
        if jit:
            self.train_loss_fn = jax.jit(self.train_loss_fn)
            self.valid_loss_fn = jax.jit(self.valid_loss_fn)
            self.train_loss_and_grad_fn = jax.jit(self.train_loss_and_grad_fn)
        self.log_every = log_every
        self.save_every = save_every
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.iteration = 0
        self.iterations_history = []
        self.loss_train_history = []
        self.loss_valid_history = []
        self._t_last = time.time()
        self._log_path = None
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = self.out_dir / "train_log.csv"
            if not self._log_path.exists():
                with open(self._log_path, "w", newline="") as f:
                    csv.writer(f).writerow(
                        ["iteration", "phase", "loss_train", "loss_valid", "seconds"]
                    )
        self.phase = ""

    # Bookkeeping -----------------------------------------------------------
    def _record_iteration(self, train_loss=None):
        logged = None
        if self.iteration % self.log_every == 0:
            train_loss = float(
                self.train_loss_fn(self.params) if train_loss is None else train_loss
            )
            valid_loss = float(self.valid_loss_fn(self.params))
            self.iterations_history.append(self.iteration)
            self.loss_train_history.append(train_loss)
            self.loss_valid_history.append(valid_loss)
            now = time.time()
            elapsed, self._t_last = now - self._t_last, now
            print(
                f"[{self.phase}] iteration {self.iteration:5d}  train {train_loss:.3e}  "
                f"valid {valid_loss:.3e}  ({elapsed:.1f}s)",
                flush=True,
            )
            if self._log_path is not None:
                with open(self._log_path, "a", newline="") as f:
                    csv.writer(f).writerow(
                        [
                            self.iteration,
                            self.phase,
                            train_loss,
                            valid_loss,
                            f"{elapsed:.3f}",
                        ]
                    )
            logged = train_loss
        if self.out_dir is not None and self.iteration % self.save_every == 0:
            save_params(self.out_dir / "checkpoint.npz", self.params)
        self.iteration += 1
        return logged

    # Phases ----------------------------------------------------------------
    def adam(self, num_epochs, learning_rate, end_learning_rate=None):
        """Full-batch Adam; cosine decay to ``end_learning_rate`` if given."""
        self.phase = "adam"
        if end_learning_rate is not None and end_learning_rate < learning_rate:
            schedule = optax.cosine_decay_schedule(
                init_value=learning_rate,
                decay_steps=num_epochs,
                alpha=end_learning_rate / learning_rate,
            )
            optimizer = optax.adam(schedule)
        else:
            optimizer = optax.adam(learning_rate)
        opt_state = optimizer.init(self.params)

        @jax.jit
        def apply_update(params, grads, opt_state):
            updates, opt_state = optimizer.update(grads, opt_state)
            return optax.apply_updates(params, updates), opt_state

        self._record_iteration()
        for _ in range(num_epochs):
            loss, grads = self.train_loss_and_grad_fn(self.params)
            self.params, opt_state = apply_update(self.params, grads, opt_state)
            self._record_iteration(train_loss=loss)

    def quasi_newton(
        self,
        kind,
        num_epochs,
        rtol=0.0,
        atol=0.0,
        jit_step=False,
        patience=0,
        rel_tol=1e-6,
        max_seconds_per_iter=None,
    ):
        """BFGS or SSBroyden with the Zoom line search.

        Runs ``num_epochs`` accepted steps unless the solver converges
        (``rtol``, ``atol``; 0 disables), the relative improvement over the
        last ``patience`` steps drops below ``rel_tol`` (``patience=0``
        disables), or one step exceeds ``max_seconds_per_iter`` (``None``
        disables).
        """
        self.phase = kind
        search = optimistix.Zoom(initial_guess_strategy="increase")
        solver_cls = {"bfgs": optimistix.BFGS, "ssbroyden": optimistix.SSBroyden}[kind]
        solver = solver_cls(rtol=rtol, atol=atol, search=search)

        flat_params, unravel_fn = jax.flatten_util.ravel_pytree(self.params)

        def loss_optimistix(flat, args):
            return self.train_loss_fn(unravel_fn(flat)), None

        args, options, tags = None, {}, frozenset()
        f_struct = jax.ShapeDtypeStruct((), flat_params.dtype)
        step = eqx.Partial(
            solver.step, fn=loss_optimistix, args=args, options=options, tags=tags
        )
        terminate = eqx.Partial(
            solver.terminate, fn=loss_optimistix, args=args, options=options, tags=tags
        )
        if jit_step:
            step, terminate = eqx.filter_jit(step), eqx.filter_jit(terminate)

        state = solver.init(
            loss_optimistix, flat_params, args, options, f_struct, None, tags
        )
        done, result = terminate(y=flat_params, state=state)
        # Warm-up compilation (two steps on throw-away copies).
        p_dummy, state_dummy, _ = step(y=flat_params, state=state)
        terminate(y=p_dummy, state=state_dummy)
        p_dummy, state_dummy, _ = step(y=p_dummy, state=state_dummy)
        terminate(y=p_dummy, state=state_dummy)

        iter_count, aux, params = 0, None, flat_params
        window = deque(maxlen=patience + 1) if patience > 0 else None
        self._record_iteration()
        while not done:
            old_params = params
            t0 = time.time()
            params, state, aux = step(y=params, state=state)
            done, result = terminate(y=params, state=state)
            done.block_until_ready()
            params.block_until_ready()
            seconds = time.time() - t0
            accepted = getattr(getattr(state, "search_state", None), "accepted", True)
            if accepted:
                iter_count += 1
                if jnp.any(jnp.isnan(params)):
                    print("NaN in the parameters: reverting to the previous iterate.")
                    params = old_params
                    break
                self.params = unravel_fn(params)
                logged = self._record_iteration()
                if window is not None:
                    current = (
                        logged
                        if logged is not None
                        else float(self.train_loss_fn(self.params))
                    )
                    if len(window) == window.maxlen:
                        ref = window[0]
                        if (ref - current) / max(abs(ref), 1e-30) < rel_tol:
                            print(
                                f"Early stopping after {iter_count} steps (patience {patience})."
                            )
                            break
                    window.append(current)
                if max_seconds_per_iter is not None and seconds > max_seconds_per_iter:
                    print(f"Stopping: step {iter_count} took {seconds:.0f}s.")
                    break
            if iter_count >= num_epochs:
                done = True
        if result != optimistix.RESULTS.successful:
            print(f"Solver finished with status: {result}")
        params, _, _ = solver.postprocess(
            loss_optimistix, params, aux, args, options, state, tags, result
        )
        self.params = unravel_fn(params)
        print(
            f"[{kind}] {iter_count} steps, final loss {float(self.train_loss_fn(self.params)):.4e}"
        )
        return iter_count

    def run_phases(self, phases):
        """Run the configured phases (``config.Phase`` list) in order."""
        counts = []
        for ph in phases:
            if ph.kind == "adam":
                self.adam(ph.iters, ph.lr, ph.lr_end)
                counts.append(ph.iters)
            else:
                counts.append(
                    self.quasi_newton(
                        ph.kind,
                        ph.iters,
                        rtol=ph.solver_rtol,
                        atol=ph.solver_atol,
                        jit_step=ph.jit_step,
                        patience=ph.patience,
                        rel_tol=ph.rel_tol,
                        max_seconds_per_iter=ph.max_seconds_per_iter,
                    )
                )
        return counts
