"""TGPO (Meng & Fan), re-implemented after the official code (github.com/mengyuest/TGPO, tgpo/training.py, networks.py):
augmented state with reach flags (0 / 1 entered at the entry time / 2 still in at the exit time) and invariant flags
(+1 / -1, latched when the predicate is below SAFE_THRES within the invariant's window), dense reward, PPO with an MLP actor-critic,
discrete Metropolis-Hastings over the time variables and an elite buffer ranked by the STL score.
The same file in every configuration; TGPO/task.py holds the configuration's own setup and decomposition."""
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.linen.initializers import orthogonal, constant
import optax

SAFE_THRES = 0.05
HP = dict(num_envs=512, hiddens=(512, 512, 512), lr=3e-4, lr_decay_factor=0.1, update_epochs=4, num_minibatches=32, gamma=0.99,
          gae_lambda=0.95, clip_eps=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, reward_dist=0.5, progress_baseline=0.5,
          progress_gap_penalty=1.0, progress_reward=20.0, success_reward=20.0, inv_penalty=-3.5, u_penalty=-1.0, stl_reward=1.0,
          mcmc_steps=500, mcmc_warmup=200, mcmc_prob=0.5, n_top_tvars=102, test_tries=10, test_mcmc_prob=0.0)


# ---------------- decomposition of the STL, as the official code does it (find_stl_tvars) ----------------
class Spec:
    """- a time variable (integer RL step) for each F and U operator, within the operator's window;
    - reach subgoals, checked only at their entry and exit time (exit = entry for a reach, entry + hold for F G, a fixed window
      for a region G such as the final lane keeping);
    - invariants, each with a window [start, end] that may start or end at a time variable (the left operand of U holds on
      [0, t_U]).
    Times are A @ tvars + b."""

    def __init__(self, T, tvar_names, tvar_lo, tvar_hi, reach_names, entry, exit_, inv_names, w_start, w_end, ap_fn):
        self.T = T
        self.tvar_names, self.reach_names, self.inv_names = list(tvar_names), list(reach_names), list(inv_names)
        self.n_tvar, self.n_reach, self.n_inv = len(tvar_names), len(reach_names), len(inv_names)
        self.tvar_lo, self.tvar_hi = jnp.array(tvar_lo, jnp.float32), jnp.array(tvar_hi, jnp.float32)
        (self.EA, self.Eb), (self.XA, self.Xb) = entry, exit_
        (self.SA, self.Sb), (self.WA, self.Wb) = w_start, w_end
        self.ap_fn = ap_fn          # (phys (4,), step k) -> (n_reach + n_inv,) predicate values, > 0 = satisfied

    def times(self, tv):
        return self.EA @ tv + self.Eb, self.XA @ tv + self.Xb, self.SA @ tv + self.Sb, self.WA @ tv + self.Wb

    def describe(self):
        def expr(A, b, i):
            terms = [f"{self.tvar_names[j]}" + (f"*{A[i, j]:g}" if A[i, j] != 1 else "") for j in range(self.n_tvar) if A[i, j] != 0]
            return " + ".join(terms + ([f"{b[i]:g}"] if b[i] != 0 or not terms else []))
        EA, Eb, XA, Xb, SA, Sb, WA, Wb = map(np.asarray, (self.EA, self.Eb, self.XA, self.Xb, self.SA, self.Sb, self.WA, self.Wb))
        return {"T": self.T,
                "time_variables": {n: [int(lo), int(hi)] for n, lo, hi in zip(self.tvar_names, np.asarray(self.tvar_lo), np.asarray(self.tvar_hi))},
                "subgoals": {n: {"entry": expr(EA, Eb, i), "exit": expr(XA, Xb, i)} for i, n in enumerate(self.reach_names)},
                "invariants": {n: [expr(SA, Sb, i), expr(WA, Wb, i)] for i, n in enumerate(self.inv_names)}}


class Builder:
    """collects time variables, subgoals and invariants with linear time expressions (tvar index or None, constant)"""

    def __init__(self, T):
        self.T, self.tv, self.reach, self.inv = T, [], [], []

    def tvar(self, name, lo, hi):
        self.tv.append((name, int(round(lo)), min(int(round(hi)), self.T - 1)))   # the STL samples are steps 0 .. T-1
        return len(self.tv) - 1

    def subgoal(self, name, entry, exit_):
        self.reach.append((name, entry, exit_))

    def invariant(self, name, start, end):
        self.inv.append((name, start, end))

    def build(self, ap_fn):
        n = len(self.tv)

        def mats(exprs):
            A, b = np.zeros((len(exprs), n), np.float32), np.zeros(len(exprs), np.float32)
            for i, (j, c) in enumerate(exprs):
                if j is not None:
                    A[i, j] = 1.0
                b[i] = c
            return jnp.array(A), jnp.array(b)
        return Spec(self.T, [t[0] for t in self.tv], [t[1] for t in self.tv], [t[2] for t in self.tv], [r[0] for r in self.reach],
                    mats([r[1] for r in self.reach]), mats([r[2] for r in self.reach]), [v[0] for v in self.inv],
                    mats([v[1] for v in self.inv]), mats([v[2] for v in self.inv]), ap_fn)


class TGPOCore:
    def __init__(self, spec, dynamics_step):
        self.spec, self.dynamics_step = spec, dynamics_step   # dynamics_step(phys, action in [-1, 1]) -> next phys (training)
        s = spec
        self.obs_dim = 4 + s.n_tvar + 1 + 4 + s.n_reach + s.n_inv

    # ---------------- augmented state (one environment; vmapped by the callers) ----------------
    def _flags(self, flag, held, phys, t, tv):
        s = self.spec
        ap = s.ap_fn(phys, t)
        ar, ai = ap[:s.n_reach], ap[s.n_reach:]
        entry, exit_, w0, w1 = s.times(tv)
        flag = jnp.where((ar > 0) & (t == entry), 1.0, flag)
        flag = jnp.where((ar > 0) & (t == exit_), (flag == 1.0) * 2.0, flag)
        held = jnp.where((ai < SAFE_THRES) & (t >= w0) & (t <= w1), -1.0, held)
        return flag, held, ap

    def _progress(self, flag, tv):
        entry, exit_, _, _ = self.spec.times(tv)
        by_exit, by_entry = jnp.argsort(exit_, stable=True), jnp.argsort(entry, stable=True)
        pg_end = jnp.sum(jnp.cumprod(flag[by_exit] == 2.0))
        pg = jnp.sum(jnp.cumprod(flag[by_entry] >= 1.0))
        return pg.astype(jnp.float32), pg_end.astype(jnp.float32), by_exit

    def reset(self, phys, tv):
        s = self.spec
        flag, held, _ = self._flags(jnp.zeros(s.n_reach), jnp.ones(s.n_inv), phys, 0.0, tv)
        pg, pg_end, _ = self._progress(flag, tv)
        return dict(phys=phys, t=jnp.float32(0.0), tv=tv, flag=flag, held=held, pg=pg, pg_end=pg_end, pg_prev=pg, pg_end_prev=pg_end)

    def obs(self, st):
        s = self.spec
        phys = st["phys"].at[2].set((st["phys"][2] + jnp.pi) % (2 * jnp.pi) - jnp.pi)
        return jnp.concatenate([phys, st["tv"] / s.T, st["t"][None] / s.T,
                                jnp.stack([st["pg"], st["pg_prev"], st["pg_end"], st["pg_end_prev"]]), st["flag"], st["held"]])

    def advance(self, st, next_phys, raw_action):
        """logic and reward of one RL step to next_phys (the state after the step); the STL score is added by the caller"""
        new, terms = self.advance_terms(st, next_phys, raw_action)
        return new, sum(terms.values())

    def advance_terms(self, st, next_phys, raw_action):
        s = self.spec
        t = st["t"] + 1.0
        flag, held, ap = self._flags(st["flag"], st["held"], next_phys, t, st["tv"])
        pg, pg_end, by_exit = self._progress(flag, st["tv"])
        target = by_exit[jnp.minimum(st["pg_end"], s.n_reach - 1).astype(jnp.int32)]
        r_dist = ap[target] * HP["reward_dist"]
        r_prog = (pg_end - s.n_reach * HP["progress_baseline"]) * HP["progress_gap_penalty"] + jnp.where(pg_end > st["pg_end"], HP["progress_reward"], 0.0)
        r_inv = jnp.where(jnp.min(held) < 0, HP["inv_penalty"], 0.0)
        r_succ = jnp.where((t == s.T) & (st["pg_end"] == s.n_reach) & (jnp.min(held) > 0), HP["success_reward"], 0.0)
        r_u = jnp.where(jnp.max(jnp.abs(raw_action)) > 1.0, HP["u_penalty"], 0.0)
        new = dict(phys=next_phys, t=t, tv=st["tv"], flag=flag, held=held, pg=pg, pg_end=pg_end, pg_prev=st["pg"], pg_end_prev=st["pg_end"])
        return new, dict(dist=r_dist, progress=r_prog, invariant=r_inv, success=r_succ, control=r_u)

    def env_step(self, st, raw_action):
        return self.advance(st, self.dynamics_step(st["phys"], jnp.clip(raw_action, -1.0, 1.0)), raw_action)

    # ---------------- time variables ----------------
    def uniform_tvars(self, key, n):
        s = self.spec
        return jnp.floor(jax.random.uniform(key, (n, s.n_tvar), minval=s.tvar_lo, maxval=jnp.maximum(s.tvar_hi, s.tvar_lo + 1e-3)))

    def mcmc(self, net, params, key, phys0, tv0):
        """discrete Metropolis-Hastings on exp(critic): +-1 on one random time variable, clipped to its range; per chain the best
        post-warm-up sample by critic value"""
        s, n = self.spec, phys0.shape[0]
        value = lambda tv: net.apply(params, jax.vmap(self.obs)(jax.vmap(self.reset)(phys0, tv)))[2]

        def body(carry, k):
            tv, v = carry
            k1, k2, k3 = jax.random.split(k, 3)
            j = jax.random.randint(k1, (n,), 0, s.n_tvar)
            move = jax.random.choice(k2, jnp.array([-1.0, 1.0]), (n,))
            prop = jnp.clip(tv.at[jnp.arange(n), j].add(move), s.tvar_lo, s.tvar_hi)
            vn = value(prop)
            acc = jnp.log(jax.random.uniform(k3, (n,))) < vn - v
            tv, v = jnp.where(acc[:, None], prop, tv), jnp.where(acc, vn, v)
            return (tv, v), (tv, v)
        _, (h_tv, h_v) = jax.lax.scan(body, (tv0, value(tv0)), jax.random.split(key, HP["mcmc_steps"]))
        h_tv, h_v = h_tv[HP["mcmc_warmup"]:], h_v[HP["mcmc_warmup"]:]
        best = jnp.argmax(h_v, axis=0)
        return h_tv[best, jnp.arange(n)], h_v[best, jnp.arange(n)]


class ActorCritic(nn.Module):
    """separate actor and critic MLPs; Gaussian policy with a state-independent learnable log-std, no squashing"""
    action_dim: int = 2
    hiddens: tuple = HP["hiddens"]

    @nn.compact
    def __call__(self, x):
        a = x
        for h in self.hiddens:
            a = nn.relu(nn.Dense(h, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(a))
        mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.1), bias_init=constant(0.0))(a)
        log_std = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        c = x
        for h in self.hiddens:
            c = nn.relu(nn.Dense(h, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(c))
        v = nn.Dense(1, kernel_init=orthogonal(0.0), bias_init=constant(0.0))(c)
        return mean, jnp.broadcast_to(log_std, mean.shape), v[..., 0]


def gaussian_logp(x, mean, log_std):
    return jnp.sum(-0.5 * ((x - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


def make_optimizer(iterations):
    per_iter = HP["num_minibatches"] * HP["update_epochs"]
    lr0, lr1 = HP["lr"], HP["lr"] * HP["lr_decay_factor"]

    def schedule(count):     # linear from lr to lr * lr_decay_factor over the iterations
        frac = (count // per_iter) / iterations
        return lr0 * (1 - frac) + lr1 * frac
    return optax.chain(optax.clip_by_global_norm(HP["max_grad_norm"]), optax.adam(learning_rate=schedule)), schedule


def ppo_update(net, tx, params, opt_state, batch, key):
    """batch: obs (T, B, d), act, logp, val, rew, done (T, B); GAE then UPDATE_EPOCHS x NUM_MINIBATCHES clipped-PPO steps"""
    def gae_step(carry, x):
        adv, next_val = carry
        r, v, d = x
        delta = r + HP["gamma"] * next_val * (1 - d) - v
        adv = delta + HP["gamma"] * HP["gae_lambda"] * (1 - d) * adv
        return (adv, v), adv
    _, adv = jax.lax.scan(gae_step, (jnp.zeros_like(batch["val"][0]), jnp.zeros_like(batch["val"][0])),
                          (batch["rew"], batch["val"], batch["done"]), reverse=True)
    targets = adv + batch["val"]
    flat = jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), dict(obs=batch["obs"], act=batch["act"], logp=batch["logp"],
                                                                                  val=batch["val"], adv=adv, tgt=targets))
    n = flat["adv"].shape[0]
    mb = n // HP["num_minibatches"]

    def loss_fn(p, d):
        mean, log_std, v = net.apply(p, d["obs"])
        logp = gaussian_logp(d["act"], mean, log_std)
        ratio = jnp.exp(logp - d["logp"])
        a = (d["adv"] - d["adv"].mean()) / (d["adv"].std() + 1e-8)
        actor = -jnp.minimum(ratio * a, jnp.clip(ratio, 1 - HP["clip_eps"], 1 + HP["clip_eps"]) * a).mean()
        v_clip = d["val"] + jnp.clip(v - d["val"], -HP["clip_eps"], HP["clip_eps"])
        critic = 0.5 * jnp.maximum((v - d["tgt"]) ** 2, (v_clip - d["tgt"]) ** 2).mean()
        ent = jnp.sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e), axis=-1).mean()
        return actor + HP["vf_coef"] * critic - HP["ent_coef"] * ent, (actor, critic, ent)

    def epoch(carry, k):
        p, o = carry
        perm = jax.random.permutation(k, n)[:mb * HP["num_minibatches"]].reshape(HP["num_minibatches"], mb)

        def minibatch(c, idx):
            p, o = c
            d = jax.tree_util.tree_map(lambda x: x[idx], flat)
            (_, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, d)
            upd, o = tx.update(g, o, p)
            return (optax.apply_updates(p, upd), o), aux
        (p, o), aux = jax.lax.scan(minibatch, (p, o), perm)
        return (p, o), aux
    (params, opt_state), aux = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, HP["update_epochs"]))
    return params, opt_state, jax.tree_util.tree_map(jnp.mean, aux)
