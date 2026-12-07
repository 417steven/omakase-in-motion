import sys, numpy as np, imageio
from omakase.env import SushiEnv, EpisodeCfg
from omakase.expert import ScriptedExpert, Style
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
env = SushiEnv()
ex = ScriptedExpert(env, rng=rng)
env.home_q = ex.home_q()
cfg = EpisodeCfg.sample(rng)
ex.style = Style.sample(rng, cfg.sushi)
print(cfg, ex.style)
obs = env.reset(cfg); ex.reset()
frames = []
last = None
for t in range(cfg.max_steps):
    a = ex.act()
    obs, done = env.step(a)
    if ex.phase != last:
        print(f"t={t/30:5.2f} {ex.phase:9s} hand={np.round(ex.hand,3)} sushi={np.round(env.sushi_pose()[0],3)} grip_cmd={a[6]:.1f} grip_act={obs['state'][6]:.1f}")
        last = ex.phase
    if t % 2 == 0:
        frames.append(np.concatenate([env.render('overview'), obs['front'], obs['wrist']], 1))
    if ex.finished: break
print(env.evaluate(), 'peak', env.peak_force)
imageio.mimsave(sys.argv[2] if len(sys.argv) > 2 else 'try.mp4', frames, fps=15)
