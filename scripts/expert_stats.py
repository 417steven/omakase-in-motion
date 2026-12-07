"""Run the scripted expert N times, report outcome rates (no rendering)."""
import sys, collections, numpy as np
from omakase.env import SushiEnv, EpisodeCfg
from omakase.expert import ScriptedExpert, Style
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
rng = np.random.default_rng(123)
env = SushiEnv(render=False); ex = ScriptedExpert(env, rng=rng); env.home_q = ex.home_q()
agg = collections.defaultdict(list)
for i in range(N):
    cfg = EpisodeCfg.sample(rng); ex.style = Style.sample(rng, cfg.sushi)
    env.reset(cfg); ex.reset()
    for t in range(cfg.max_steps):
        env.step(ex.act())
        if ex.finished: break
    r = env.evaluate()
    key = (cfg.sushi, [k for k, v in {'slow':.03,'medium':.05,'fast':.08}.items() if v == cfg.speed][0])
    agg[key].append(r['success']); agg['all'].append(r['success'])
    if not r['success']:
        print('FAIL', i, cfg, ex.phase, r)
for k, v in sorted(agg.items(), key=str):
    print(k, f"{np.mean(v):.0%} ({len(v)})")
