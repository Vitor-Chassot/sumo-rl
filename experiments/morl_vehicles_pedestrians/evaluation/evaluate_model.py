"""Evaluates (and shows in sumo-gui) an IDQN from train_idqn.py (.pt) or the fixed time, with the metrics of Table 1 of RESCO.

Usage (from any folder):
    python3 experiments/morl_vehicles_pedestrians/evaluation/evaluate_model.py \\
        --model outputs/RESCO/ingolstadt7/idqn_delay-norm_seed1.pt --no-gui
    python3 experiments/morl_vehicles_pedestrians/evaluation/evaluate_model.py --scenario ingolstadt1 --fixed --no-gui \\
        --eval-seeds 1 2 3 4 5

The metrics are computed from the SUMO tripinfo (see metrics.py). In the folder of the model (or in --out-dir), it saves the
tripinfo of each seed, in tripinfo/<name>_seed<s>.xml, and, with --no-gui, the results, in evaluation/<name>.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))  # environment.py
from environment import RESCO_SCENARIOS, ROOT, default_config, make_env  # noqa: E402  (also sets up SUMO_HOME)
from metrics import METRICS, describe, episode_metrics, summarize  # noqa: E402


def run_episode(env, policy=None, single_agent=False):
    """Runs a whole episode. policy(env, obs) returns the action (or the dict of actions, with the multi-agent API); None
    follows the program of the network (fixed time)."""
    if single_agent:
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(None if policy is None else policy(env, obs))
            done = terminated or truncated
    else:
        obs = env.reset()
        done = False
        while not done:
            next_obs, _, dones, _ = env.step({} if policy is None else policy(env, obs))
            obs = {**obs, **next_obs}
            done = dones["__all__"]


def evaluate_seeds(config, seeds, out_dir, name, policy=None, single_agent=False, sumo_options=(), **env_options):
    """Runs one episode per SUMO seed, saves each tripinfo in <out_dir>/tripinfo/<name>_seed<s>.xml and returns
    {seed: metrics}. policy: see run_episode; sumo_options: extra arguments of the SUMO command line; env_options: other
    arguments of make_env."""
    (out_dir / "tripinfo").mkdir(parents=True, exist_ok=True)
    per_seed = {}
    for seed in seeds:
        tripinfo = out_dir / "tripinfo" / f"{name}_seed{seed}.xml"
        env = make_env(config, sumo_seed=seed, single_agent=single_agent, add_per_agent_info=False,
                       additional_sumo_cmd=["--tripinfo-output", tripinfo, "--tripinfo-output.write-unfinished",
                                            *sumo_options], **env_options)
        run_episode(env, policy, single_agent)
        env.close()  # SUMO only finishes writing the tripinfo when it closes
        per_seed[seed] = episode_metrics(tripinfo, config)
        print(f"  seed {seed}: {describe(per_seed[seed])}", flush=True)
    return per_seed


def save_results(out_dir, name, policy_name, scenario, seeds, per_seed, **details):
    """Writes <out_dir>/evaluation/<name>.json, with the metrics of each seed and their summary. Returns the file."""
    result = out_dir / "evaluation" / f"{name}.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    with open(result, "w") as f:
        json.dump({"policy": policy_name, "scenario": scenario, "eval_seeds": seeds, **details,
                   "summary": summarize(per_seed), "per_seed": per_seed}, f, indent=2)
    return result


if __name__ == "__main__":
    prs = argparse.ArgumentParser(description="Evaluates a trained model (or the fixed time) with the RESCO metrics.")
    prs.add_argument("--model", help="Model of train_idqn.py (.pt, with the config .json next to it).")
    prs.add_argument("--scenario", choices=list(RESCO_SCENARIOS), help="Scenario (required with --fixed and no --model).")
    prs.add_argument("--fixed", action="store_true", help="Runs the fixed time of the network itself (RESCO baseline).")
    prs.add_argument("--eval-seeds", type=int, nargs="+", default=[1], help="SUMO seeds, one episode per seed.")
    prs.add_argument("--no-gui", action="store_true", help="Runs without interface and saves the results.")
    prs.add_argument("--delay", type=int, default=100, help="Delay of sumo-gui per simulation step (ms).")
    prs.add_argument("--out-dir", help="With --fixed and no --model: output folder (evaluation/ and tripinfo/). "
                                       "Default: outputs/RESCO/<scenario>.")
    args = prs.parse_args()

    if args.model:
        model_path = Path(args.model).resolve()
        if model_path.suffix != ".pt":
            prs.error("--model must be an IDQN from train_idqn.py (.pt)")
        config = json.loads(model_path.with_suffix(".json").read_text())  # saved by the training
        out_dir = model_path.parent
        label = "fixed_time" if args.fixed else model_path.stem
    elif args.fixed and args.scenario:
        config = default_config(args.scenario)
        out_dir = Path(args.out_dir).resolve() if args.out_dir else ROOT / "outputs" / "RESCO" / args.scenario
        label = "fixed_time"
    else:
        prs.error("pass --model, or --scenario together with --fixed")

    scenario = config["scenario"]
    # The IDQN always uses the multi-agent API, even with one signal.
    single_agent = args.model is None and RESCO_SCENARIOS[scenario]["signals"] == 1
    policy = None
    if not args.fixed:
        from sumo_rl.agents.idqn import IDQN

        idqn = IDQN.load(model_path, config)
        policy = lambda env, obs: idqn.act(obs)  # noqa: E731  (greedy action of each signal)

    per_seed = evaluate_seeds(config, args.eval_seeds, out_dir, label, policy, single_agent, fixed_ts=args.fixed,
                              use_gui=not args.no_gui, sumo_options=[] if args.no_gui else ["--delay", args.delay])

    policy_name = "fixed time" if args.fixed else model_path.name
    print(f"\n[{policy_name} | {scenario} | {len(per_seed)} seed(s)]")
    for key, (mean, std) in summarize(per_seed).items():
        print(f"  {METRICS[key]:32s}: {mean:.2f}" + (f" ± {std:.2f}" if len(per_seed) > 1 else ""))

    if args.no_gui:  # with the interface, only shows: does not overwrite the official evaluation (--no-gui, 5 seeds)
        result_file = save_results(out_dir, label, policy_name, scenario, args.eval_seeds, per_seed)
        print(f"Results saved to {result_file}")
