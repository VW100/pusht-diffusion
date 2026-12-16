# pusht-diffusion

[![CI](https://github.com/VW100/pusht-diffusion/actions/workflows/ci.yml/badge.svg)](https://github.com/VW100/pusht-diffusion/actions/workflows/ci.yml)

A from-scratch PyTorch reproduction of [Diffusion Policy](https://arxiv.org/abs/2303.04137) (Chi et al., 2023) on Push-T, where a robot has to push a T-shaped block onto a target. The policy learns from 206 human demonstrations and treats choosing an action as removing noise from a random one.

![Four rollouts of the trained policy](results/rollouts.gif)

The score is how much of the target the block covers at its best moment (95% coverage counts as 1). Each number is the mean of 3 training runs.

| | Last 10 checkpoints, 50 starts | Best checkpoint, 50 starts | Final model, 200 new starts | Fully solved, 200 new starts |
|---|---|---|---|---|
| Diffusion, this repo | **0.949** | 0.986 | **0.905** | **61%** |
| Regression, same network | 0.903 | 0.938 | 0.864 | 52% |
| Diffusion, paper | 0.91 | 0.95 | | |

The first two columns follow the paper's protocol, which tests on the same 50 starts throughout training. My scores are higher, but I trained on more demonstrations (see [below](#differences-from-the-paper)), so this is a successful reproduction and not an improvement on the method. The last two columns use starts that played no part in training or in any choice. They are harder for both methods, and diffusion stays ahead by 0.041 (95% interval 0.012 to 0.071).

![Score during training](results/learning_curves.png)

### How many denoising steps are needed?

The paper denoises in 100 steps in simulation and in 10 on real robots. Here too, ten steps score the same as 100, and take 68 ms per decision instead of 655 ms on a Tesla T4.

![Score and time against the number of steps](results/samplers.png)

With evenly spaced steps, three still work and two fail completely. The reason is where the steps fall, not how many there are. Evenly spaced steps start at step 99, where only 0.05% of the signal is left. Estimating the clean actions there divides by that number, so any error grows about 2,000 times. A later step in the middle repairs the damage, but with two steps (99 and 0) there is no middle.

| Steps used | Score | Fully solved |
|---|---|---|
| 99, 0 | 0.12 | 0% |
| 99, 50 | 0.89 | 51% |
| 75, 25 | 0.91 | 59% |
| 75 | 0.92 | 45% |
| 100 evenly spaced | 0.91 | 63% |

A single step works if it is placed well. It gets the block close to the target, but seems to finish the job less often. These runs use 50 new starts for each of the 3 models. Repeating a run moved the score by less than 0.01 but the solved rate by up to 11 points, because tiny rounding differences change how the last few pushes go. Small gaps in the last column mean little.

## How it works

**Why diffusion.** People solve the same situation in different ways. One pushes the block from the left, another from the right. A network trained to predict the average action aims between the two, which may be a move nobody would make. A diffusion model learns the whole distribution, so it picks one way and follows it.

**Acting.** The policy reads the last 2 observations and produces the next 16 actions, starting from random noise and cleaning it up step by step. The robot carries out 8 of them, then plans again. Planning ahead keeps the motion consistent. Replanning corrects mistakes.

**The network** is a 1D U-Net over the action sequence, with 65 million parameters. The observations and the noise level scale and shift its features at every layer (FiLM).

| File | Contents |
|---|---|
| [`schedule.py`](pusht_diffusion/schedule.py) | Noise schedule, DDPM and DDIM sampling, written from the papers |
| [`model.py`](pusht_diffusion/model.py) | The U-Net and the moving average of its weights |
| [`policy.py`](pusht_diffusion/policy.py) | Diffusion policy and the regression baseline |
| [`data.py`](pusht_diffusion/data.py) | Turning demonstrations into training windows |
| [`rollout.py`](pusht_diffusion/rollout.py) | Running and scoring policies in the simulator |

## A bug in the simulator's reset

`gym-pusht` can start an episode from a given state, but it places the block before rotating it. The rotation then moves the block by up to about 90 pixels on a 512-pixel table. `reset_to()` rotates first. With that fix, replaying all 206 recorded demonstrations follows the recordings exactly (0.00 px median drift after two seconds), and the demonstrations score 0.94 on average.

## Run it

```
pip install -e ".[dev]"
mkdir -p data && cd data
wget https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip && unzip pusht.zip && cd ..

python -m pytest
python -m pusht_diffusion.train --data data/pusht/pusht_cchi_v7_replay.zarr --out runs/diffusion_seed0
python -m pusht_diffusion.train --data data/pusht/pusht_cchi_v7_replay.zarr --out runs/regression_seed0 --method regression
# repeat both with --seed 1 and --seed 2, then:
python scripts/compare.py runs/diffusion_seed* runs/regression_seed* --out results/compare.json
python scripts/sampler_study.py runs/diffusion_seed* --out results/samplers.json
python scripts/step_placement.py runs/diffusion_seed* --out results/step_placement.json
python scripts/plots.py
python scripts/record_video.py runs/diffusion_seed0/policy.pt results/rollouts.gif
```

To skip training, download a [trained policy](https://github.com/VW100/pusht-diffusion/releases/tag/v1.0) and record it:

```
python scripts/record_video.py diffusion_seed0.pt rollouts.gif
```

## Differences from the paper

- **More demonstrations.** This trains on all 206. The authors' [published settings](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/task/pusht_lowdim.yaml) use 90. This is probably why the scores here are higher.
- **Fewer epochs.** 850 instead of 5,000, about 2.4 hours per model on one Tesla T4.
- **Simpler observations.** The policy sees 5 numbers: the robot's position, and the block's position and angle. The paper gives it 9 points on the block and the robot's position, 20 numbers in total.
- **A different simulator package.** This uses `gym-pusht`, a port of the original, with the corrected reset described above.

The network size, noise schedule, optimiser, batch size and horizons match the published settings.

MIT licence. The demonstrations and the original method are by the Diffusion Policy authors.
