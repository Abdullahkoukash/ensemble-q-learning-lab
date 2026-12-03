<div align="center">

<h1>Ensemble Q-Learning Lab</h1>
<p><strong>When does a committee of Q-functions help an agent explore?</strong></p>
<p>LMU Munich · Ensemble Reinforcement Learning · 2025<br>
Abdullah Koukash · Marc Fichtner · Onur Kaya · Ogulcan Araz</p>

![Animated MountainCar evaluation curves comparing three ten-head ensembles](docs/figures/mountaincar.gif)

</div>

In MountainCar, following a different randomly chosen head each episode helped early in training. At 125k steps, that policy averaged **−150.35** return versus **−193.74** for the joint policy. By 500k steps the gap had closed (**−110.83** versus **−109.49**). Higher is better: the car incurs a penalty for each step before reaching the goal.

The animation advances through the 21 saved evaluations. Each point averages ten seeds, with 20 evaluation episodes per seed. [Static chart](docs/figures/mountaincar.png) · [Single-head-policy CSV](results/MountainCar-v0/500.0K/Custom_DQN_10qh_64x64_sh_bp0.5/Validation_Results/mean.csv) · [Joint-policy CSV](results/MountainCar-v0/500.0K/Custom_DQN_10qh_64x64_bp0.5/Validation_Results/mean.csv) · [Strict-update CSV](results/MountainCar-v0/500.0K/strict/Custom_DQN_10qh_64x64_bp0.5_strict/Validation_Results/mean.csv)

## Two agents in action

| MountainCar | Taxi |
| :---: | :---: |
| ![Car swings left to build momentum, then climbs to the flag](docs/figures/mountaincar-episode.gif) | ![Taxi picks up its passenger and drives to the destination](docs/figures/taxi-episode.gif) |
| A momentum heuristic reaches the flag in 121 steps. | A tabular Q-learning agent completes the fare in 13 actions. |

Both clips show complete example episodes (seed 42). The Taxi policy was trained separately for this demo. The benchmark curves above come from the ensemble experiments.

## What changes between agents?

We compared a single-head DQN baseline with variants of Ensemble Bootstrapped Q-Learning (EBQL) on **MountainCar, LunarLander, Taxi, FrozenLake and CliffWalking**.

| Variant | Who chooses the action? | Who learns on an update? |
| --- | --- | --- |
| Non-strict EBQL | The heads act jointly | All heads, using joint targets and bootstrap masks |
| Single-head policy | One head sampled at the start of each episode | Same updates as non-strict EBQL |
| Strict EBQL | The heads act jointly | One sampled head, using the remaining heads as its target committee |

## Does the gain carry over?

Across the five environments, the study found no consistent advantage over the baseline. In LunarLander the training reward curves track each other closely. The plot below is from the project report.

![LunarLander training rewards comparing the single-head-policy ensembles with the baseline](docs/figures/lunarlander-training.png)

## Run an experiment

From the repository root, using Python 3.11 or 3.12:

```bash
uv sync
uv run src/train.py
```

The [default configuration](src/training_config.yaml) runs LunarLander. Edit it or pass dotted overrides on the command line. This short run uses three heads on MountainCar and a separate output suffix:

```bash
uv run src/train.py --save_postfix demo env_id=MountainCar-v0 steps=25000 'seeds=[0]' algo_config.hyper_params.n_q_heads=3
```

[Agent implementation](src/agents/dqn_agent.py) · [Saved runs](results/) · [Plotting](src/plot_results.py) · [Recompute seed means](src/recalc_seed_means.py)

<details>
<summary>Cluster runs, environment setup and checkpoints</summary>

If Box2D fails to build because SWIG is missing, install SWIG and make its executable available on your PATH, then retry `uv sync`.

#### General

- login to the cluster using:

    ```bash
    ssh <cip_username>@remote.cip.ifi.lmu.de
    ```

    this will get you into the login node of the cluster.

- to see the available nodes and their status use:

    ```bash
    sinfo
    ```

- we can always manually get onto one of the available nodes using and do our work directly (not recommended for long running jobs):

    ```bash
    ssh <node_name>
    ```

- to submit a job use:

    ```bash
    sbatch <script_name>.sh
    ```

    where we specify at the top of the script as comments (cf. [slurm/slurm_test.sh](slurm/slurm_test.sh)) the setup we need, e.g. the partition, ...
    this will schedule your job onto an available node automatically.

- to see the jobs you have running or queued use:

    ```bash
    squeue -u <cip_username>
    ```

- to cancel a job use:

    ```bash
    scancel <job_id>
    ```

#### Env Setup and Training

1. run the setup script to install `uv` and the `environment`:

    ```bash
    cd slurm
    sbatch ./env_setup.sh
    ```

    the `sbatch` command will schedule your install job onto a node, as we are not supposed to run compute intensive tasks on the login node we are on by default!

2. to check if the installation was successful you can periodically check the output file `*.out` that is created upon submission

3. then to train your model you can submit the training script:

    ```bash
    cd slurm
    sbatch train.sh
    ```

#### Retrieving saved Checkpoints

By default any saved model files ending in `.zip` or ``.pt`` will be not be tracked by git. To upload them to your local machine you can use the provided scripts: [file_transfer.ps1](slurm/file_transfer.ps1) or [file_transfer.sh](slurm/file_transfer.sh). If asked for the ``src`` path, enter the absolute path to the directory or file you want to transfer from. By default it will then transfer into your current directory. But you may also specify a different destination path via the `-dest` argument.

</details>
