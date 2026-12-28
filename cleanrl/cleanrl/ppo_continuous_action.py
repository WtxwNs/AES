# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_continuous_actionpy
import csv
import math
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter
try:
    from cleanrl.reproduction import write_run_config, log_evaluation, save_training_state
    from cleanrl.aes import AESConfig, AESScheduler
    from cleanrl.nonstationary import maybe_wrap_nonstationary, set_global_step, make_task
except ModuleNotFoundError:
    from reproduction import write_run_config, log_evaluation, save_training_state
    from aes import AESConfig, AESScheduler
    from nonstationary import maybe_wrap_nonstationary, set_global_step, make_task


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments"""
    num_steps: int = 2048
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 32
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""
    description: str = ""
    """output directory for TensorBoard logs and saved models"""
    use_aes: bool = False
    """use Adaptive Entropy Scheduling instead of fixed entropy coefficient"""
    log_aes_updates: bool = False
    """write aes_updates.csv at gradient-update resolution when AES is enabled"""
    aes_q: float = 0.9
    aes_beta: float = 0.95
    aes_kappa: float = 1.0
    aes_lambda_min: float = 1e-4
    aes_lambda_max: float = 0.1
    use_nonstationary_env: bool = False
    """wrap MuJoCo envs with progress-aligned dynamics drift"""
    drift_pattern: str = "steady"
    """steady, abrupt, linear, periodic, or mixed"""
    drift_fraction: float = 0.2
    mass_min: float = 0.7
    mass_max: float = 1.3
    friction_min: float = 0.5
    friction_max: float = 1.5
    eval_frequency: int = 10000
    """environment steps between deterministic evaluation runs"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def make_env(env_id, idx, capture_video, run_name, gamma, args=None, evaluation=False):
    def thunk():
        if capture_video and idx == 0:
            env = make_task(env_id, args, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = make_task(env_id, args)
        if args is not None:
            env = maybe_wrap_nonstationary(env, args)
        env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        if evaluation:
            return env
        env = gym.wrappers.NormalizeObservation(env)
        clipped_obs_space = gym.spaces.Box(
            low=np.full(env.observation_space.shape, -10.0, dtype=np.float32),
            high=np.full(env.observation_space.shape, 10.0, dtype=np.float32),
            dtype=np.float32,
        )
        try:
            env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10), clipped_obs_space)
        except TypeError:
            env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10))
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        return env

    return thunk


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, np.prod(envs.single_action_space.shape)), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, np.prod(envs.single_action_space.shape)))

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)


def evaluate(envs, agent, device, observation_rms):
    with torch.no_grad():
        rewards = np.zeros((envs.num_envs,))
        dones = np.zeros((envs.num_envs,), dtype=bool)
        obs, _ = envs.reset(seed=range(envs.num_envs))
        while not all(dones):
            normalized_obs = np.clip(
                (obs - observation_rms.mean) / np.sqrt(observation_rms.var + 1e-8), -10, 10
            )
            action_mean = agent.actor_mean(torch.Tensor(normalized_obs).to(device))
            obs, reward, terminations, truncations, _ = envs.step(action_mean.cpu().numpy())
            done = np.logical_or(terminations, truncations)
            rewards += reward * (1 - dones)
            dones |= done
        return rewards.mean()


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.log_aes_updates and not args.use_aes:
        raise ValueError("--log-aes-updates requires --use-aes")
    args.batch_size = int(args.num_envs * args.num_steps)
    if args.num_minibatches < 1 or args.batch_size % args.num_minibatches:
        raise ValueError("num_envs * num_steps must be divisible by num_minibatches")
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    if args.total_timesteps % args.batch_size:
        raise ValueError("total_timesteps must be divisible by num_envs * num_steps; use --num-steps 1000 for a 1M-step paper run")
    if args.eval_frequency > 0 and args.eval_frequency % args.num_envs:
        raise ValueError("eval_frequency must be divisible by num_envs")
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    run_dir = args.description or f"runs/{run_name}"
    write_run_config(run_dir, args)
    writer = SummaryWriter(run_dir)
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, i, args.capture_video, run_name, args.gamma, args) for i in range(args.num_envs)]
    )
    test_envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, i, False, run_name, args.gamma, args, evaluation=True) for i in range(10)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    aes = None
    ent_coef = args.ent_coef
    if args.use_aes:
        aes = AESScheduler(AESConfig(args.aes_q, args.aes_beta, args.aes_kappa, args.aes_lambda_min, args.aes_lambda_max))
        ent_coef = aes.value
    if args.log_aes_updates:
        trace_file = open(os.path.join(run_dir, "aes_updates.csv"), "x", newline="")
        trace = csv.writer(trace_file, lineterminator="\n")
        trace.writerow(["env_step", "update", "ema", "prefix_mean", "unclipped", "lambda"])

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    if args.eval_frequency > 0:
        observation_rms = envs.envs[0].get_wrapper_attr("obs_rms")
        log_evaluation(writer, run_dir, 0, evaluate(test_envs, agent, device, observation_rms))
    next_eval_step = args.eval_frequency
    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, args.num_steps):
            set_global_step(envs, global_step)
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            # Time limits end the rollout episode but not the MDP value.
            for index, truncated in enumerate(truncations):
                if truncated and not terminations[index]:
                    terminal_obs = torch.as_tensor(infos["final_observation"][index], dtype=torch.float32, device=device)
                    with torch.no_grad():
                        rewards[step, index] += args.gamma * agent.get_value(terminal_obs.unsqueeze(0)).reshape(())
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                        writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                        writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)

            if args.eval_frequency > 0 and global_step >= next_eval_step:
                set_global_step(test_envs, global_step)
                observation_rms = envs.envs[0].get_wrapper_attr("obs_rms")
                log_evaluation(writer, run_dir, global_step, evaluate(test_envs, agent, device, observation_rms))
                next_eval_step += args.eval_frequency

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            td_targets = torch.zeros_like(rewards)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                td_targets[t] = rewards[t] + args.gamma * nextvalues * nextnonterminal
                delta = td_targets[t] - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_td_targets = td_targets.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std(unbiased=False) + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if aes is not None:
                    ent_coef = aes.update(b_td_targets[mb_inds] - newvalue.detach())
                    if args.log_aes_updates:
                        mean_proxy = aes.accumulated / aes.step
                        trace.writerow([global_step, aes.step, aes.ema, mean_proxy,
                                        aes.config.kappa * math.sqrt(mean_proxy), ent_coef])
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/ent_coef", ent_coef, global_step)
        if args.log_aes_updates:
            trace_file.flush()
        if aes is not None:
            for key, value in aes.scalars().items():
                writer.add_scalar(key, value, global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

    if args.save_model:
        model_path = os.path.join(run_dir, f"{args.exp_name}.cleanrl_model")
        torch.save(agent.state_dict(), model_path)
        print(f"model saved to {model_path}")
        from cleanrl_utils.evals.ppo_eval import evaluate

        episodic_returns = evaluate(
            model_path,
            make_env,
            args.env_id,
            eval_episodes=10,
            run_name=f"{run_name}-eval",
            Model=Agent,
            device=device,
            gamma=args.gamma,
        )
        for idx, episodic_return in enumerate(episodic_returns):
            writer.add_scalar("eval/episodic_return", episodic_return, idx)

        if args.upload_model:
            from cleanrl_utils.huggingface import push_to_hub

            repo_name = f"{args.env_id}-{args.exp_name}-seed{args.seed}"
            repo_id = f"{args.hf_entity}/{repo_name}" if args.hf_entity else repo_name
            push_to_hub(args, episodic_returns, repo_id, "PPO", run_dir, f"videos/{run_name}-eval")

    if args.eval_frequency > 0 and global_step % args.eval_frequency:
        set_global_step(test_envs, global_step)
        observation_rms = envs.envs[0].get_wrapper_attr("obs_rms")
        log_evaluation(writer, run_dir, global_step, evaluate(test_envs, agent, device, observation_rms))
    save_training_state(run_dir, model=agent.state_dict(), args=vars(args),
                        aes=None if aes is None else aes.state_dict(), step=global_step,
                        observation_mean=envs.envs[0].get_wrapper_attr("obs_rms").mean,
                        observation_var=envs.envs[0].get_wrapper_attr("obs_rms").var)
    if args.log_aes_updates:
        trace_file.close()
    envs.close()
    test_envs.close()
    writer.close()
