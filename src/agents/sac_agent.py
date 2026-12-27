from typing import Callable, Optional, Sequence, Tuple
import copy

import torch
from torch import nn 
import numpy as np

from infrastructure import pytorch_utils as ptu

class SoftActorCritic(nn.Module):
    def __init__(
        self,
        observation_shape: Sequence[int],
        action_dim: int,
        make_actor: Callable[[Tuple[int, ...], int], nn.Module],
        make_actor_optimizer: Callable[[torch.nn.ParameterList], torch.optim.Optimizer],
        make_actor_schedule: Callable[[torch.optim.Optimizer], torch.optim.lr_scheduler._LRScheduler],
        make_critic: Callable[[Tuple[int,...], int], nn.Module],
        make_critic_optimizer: Callable[[torch.nn.ParameterList], torch.optim.Optimizer],
        make_critic_schedule: Callable[[torch.optim.Optimizer], torch.optim.lr_scheduler._LRScheduler],
        discount: float,
        target_update_period: Optional[int] = None,
        soft_target_update_rate: Optional[int] = None,
        num_critic_updates: int = 1, 
        num_critic_networks: int = 1,
        target_critic_backup_type: str = "mean",
        use_entropy_bonus: bool = False,
        temperature: float = 0.0,
        backup_entropy: bool = True,
        auto_tune_temperature: bool = False,
        alpha_learning_rate: float = 3e-4,
    ): 
        super().__init__()
        
        assert target_critic_backup_type in [
            "min",
            "mean"
        ], f"{target_critic_backup_type} is not a valid target critic backup type"
        
        assert (
            target_update_period is not None or soft_target_update_rate is not None
        ), "Must specify either target_update_period or soft_target_update_rate" 
        
        self.actor = make_actor(observation_shape, action_dim)
        self.actor_optimizer = make_actor_optimizer(self.actor.parameters())
        self.actor_lr_scheduler = make_actor_schedule(self.actor_optimizer)
        
        self.critics = nn.ModuleList(
            [
                make_critic(observation_shape, action_dim)
                for _ in range(num_critic_networks)
            ]
        )
        
        self.critic_optimizer = make_critic_optimizer(self.critics.parameters())
        self.critic_lr_scheduler = make_critic_schedule(self.critic_optimizer)
        self.target_critics = nn.ModuleList(
            [
                make_critic(observation_shape, action_dim)
                for _ in range(num_critic_networks)
            ]
        )
        
        self.observation_shape = observation_shape
        self.action_dim = action_dim
        self.discount = discount 
        self.target_update_period = target_update_period
        self.target_critic_backup_type = target_critic_backup_type  
        self.num_critic_networks = num_critic_networks
        self.use_entropy_bonus = use_entropy_bonus
        self.temperature = temperature
        self.num_critic_updates = num_critic_updates
        self.soft_target_update_rate = soft_target_update_rate
        self.backup_entropy = backup_entropy
        
        self.auto_tune_temperature = auto_tune_temperature
        if self.auto_tune_temperature:
            # Initialize log_alpha, alpha_optimizer, and target_entropy
            self.log_alpha = nn.Parameter(torch.zeros(1, device=ptu.device))
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_learning_rate)
            self.target_entropy = -action_dim
        
        self.critic_loss = nn.MSELoss()
        self.update_target_critic()
    
    
    def get_temperature(self) -> float:
        """ 
        Get the current temperature value (either fixed or learned)
        """
        if self.auto_tune_temperature:
            # Return the current learned temperature
            return self.log_alpha.exp().item()
        else:
            return self.temperature
    
    def get_action(self, observation: np.ndarray) -> np.ndarray:
        """
        Compute the action for a given observation.
        """
        with torch.no_grad():
            observation = ptu.from_numpy(observation)[None]
            action_distribution: torch.distributions.Distribution = self.actor(observation)
            action: torch.Tensor = action_distribution.sample()
            
            assert action.shape == (1, self.action_dim), action.shape
            return ptu.to_numpy(action).squeeze(0)
    
    def critic(self, obs:torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Compute the (ensembled) Q-values for the given state-action pair.
        """
        return torch.stack([critic(obs, action) for critic in self.critics], dim=0)
    
    def target_critic(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """ 
        Compute the (ensembled) target Q-values for the given state-action pair.
        """
        return torch.stack([critic(obs, action) for critic in self.target_critics], dim=0)

    
    def q_backup_strategy(self, next_qs:torch.Tensor) -> torch.Tensor:
        """ 
        Handle Q-values for multiple different target critic networks to produce target values.
        """
        
        assert (
            next_qs.ndim == 2
        ), f"next_qs should have shape (num_critics, batch_size) but got {next_qs.shape}"
        
        num_critic_networks, batch_size = next_qs.shape
        assert num_critic_networks == self.num_critic_networks
        
        if self.target_critic_backup_type == "mean":
            next_qs = next_qs.mean(dim=0)
        elif self.target_critic_backup_type == "min":
            next_qs = next_qs.min(dim=0).values
        else:
            raise ValueError(
                f"Invalid critic backup strategy {self.target_critic_backup_type}"
            )
     
        
        # If our backup strategy removed a dimension, add it back in explicitly
        # (assume the target for each critic will be the same)
        if next_qs.shape == (batch_size, ):
            next_qs = next_qs[None].expand(self.num_critic_networks, batch_size).contiguous()
        
        assert next_qs.shape == (
            self.num_critic_networks,
            batch_size
        ), next_qs.shape
        return next_qs
    
    
    def entropy(self, action_distribution: torch.distributions.Distribution):
        """ 
        Compute the approximate entropy of the action distribution for each batch element.
        """
        return -action_distribution.log_prob(action_distribution.rsample())
    
    
    def update_critic(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor
    ):
        """ 
        Update the critic networks by computing target values and minimizing Bellman error.
        """
        (batch_size, ) = reward.shape
        
        # Compute target values
        with torch.no_grad():
            
            # Sample from actor and compute next Q-values
            next_action_distribution = self.actor(next_obs)
            next_action = next_action_distribution.sample()
            next_qs = self.target_critic(next_obs,next_action)
            
            
            if self.use_entropy_bonus and self.backup_entropy:
                # Add entropy bonus to the target values for SAC
                next_action_entropy = self.entropy(next_action_distribution)
                next_qs = next_qs + next_action_entropy*self.get_temperature()
                

            # Handle Q-values from multiple different target critic networks
            next_qs = self.q_backup_strategy(next_qs)
            
            assert next_qs.shape == (
                self.num_critic_networks,
                batch_size
            ), next_qs.shape
            
            # Compute the target Q-value
            target_values = reward + (1-done.float())*self.discount*next_qs
            
            assert target_values.shape == (
                self.num_critic_networks,
                batch_size
            ), target_values.shape
            
        
        # Predict Q-values
        q_values = self.critic(obs=obs, action=action)
        assert q_values.shape == (self.num_critic_networks, batch_size), q_values.shape
        
        # compute loss
        loss = self.critic_loss(q_values, target_values)
        
        self.critic_optimizer.zero_grad()
        loss.backward()
        self.critic_optimizer.step()
        
        return {
            "critic_loss": loss.item(),
            "q_values": q_values.mean().item(),
            "target_values": target_values.mean().item()
        }
        
       
    
    def actor_loss_reparametrize(self, obs: torch.Tensor):
        batch_size = obs.shape[0]
        
        # Sample from the actor
        action_distribution: torch.distributions.Distribution = self.actor(obs)
        
        # 3.4: Sample actions using reparameterization 
        action = action_distribution.rsample()
        assert action.shape == (batch_size, self.action_dim), action.shape
        
        #  Compute Q-values for the sampled state-action pair 
        q_values = self.critic(obs, action)
        assert q_values.shape == (self.num_critic_networks, batch_size), q_values.shape
        
        # Compute log probabilities for alpha update 
        log_alpha = action_distribution.log_prob(action)
        
        # Compute the actor loss 
        loss = -q_values.mean()
      
        return loss, torch.mean(self.entropy(action_distribution)), log_alpha
    
    
    def update_actor(self, obs: torch.Tensor):
        """ 
        Update the actor the one gradient step using reparameterization
        """
        loss, entropy, log_prob = self.actor_loss_reparametrize(obs)
        
        #Add the entropy bonus to the actor loss: loss -= [your entropy bonus here]
        if self.use_entropy_bonus:
            loss = loss - self.get_temperature()*entropy
        
        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()
        
        return {
            "actor_loss": loss.item(),
            "entropy": entropy.item(),
            "log_prob": log_prob.detach()
        }
        
        
    def update_alpha(self, log_prob: torch.Tensor):
        """ 
        Update temperature paramater using dual gradient descent.
        
        The goal is to maintain a minimum entropy level (atrget_entropy)
        If the current entropy is below target, alpha should increase to encourage exploration
        If current entropy is above target, alpha should decrease.
        """
        
        if not self.auto_tune_temperature:
            return {}
        
        # Implement dual gradient descent for temperature tuning
        alpha = self.log_alpha.exp()
        alpha_loss = -(alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        
        return {
            "alpha": alpha.item(),
            "alpha_loss": alpha_loss.item()
        }
        
    def soft_update_target_critic(self, tau):
        for target_critic, critic in zip(self.target_critics, self.critics):
            for target_param, param in zip(
                target_critic.parameters(), critic.parameters()
            ):
                target_param.data.copy_(
                    target_param.data*(1.0-tau) + param.data*tau
                )
        
    def update_target_critic(self):
        self.soft_update_target_critic(1.0)
        
    def update(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
        step: int
    ): 
        """Update the actor and critic network"""
        
        critic_infos = []
        
        # Update the critic for num_critic_updates steps
        for _ in range(self.num_critic_updates):
            info = self.update_critic(
                obs=observations,
                action=actions,
                reward=rewards,
                next_obs=next_observations,
                done=dones
                )
            critic_infos.append(info)

        
        #Enable the actor update (once you have implemented entropy)
        actor_info = self.update_actor(observations)
    
        
        # Update alpha (temperature) using dual gradient descent
        if self.auto_tune_temperature:
            alpha_info = self.update_alpha(actor_info["log_prob"])
        else:
            alpha_info = {}
        
        #Perform either hard or soft updates
        if self.soft_target_update_rate is not None:
            self.soft_update_target_critic(self.soft_target_update_rate)
        elif step % self.target_update_period == 0:
            self.update_target_critic()
        
        critic_info = {
            k: np.mean([info[k] for info in critic_infos]) for k in critic_infos[0]
        }
        self.actor_lr_scheduler.step()
        self.critic_lr_scheduler.step()
        
        if "log_prob" in actor_info:
            del actor_info["log_prob"]
        
        result = {
            **actor_info,
            **critic_info,
            **alpha_info,
            "actor_lr": self.actor_lr_scheduler.get_last_lr()[0],
            "critic_lr": self.critic_lr_scheduler.get_last_lr()[0]
        }
         
        result["temperature"] = self.get_temperature()
        return result
        
        
        
     
        