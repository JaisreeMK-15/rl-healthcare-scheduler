import numpy as np
import pandas as pd
import collections
import gymnasium as gym
from gymnasium import spaces

# Stable Baselines3 (SB3) components for the DQN agent
# NOTE: If you encounter 'ModuleNotFoundError: No module named 'stable_baselines3'',
# please install the required libraries using:
# pip install stable-baselines3[extra] gymnasium pandas numpy
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

# --- CONFIGURATION ---
APPOINTMENT_SLOT_DURATION = 15  # Minutes
DAILY_SLOTS = 8 * 60 // APPOINTMENT_SLOT_DURATION  # 32 slots per provider
NUM_PROVIDERS = 2
MAX_QUEUE_SIZE = 5
DATA_LOG_FILE = 'synthetic_appointment_requests.csv'
TOTAL_SLOTS = NUM_PROVIDERS * DAILY_SLOTS # 64 total assignable slots
HOLD_ACTION_INDEX = TOTAL_SLOTS # Index 64 for holding the patient

# --- ENVIRONMENT CLASS INTEGRATING DATA LOG ---

class DQNHealthcareSchedulerEnv(gym.Env):
    """
    A Reinforcement Learning environment for dynamic healthcare appointment
    slot scheduling, parameterized by a synthetic patient request log.
    """
    metadata = {"render_modes": ["console"]}

    def __init__(self, render_mode=None):
        super().__init__()
        
        # Load the synthetic data log
        try:
            self.patient_log_df = pd.read_csv(DATA_LOG_FILE)
            print(f"Loaded {len(self.patient_log_df)} patient requests from {DATA_LOG_FILE}")
        except FileNotFoundError:
            print(f"FATAL ERROR: Data file '{DATA_LOG_FILE}' not found. Please run 'patient_log_generator.py' first.")
            exit()
            
        # Pointers and counters
        self.log_pointer = 0
        self.current_step = 0
        self.max_steps_per_episode = len(self.patient_log_df) # One step per patient request in the log
        self.patient_queue = collections.deque(maxlen=MAX_QUEUE_SIZE)
        self.patient_data = {} # Stores details of currently queued patients

        # --- Define Action Space ---
        # Action is a discrete choice: which slot to assign the patient (0 to 63) or 'Hold' (64)
        self.action_space = spaces.Discrete(TOTAL_SLOTS + 1)
        
        # --- Define Observation Space (State) ---
        # 1. Schedule Status (TOTAL_SLOTS): 0 or 1 (available/booked)
        schedule_shape = (TOTAL_SLOTS,)
        
        # 2. Queue Snapshot (3 features): [Priority (1-5), Requested Duration (slots 1-4), Wait time (steps)]
        queue_features_size = 3 
        
        # 3. Aggregated Metrics (3 features): [Avg Daily Util, Avg Wait Steps, Overtime Index]
        metric_features_size = 3
        
        total_state_size = schedule_shape[0] + queue_features_size + metric_features_size
        
        self.observation_space = spaces.Box(
            low=0, high=self.max_steps_per_episode + 1, # Max step for wait time normalization
            shape=(total_state_size,), dtype=np.float32
        )
        
        self.render_mode = render_mode
        self._initialize_system_metrics()
        self._initialize_schedule()

    def _initialize_schedule(self):
        """Initializes the schedule grid."""
        # Represents the Patient ID in the slot (0 = empty, >0 = Patient ID)
        self.schedule = np.zeros((NUM_PROVIDERS, DAILY_SLOTS), dtype=int)
        # Store time remaining for the patient currently in that slot (to simulate service time)
        self.slot_time_remaining = np.zeros((NUM_PROVIDERS, DAILY_SLOTS), dtype=float)

    def _initialize_system_metrics(self):
        """Initializes system metrics used for state and reward calculation."""
        self.total_patients_scheduled = 0
        self.total_patient_wait_steps = 0
        self.total_idle_slots = 0
        self.total_overtime_slots = 0
        self.cumulative_reward = 0

    def _get_obs(self):
        """Returns the current state observation vector."""
        # 1. Schedule Status: Convert Patient IDs to simple occupancy (1 if booked, 0 if empty)
        schedule_obs = (self.schedule > 0).astype(np.float32).flatten()
        
        # 2. Queue Snapshot
        if self.patient_queue:
            head_patient_id = self.patient_queue[0]
            p_data = self.patient_data[head_patient_id]
            
            # Duration in slots (e.g., 30 min / 15 min_slot = 2 slots)
            duration_slots = p_data['Requested_Duration_Min'] // APPOINTMENT_SLOT_DURATION
            wait_steps = self.current_step - p_data['Arrival_Step']

            queue_obs = np.array([
                p_data['Priority_Score'], 
                duration_slots, 
                wait_steps
            ], dtype=np.float32)
        else:
            queue_obs = np.zeros(3, dtype=np.float32)
            
        # 3. Aggregated Metrics
        # Normalize metrics for observation stability (0 to 1)
        max_possible_slots = TOTAL_SLOTS * self.current_step
        
        avg_util = 1 - (self.total_idle_slots / max_possible_slots) if max_possible_slots > 0 else 0.0
        # Normalize wait time by max possible steps
        avg_wait_norm = (self.total_patient_wait_steps / self.total_patients_scheduled) / self.max_steps_per_episode if self.total_patients_scheduled > 0 else 0.0
        overtime_index_norm = self.total_overtime_slots / max_possible_slots if max_possible_slots > 0 else 0.0

        metric_obs = np.array([avg_util, avg_wait_norm, overtime_index_norm], dtype=np.float32)

        return np.concatenate([schedule_obs, queue_obs, metric_obs])
    
    def _get_next_patient_request(self):
        """Reads the next patient request from the log file and adds it to the queue."""
        if self.log_pointer < len(self.patient_log_df):
            p_data = self.patient_log_df.iloc[self.log_pointer].to_dict()
            p_id = p_data['Request_ID']
            
            # Check if queue has space
            if len(self.patient_queue) < MAX_QUEUE_SIZE:
                self.patient_data[p_id] = p_data
                self.patient_queue.append(p_id)
                self.log_pointer += 1
                return True
            else:
                # Queue overflow, skip patient (major penalty would be applied here in a real model)
                self.log_pointer += 1
                return False
        return False

    def step(self, action):
        """Executes one time step (scheduling decision) in the environment."""
        
        reward = 0.0
        terminated = False
        info = {}
        
        # --- 1. Decision Point: Only proceed if there is a patient in the queue ---
        if not self.patient_queue:
            reward -= 0.01 # Minor penalty for an idle decision step
        else:
            # Get the patient at the head of the queue
            p_id = self.patient_queue[0]
            p_data = self.patient_data[p_id]
            duration_slots = p_data['Requested_Duration_Min'] // APPOINTMENT_SLOT_DURATION
            
            is_hold_action = (action == HOLD_ACTION_INDEX)
            is_valid_assignment = False
            
            if not is_hold_action:
                # --- Assignment Action Check ---
                provider_idx = action // DAILY_SLOTS
                slot_idx = action % DAILY_SLOTS
                
                # Check for capacity (simplified to only check the first required slot)
                # A more complex check would look for 'duration_slots' consecutive empty slots.
                if slot_idx + duration_slots <= DAILY_SLOTS and self.schedule[provider_idx, slot_idx] == 0:
                    
                    # --- SUCCESSFUL SCHEDULING ---
                    for i in range(duration_slots):
                        self.schedule[provider_idx, slot_idx + i] = p_id
                    
                    is_valid_assignment = True
                    
                    # --- REWARD CALCULATION ---
                    wait_steps = self.current_step - p_data['Arrival_Step']
                    self.total_patients_scheduled += 1
                    self.total_patient_wait_steps += wait_steps
                    
                    # 1. Success Bonus (scaled by priority)
                    reward += 5.0 * (p_data['Priority_Score'] / 5.0)
                    
                    # 2. Wait Time Penalty (scaled by steps and max acceptable wait time)
                    max_wait_steps = p_data['Max_Lead_Time_Days'] * 8 # Rough estimate of max steps (days * 8 steps/day)
                    wait_penalty_factor = max(0, wait_steps - max_wait_steps) # Penalty only if patient waited too long
                    
                    reward -= 0.5 * wait_steps                  # General wait time cost
                    reward -= 10.0 * wait_penalty_factor        # Severe penalty for losing the patient
                    
                    # Clean up queue
                    self.patient_queue.popleft()
                    del self.patient_data[p_id]
                    info['status'] = f"Scheduled P{p_id} to P{provider_idx}, Slot {slot_idx}. Wait: {wait_steps} steps."
                
                else:
                    # --- INVALID ASSIGNMENT PENALTY ---
                    reward -= 2.0 # Penalty for trying to assign to a booked/overflow slot
                    info['status'] = "Failed: Invalid slot or insufficient capacity."
            
            elif is_hold_action:
                # --- HOLD ACTION PENALTY ---
                # Patient remains in the queue. Only penalize for increased wait time.
                wait_steps = self.current_step - p_data['Arrival_Step']
                reward -= 0.1 * wait_steps # Minor, cumulative penalty for delay
                info['status'] = f"P{p_id} held in queue (Wait: {wait_steps})."

        # --- 2. Environment Progression (Time Increment) ---
        self.current_step += 1
        
        # Simulate patient finishing/no-show (Simplified: just clear the oldest booked slot to open up space)
        # In a real model, this is where the schedule would be processed according to real time
        self._simulate_slot_completion()
        
        # --- 3. Introduce Next Patient Request ---
        self._get_next_patient_request()
        
        # --- 4. Termination Check ---
        if self.current_step >= self.max_steps_per_episode and not self.patient_queue:
            terminated = True
        
        # --- 5. Return ---
        observation = self._get_obs()
        self.cumulative_reward += reward
        
        # Note: 'Truncated' is used for non-terminal episode end (e.g., reaching max steps)
        truncated = self.current_step >= self.max_steps_per_episode and self.patient_queue # If log finished but queue remains

        return observation, reward, terminated, truncated, info

    def _simulate_slot_completion(self):
        """
        Simulates the passage of time by clearing a small number of the earliest
        booked slots to represent fulfilled appointments and calculating metrics.
        
        Simplified: We just clear the first occupied slot for each provider.
        """
        for p_idx in range(NUM_PROVIDERS):
            # Find the first booked slot
            booked_slots = np.where(self.schedule[p_idx, :] > 0)[0]
            
            if booked_slots.size > 0:
                # Clear the first booked slot
                slot_to_clear = booked_slots[0]
                self.schedule[p_idx, slot_to_clear] = 0
            else:
                self.total_idle_slots += 1 # Provider idle time penalty

    def reset(self, seed=None, options=None):
        """Resets the environment to an initial state."""
        super().reset(seed=seed)
        
        # Reset pointers and data
        self.log_pointer = 0
        self.current_step = 0
        self.patient_queue.clear()
        self.patient_data.clear()
        
        self._initialize_system_metrics()
        self._initialize_schedule()
        
        # Load the first patient request to start the episode
        self._get_next_patient_request() 

        observation = self._get_obs()
        info = {"status": "Environment reset and initialized."}

        return observation, info

# --- DQN TRAINING SCRIPT ---

if __name__ == "__main__":
    # --- 1. Setup Environment and Logger ---
    
    # Create the environment. make_vec_env handles vectorization (running multiple copies),
    # which is often necessary for stable DRL training.
    # The environment will read from the generated CSV file.
    env = make_vec_env(DQNHealthcareSchedulerEnv, n_envs=1, env_kwargs={'render_mode': 'console'})

    # Configure the logger (results will be saved in 'dqn_scheduling_logs')
    # This allows you to track progress via TensorBoard
    log_path = "./dqn_scheduling_logs/"
    new_logger = configure(log_path, ["stdout", "tensorboard"])

    # --- 2. Initialize and Configure DQN Agent ---
    
    model = DQN("MlpPolicy", 
                env, 
                learning_rate=1e-4, # Slower learning rate for stability
                buffer_size=10000,   # Size of the replay buffer (experience memory)
                learning_starts=100, # Start training after 100 steps of random actions
                batch_size=32,
                tau=1.0, # Soft update coefficient for the target network (1.0 means hard update)
                gamma=0.99, # Discount factor (prioritizes long-term rewards)
                train_freq=4, # Train every 4 steps
                gradient_steps=1,
                exploration_fraction=0.1, # Fraction of entire training period over which exploration decreases
                exploration_final_eps=0.05, # Final value of epsilon
                verbose=1,
                policy_kwargs=dict(net_arch=[64, 64])) # Simple 2-layer neural network
    
    model.set_logger(new_logger)
    
    print("\n--- Starting DQN Agent Training ---")
    
    # --- 3. Train the Agent ---
    
    # Train for 100,000 timesteps (100,000 decisions/patient arrivals)
    TOTAL_TIMESTEPS = 100000
    try:
        model.learn(total_timesteps=TOTAL_TIMESTEPS, log_interval=100)
    except Exception as e:
        print(f"\nAn error occurred during training: {e}")
        print("Ensure you ran 'patient_log_generator.py' and that the CSV file exists.")

    print("--- Training Complete ---")
    
    # --- 4. Save and Evaluate ---
    model_save_path = "dqn_scheduler_model.zip"
    model.save(model_save_path)
    print(f"Model saved to {model_save_path}")

    # You can load the model later using:
    # loaded_model = DQN.load(model_save_path, env=env)
    
    # --- Simple Evaluation Run ---
    
    # Safely handle the return value of env.reset() from the VecEnv wrapper
    reset_result = env.reset()
    if isinstance(reset_result, tuple):
        obs, _ = reset_result
    else:
        obs = reset_result
    
    episode_reward = 0
    
    print("\n--- Starting Evaluation Run (50 Steps) ---")
    for i in range(50):
        action, _states = model.predict(obs, deterministic=True)
        
        # FIX: Check the length of the step result to correctly unpack 4 or 5 values
        step_result = env.step(action)
        
        if len(step_result) == 5:
            # Standard Gymnasium/SB3 5-tuple: (obs, reward, terminated, truncated, info)
            obs, reward, terminated, truncated, info = step_result
            is_done = terminated[0] or truncated[0]
        elif len(step_result) == 4:
            # Older Gym/SB3 4-tuple: (obs, reward, done, info)
            obs, reward, done_array, info = step_result
            is_done = done_array[0]
        else:
            raise ValueError(f"Unexpected number of values returned by env.step(): {len(step_result)}")
            
        # The reward is always an array for VecEnv (n_envs=1)
        episode_reward += reward[0] 
        
        # Check termination status
        if is_done:
            break
            
    print(f"\nEvaluation Finished. Total Reward in 50 steps: {episode_reward:.2f}")
    env.close()