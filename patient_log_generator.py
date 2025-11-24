import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# --- Simulation Parameters ---
START_DATE = datetime(2025, 1, 1, 8, 0, 0) # Start of the simulation
NUM_DAYS = 30
AVG_DAILY_REQUESTS = 50
SIMULATION_STEPS = 1000 # Number of discrete decision steps/events
OUTPUT_FILENAME = 'synthetic_appointment_requests.csv'

# --- Distribution Parameters ---
# Patient Priority (1=Low, 5=High)
PRIORITY_WEIGHTS = [0.1, 0.2, 0.4, 0.2, 0.1] # Weighted distribution
PRIORITY_CHOICES = [1, 2, 3, 4, 5]

# Requested Appointment Duration (Minutes)
# This is the *requested* duration, not the actual stochastic service time
REQUESTED_DURATION_MEAN = 30
REQUESTED_DURATION_STD = 10
MIN_DURATION = 15
MAX_DURATION = 60

# Max Acceptable Wait Time (Days)
MAX_WAIT_TIME_CHOICES = [1, 3, 5, 7, 14]
MAX_WAIT_TIME_WEIGHTS = [0.05, 0.2, 0.5, 0.2, 0.05]


def generate_patient_log(num_steps):
    """
    Generates a synthetic log of patient requests based on defined distributions.
    """
    log_data = []
    patient_id_counter = 1
    current_time_step = 0

    print(f"Generating {num_steps} synthetic patient requests...")

    for i in range(num_steps):
        # 1. Determine patient arrival time (using step as proxy for time)
        arrival_time = START_DATE + timedelta(minutes=i * 15) # Assuming 15-minute decision intervals
        
        # 2. Generate Patient Characteristics
        priority = random.choices(PRIORITY_CHOICES, PRIORITY_WEIGHTS, k=1)[0]
        
        # Generate duration and clamp between min/max
        duration = int(np.random.normal(REQUESTED_DURATION_MEAN, REQUESTED_DURATION_STD))
        duration = max(MIN_DURATION, min(MAX_DURATION, duration))
        
        max_lead_time_days = random.choices(MAX_WAIT_TIME_CHOICES, MAX_WAIT_TIME_WEIGHTS, k=1)[0]
        
        # Determine the earliest and latest acceptable appointment date
        earliest_date = arrival_time + timedelta(hours=4) # Can't be today
        latest_date = arrival_time + timedelta(days=max_lead_time_days)
        
        log_data.append({
            'Request_ID': patient_id_counter,
            'Arrival_Step': i,
            'Request_Timestamp': arrival_time.strftime('%Y-%m-%d %H:%M:%S'),
            'Priority_Score': priority,
            'Requested_Duration_Min': duration,
            'Max_Lead_Time_Days': max_lead_time_days,
            'Latest_Acceptable_Date': latest_date.strftime('%Y-%m-%d %H:%M:%S'),
            # Simulation specific (Not used for RL decision, but for reward calculation)
            'Stochastic_Service_Time_Mean': duration * 1.1, # Actual service time tends to be longer
            'No_Show_Probability': 0.15 + (0.02 * (max_lead_time_days - 7)) # Higher no-show for longer waits
        })
        
        patient_id_counter += 1
        current_time_step += 1

    df = pd.DataFrame(log_data)
    df.to_csv(OUTPUT_FILENAME, index=False)
    print(f"\nSuccessfully generated {len(df)} patient requests and saved to {OUTPUT_FILENAME}")
    return df

if __name__ == "__main__":
    patient_requests_df = generate_patient_log(SIMULATION_STEPS)
    # print(patient_requests_df.head())