import multiprocessing
multiprocessing.set_start_method('fork', force=True)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import os
# Setting the style for seaborn
sns.set_theme(style="whitegrid")
# Print the current working directory
print("Current Working Directory:", os.getcwd())

# Data preprocessing
# Importing the dataset
dataset = pd.read_csv('Ads_CTR_Optimisation.csv')

# Step 1: Implementing the UCB algorithm
import math
class UCB:
    def __init__(self, n_ads):
        self.n_ads = n_ads
        self.ads_selected = []
        self.n_selections = [0] * n_ads
        self.sums_of_rewards = [0] * n_ads
        self.total_reward = 0

    def select_ad(self, round_number):
        ad = 0
        max_upper_bound = 0
        for i in range(self.n_ads):
            if self.n_selections[i] > 0:
                average_reward = self.sums_of_rewards[i] / self.n_selections[i]
                delta_i = math.sqrt(3/2 * math.log(round_number + 1) / self.n_selections[i])
                upper_bound = average_reward + delta_i
            else:
                upper_bound = 1e400  # A large number to ensure exploration
            if upper_bound > max_upper_bound:
                max_upper_bound = upper_bound
                ad = i
        return ad
    def update(self, ad, reward):
        self.ads_selected.append(ad)
        self.n_selections[ad] += 1
        self.sums_of_rewards[ad] += reward
        self.total_reward += reward
    def get_total_reward(self):
        return self.total_reward
    def get_ads_selected(self):
        return self.ads_selected
    def get_n_selections(self):
        return self.n_selections
    def get_sums_of_rewards(self):
        return self.sums_of_rewards
    def get_n_ads(self):
        return self.n_ads
    def get_round_number(self):
        return len(self.ads_selected)
    def get_average_reward(self):   
        return [self.sums_of_rewards[i] / self.n_selections[i] if self.n_selections[i] > 0 else 0 for i in range(self.n_ads)]
    def get_upper_bound(self, ad, round_number):
        if self.n_selections[ad] > 0:
            average_reward = self.sums_of_rewards[ad] / self.n_selections[ad]
            delta_i = math.sqrt(3/2 * math.log(round_number + 1) / self.n_selections[ad])
            upper_bound = average_reward + delta_i
        else:
            upper_bound = 1e400
        return upper_bound
    def get_max_upper_bound(self, round_number):    
        max_upper_bound = 0
        for i in range(self.n_ads):
            upper_bound = self.get_upper_bound(i, round_number)
            if upper_bound > max_upper_bound:
                max_upper_bound = upper_bound
        return max_upper_bound
    def get_ad_with_max_upper_bound(self, round_number):
        ad = 0
        max_upper_bound = 0
        for i in range(self.n_ads):
            upper_bound = self.get_upper_bound(i, round_number)
            if upper_bound > max_upper_bound:
                max_upper_bound = upper_bound
                ad = i
        return ad
    def get_ad_with_min_upper_bound(self, round_number):
        ad = 0
        min_upper_bound = float('inf')
        for i in range(self.n_ads):
            upper_bound = self.get_upper_bound(i, round_number)
            if upper_bound < min_upper_bound:
                min_upper_bound = upper_bound
                ad = i
        return ad
    def get_ad_with_max_average_reward(self):
        ad = 0
        max_average_reward = 0
        for i in range(self.n_ads):
            average_reward = self.sums_of_rewards[i] / self.n_selections[i] if self.n_selections[i] > 0 else 0
            if average_reward > max_average_reward:
                max_average_reward = average_reward
                ad = i
        return ad
    def get_ad_with_min_average_reward(self):
        ad = 0
        min_average_reward = float('inf')
        for i in range(self.n_ads):
            average_reward = self.sums_of_rewards[i] / self.n_selections[i] if self.n_selections[i] > 0 else 0
            if average_reward < min_average_reward:
                min_average_reward = average_reward
                ad = i
        return ad
    def get_ad_with_max_total_reward(self):
        ad = 0
        max_total_reward = 0
        for i in range(self.n_ads):
            total_reward = self.sums_of_rewards[i]
            if total_reward > max_total_reward:
                max_total_reward = total_reward
                ad = i
        return ad
    def get_ad_with_min_total_reward(self):
        ad = 0
        min_total_reward = float('inf')
        for i in range(self.n_ads):
            total_reward = self.sums_of_rewards[i]
            if total_reward < min_total_reward:
                min_total_reward = total_reward
                ad = i
        return ad
    def get_ad_with_max_n_selections(self):
        ad = 0
        max_n_selections = 0
        for i in range(self.n_ads):
            n_selections = self.n_selections[i]
            if n_selections > max_n_selections:
                max_n_selections = n_selections
                ad = i
        return ad
    def get_ad_with_min_n_selections(self):
        ad = 0
        min_n_selections = float('inf')
        for i in range(self.n_ads):
            n_selections = self.n_selections[i]
            if n_selections < min_n_selections:
                min_n_selections = n_selections
                ad = i
        return ad
    
# Step 2: Fitting the UCB model to the dataset
import time
start_time = time.time()
n_ads = dataset.shape[1]
n_rounds = dataset.shape[0]
ucb = UCB(n_ads)
for n_round in range(n_rounds):
    ad = ucb.select_ad(n_round)
    reward = dataset.values[n_round, ad]
    ucb.update(ad, reward)
end_time = time.time()
print("Time taken to fit the UCB model:", end_time - start_time, "seconds")
# Step 3: Visualising the results
plt.figure(figsize=(12, 6))
plt.hist(ucb.ads_selected, bins=np.arange(0, n_ads + 1) - 0.5, density=True, alpha=0.7, color='blue')
plt.xticks(range(n_ads))
plt.xlabel('Ads')
plt.ylabel('Selection Probability')
plt.title('Histogram of Ads Selections (UCB)')
plt.grid(axis='y', alpha=0.75)
plt.show()
# Step 4: Visualising the results
plt.figure(figsize=(12, 6))
plt.hist(ucb.sums_of_rewards, bins=np.arange(0, int(max(ucb.sums_of_rewards)) + 1) - 0.5, density=True, alpha=0.7, color='blue')
plt.xticks(range(int(max(ucb.sums_of_rewards)) + 1))
plt.xlabel('Ads')
plt.ylabel('Total Reward')
plt.title('Histogram of Ads Total Rewards (UCB)')
plt.grid(axis='y', alpha=0.75)
plt.show()
# Step 5: Visualising the results
plt.figure(figsize=(12, 6))
plt.hist(ucb.n_selections, bins=np.arange(0, int(max(ucb.n_selections)) + 1) - 0.5, density=True, alpha=0.7, color='blue')
plt.xticks(range(int(max(ucb.n_selections)) + 1))
plt.xlabel('Ads')
plt.ylabel('Number of Selections')
plt.title('Histogram of Ads Number of Selections (UCB)')
plt.grid(axis='y', alpha=0.75)
plt.show()
# Step 6: Visualising the results
plt.figure(figsize=(12, 6))
plt.hist(ucb.get_average_reward(), bins=np.arange(0, int(max(ucb.get_average_reward())) + 1) - 0.5, density=True, alpha=0.7, color='blue')
plt.xticks(range(int(max(ucb.get_average_reward())) + 1))
plt.xlabel('Ads')
plt.ylabel('Average Reward')
plt.title('Histogram of Ads Average Rewards (UCB)')
plt.grid(axis='y', alpha=0.75)
plt.show()

# Another way to implement the UCB algorithm
N = 1000  # Number of rounds
d = 10  # Number of ads
ads_selected = []
numbers_of_selections = [0] * d
sums_of_rewards = [0] * d
total_reward = 0
for n in range(0, N):
    ad = 0
    max_upper_bound = 0
    for i in range(0, d):
        if numbers_of_selections[i] > 0:
            average_reward = sums_of_rewards[i] / numbers_of_selections[i]
            delta_i = math.sqrt(3/2 * math.log(n + 1) / numbers_of_selections[i])
            upper_bound = average_reward + delta_i
        else:
            upper_bound = 1e400
        if upper_bound > max_upper_bound:
            max_upper_bound = upper_bound
            ad = i
    ads_selected.append(ad)
    numbers_of_selections[ad] += 1
    reward = dataset.values[n, ad]
    sums_of_rewards[ad] += reward
    total_reward += reward
# Step 7: Visualising the results
plt.figure(figsize=(12, 6))
plt.hist(ads_selected, bins=np.arange(0, d + 1) - 0.5, density=True, alpha=0.7, color='blue')
plt.xticks(range(d))
plt.xlabel('Ads')
plt.ylabel('Selection Probability')
plt.title('Histogram of Ads Selections (UCB)')
plt.grid(axis='y', alpha=0.75)
plt.show()

