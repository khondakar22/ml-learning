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


# Step 1: Implementing the Thompson Sampling algorithm
import math
class ThompsonSampling:
    def __init__(self, n_ads):
        self.n_ads = n_ads
        self.ads_selected = []
        self.n_selections = [0] * n_ads
        self.sums_of_rewards = [0] * n_ads
        self.total_reward = 0
        self.successes = [0] * n_ads
        self.failures = [0] * n_ads

    def select_ad(self):
        ad = 0
        max_random = 0
        for i in range(self.n_ads):
            random_beta = np.random.beta(self.successes[i] + 1, self.failures[i] + 1)
            if random_beta > max_random:
                max_random = random_beta
                ad = i
        return ad
    def update(self, ad, reward):
        self.ads_selected.append(ad)
        self.n_selections[ad] += 1
        self.sums_of_rewards[ad] += reward
        self.total_reward += reward
        if reward == 1:
            self.successes[ad] += 1
        else:
            self.failures[ad] += 1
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
    def get_upper_bound(self, ad):
        if self.n_selections[ad] > 0:
            average_reward = self.sums_of_rewards[ad] / self.n_selections[ad]
            delta_i = math.sqrt(3/2 * math.log(self.get_round_number() + 1) / self.n_selections[ad])
            upper_bound = average_reward + delta_i
        else:
            upper_bound = 1e400
        return upper_bound
    def get_max_upper_bound(self):
        max_upper_bound = 0
        for i in range(self.n_ads):
            if self.n_selections[i] > 0:
                average_reward = self.sums_of_rewards[i] / self.n_selections[i]
                delta_i = math.sqrt(3/2 * math.log(self.get_round_number() + 1) / self.n_selections[i])
                upper_bound = average_reward + delta_i
            else:
                upper_bound = 1e400
            if upper_bound > max_upper_bound:
                max_upper_bound = upper_bound
        return max_upper_bound
    def get_ad_with_max_upper_bound(self):
        ad = 0
        max_upper_bound = 0
        for i in range(self.n_ads):
            upper_bound = self.get_upper_bound(i)
            if upper_bound > max_upper_bound:
                max_upper_bound = upper_bound
                ad = i
        return ad
    def get_ad_with_min_upper_bound(self):
        ad = 0
        min_upper_bound = float('inf')
        for i in range(self.n_ads):
            upper_bound = self.get_upper_bound(i)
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
    def get_successes(self):
        return self.successes
    def get_failures(self):
        return self.failures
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


# Step 2: Fitting the model to the dataset
n_ads = 10
n_rounds = 10000
thompson_sampling = ThompsonSampling(n_ads)
for n in range(n_rounds):
    ad = thompson_sampling.select_ad()
    reward = dataset.values[n, ad]
    thompson_sampling.update(ad, reward)
# Step 3: Visualising the results
plt.figure(figsize=(12, 6))
plt.hist(thompson_sampling.ads_selected, bins=n_ads, edgecolor='black')
plt.title('Histogram of Ads Selected')
plt.xlabel('Ads')
plt.ylabel('Number of times each ad was selected')
plt.xticks(range(n_ads))
plt.show()
# Step 4: Visualising the results with Seaborn
plt.figure(figsize=(12, 6))
sns.histplot(thompson_sampling.ads_selected, bins=n_ads, kde=True, color='blue', edgecolor='black')
plt.title('Histogram of Ads Selected with Seaborn')
plt.xlabel('Ads')
plt.ylabel('Number of times each ad was selected')
plt.xticks(range(n_ads))
plt.show()
# Step 5: Visualising the results with Seaborn and Matplotlib
plt.figure(figsize=(12, 6))
sns.histplot(thompson_sampling.ads_selected, bins=n_ads, kde=True, color='blue', edgecolor='black')
plt.title('Histogram of Ads Selected with Seaborn and Matplotlib')
plt.xlabel('Ads')
plt.ylabel('Number of times each ad was selected')
plt.xticks(range(n_ads))
plt.show()
# Step 6: Visualising the results with Seaborn and Matplotlib with KDE
plt.figure(figsize=(12, 6))
sns.histplot(thompson_sampling.ads_selected, bins=n_ads, kde=True, color='blue', edgecolor='black')
plt.title('Histogram of Ads Selected with Seaborn and Matplotlib with KDE')
plt.xlabel('Ads')
plt.ylabel('Number of times each ad was selected')
plt.xticks(range(n_ads))
plt.show()

# Another way to implement the Thompson Sampling algorithm
N = 500  # Number of rounds
d = 10  # Number of ads
ads_selected = []
numbers_of_rewards_1 = [0] * d
numbers_of_rewards_0 = [0] * d
total_reward = 0
for n in range(0, N):
    ad = 0
    max_random = 0
    for i in range(0, d):
        random_beta = np.random.beta(numbers_of_rewards_1[i] + 1, numbers_of_rewards_0[i] + 1)
        if random_beta > max_random:
            max_random = random_beta
            ad = i
    ads_selected.append(ad)
    reward = dataset.values[n, ad]
    if reward == 1:
        numbers_of_rewards_1[ad] += 1
    else:
        numbers_of_rewards_0[ad] += 1
    total_reward += reward
# Step 7: Visualising the results
plt.figure(figsize=(12, 6))
plt.hist(ads_selected, bins=np.arange(0, d + 1) - 0.5, density=True, alpha=0.7, color='blue')
plt.xticks(range(d))
plt.xlabel('Ads')
plt.ylabel('Number of times each ad was selected')
plt.title('Histogram of Ads Selected (Thompson Sampling)')
plt.grid(axis='y', alpha=0.75)
plt.show()
# Step 8: Visualising the results with Seaborn
plt.figure(figsize=(12, 6))
sns.histplot(ads_selected, bins=np.arange(0, d + 1) - 0.5, kde=True, color='blue', edgecolor='black')
plt.title('Histogram of Ads Selected with Seaborn (Thompson Sampling)')
plt.xlabel('Ads')
plt.ylabel('Number of times each ad was selected')
plt.xticks(range(d))
plt.grid(axis='y', alpha=0.75)
plt.show()
# Step 9: Visualising the results with Seaborn and Matplotlib
plt.figure(figsize=(12, 6))
sns.histplot(ads_selected, bins=np.arange(0, d + 1) - 0.5, kde=True, color='blue', edgecolor='black')
plt.title('Histogram of Ads Selected with Seaborn and Matplotlib (Thompson Sampling)')
plt.xlabel('Ads')
plt.ylabel('Number of times each ad was selected')
plt.xticks(range(d))
plt.grid(axis='y', alpha=0.75)
plt.show()
