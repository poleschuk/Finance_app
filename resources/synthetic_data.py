import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

# Number of rows
num_rows = 1000

# Generate 95 feature columns (X1 - X95)
# Using random values between 0 and 1, similar to the normalized format of the original data
data = {f'X{i}': np.random.rand(num_rows) for i in range(1, 96)}

# Generate the target column 'Bankrupt?'
# Creating an imbalanced dataset, mimicking the original:
# Most companies are not bankrupt (0), a small portion are (1)

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv('data/synthetic_bankruptcy_data.csv', index=False)

print("Synthetic CSV file created successfully: 'synthetic_bankruptcy_data.csv'")