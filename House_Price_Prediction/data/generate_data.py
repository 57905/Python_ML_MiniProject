"""
Generates a synthetic but realistic house price dataset and saves it as house_data.csv.
Run this once to (re)create the dataset used throughout the project.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 2000

area = np.random.randint(500, 8000, N)
bedrooms = np.random.randint(1, 6, N)
bathrooms = np.random.randint(1, 4, N)
stories = np.random.randint(1, 4, N)
parking = np.random.randint(0, 4, N)

mainroad = np.random.choice(["yes", "no"], N, p=[0.75, 0.25])
guestroom = np.random.choice(["yes", "no"], N, p=[0.3, 0.7])
basement = np.random.choice(["yes", "no"], N, p=[0.35, 0.65])
hotwaterheating = np.random.choice(["yes", "no"], N, p=[0.1, 0.9])
airconditioning = np.random.choice(["yes", "no"], N, p=[0.4, 0.6])
prefarea = np.random.choice(["yes", "no"], N, p=[0.25, 0.75])
furnishingstatus = np.random.choice(
    ["furnished", "semi-furnished", "unfurnished"], N, p=[0.3, 0.4, 0.3]
)

# Build price with a believable formula + noise
price = (
    area * 350
    + bedrooms * 150000
    + bathrooms * 200000
    + stories * 120000
    + parking * 80000
    + (mainroad == "yes") * 250000
    + (guestroom == "yes") * 100000
    + (basement == "yes") * 150000
    + (hotwaterheating == "yes") * 90000
    + (airconditioning == "yes") * 300000
    + (prefarea == "yes") * 400000
    + np.where(furnishingstatus == "furnished", 200000,
               np.where(furnishingstatus == "semi-furnished", 100000, 0))
    + np.random.normal(0, 250000, N)
)
price = np.clip(price, 300000, None).round(-3)  # round to nearest 1000

df = pd.DataFrame({
    "area": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "stories": stories,
    "mainroad": mainroad,
    "guestroom": guestroom,
    "basement": basement,
    "hotwaterheating": hotwaterheating,
    "airconditioning": airconditioning,
    "parking": parking,
    "prefarea": prefarea,
    "furnishingstatus": furnishingstatus,
    "price": price.astype(int),
})

# introduce a handful of missing values to make cleaning notebook meaningful
for col in ["area", "bathrooms", "furnishingstatus"]:
    idx = np.random.choice(df.index, size=15, replace=False)
    df.loc[idx, col] = np.nan

df.to_csv("house_data.csv", index=False)
print("Saved house_data.csv with shape", df.shape)
