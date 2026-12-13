import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Set seed
np.random.seed(42)

# Part 1: Generate the data
days = np.arange(1, 101)

temperatures = np.random.normal(loc=75, scale=10, size=100)
temperatures = np.round(temperatures, 1)

ice_cream_sales = (temperatures * 4) + np.random.normal(0, 20, 100)
coffee_sales = (400 - (temperatures * 3)) + np.random.normal(0, 15, 100)

ice_cream_sales = np.maximum(ice_cream_sales, 0)
coffee_sales = np.maximum(coffee_sales, 0)

print(f"First 5 temperatures: {temperatures[:5]}")


# Part 2: Organize the data
df = pd.DataFrame({
    'Day': days,
    'Temperature': temperatures,
    'Ice_Cream': np.round(ice_cream_sales),
    'Coffee': np.round(coffee_sales)
})

df['Total_Sales'] = df['Ice_Cream'] + df['Coffee']

heatwave_df = df[df['Temperature'] > 85]

best_day = df[df['Total_Sales'] == df['Total_Sales'].max()]

print("\nOur Best Sales Day:")
print(best_day)


# Part 3: Visualize the data
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Scatter plot
ax1.scatter(
    df['Temperature'],
    df['Ice_Cream'],
    color='blue',
    alpha=0.6,
    label='Ice Cream'
)

ax1.scatter(
    df['Temperature'],
    df['Coffee'],
    color='brown',
    alpha=0.6,
    label='Coffee'
)

ax1.set_title('Sales Volume vs. Temperature')
ax1.set_xlabel('Temperature (°F)')
ax1.set_ylabel('Items Sold')
ax1.legend()
ax1.grid(True, alpha=0.3)


# Line graph
ax2.plot(
    df['Day'],
    df['Total_Sales'],
    color='green',
    linewidth=2
)

ax2.set_title('Total Daily Sales Over 100 Days')
ax2.set_xlabel('Day')
ax2.set_ylabel('Total Items Sold')
ax2.grid(True, alpha=0.3)
ax3=ax2.twinx()
ax3.set_ylabel('Temperature (degF)')
ax3.plot(df['Day'], df['Temperature'], color='red')

plt.tight_layout()
plt.show()

lemonade_sales = (temperatures * 5) + np.random.normal(0, 20, 100)
lemonade_sales = np.maximum(lemonade_sales, 0)

df['Lemonade'] = np.round(lemonade_sales)

df['Total_Sales'] = df['Ice_Cream'] + df['Coffee'] + df['Lemonade']

plt.figure(figsize=(10, 5))

plt.plot(df['Day'], df['Ice_Cream'], label='Ice Cream')
plt.plot(df['Day'], df['Coffee'], label='Coffee')
plt.plot(df['Day'], df['Lemonade'], label='Lemonade')

plt.title('Ice Cream, Coffee, and Lemonade Sales Over 100 Days')
plt.xlabel('Day')
plt.ylabel('Items Sold')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()