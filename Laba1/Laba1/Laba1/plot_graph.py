import pandas as pd
import matplotlib.pyplot as plt
import os

filename = 'kmeans_results.csv'

if not os.path.exists(filename):
    print(f"Файл '{filename}' не найден.")
    print("Перетащите файл kmeans_results.csv в это окно и нажмите Enter:")
    user_path = input().strip('"')
    if os.path.exists(user_path):
        filename = user_path
    else:
        print("Ошибка: файл не найден.")
        exit()

print("Загрузка данных...")
df = pd.read_csv(filename)

print(f"Загружено {len(df)} точек. Построение графика...")

# График
plt.figure(figsize=(12, 8))
scatter = plt.scatter(df['Attr1'], df['Attr2'], c=df['Cluster'], cmap='viridis', s=10, alpha=0.6)

plt.title(f'Lab 1: K-Means CPU Result (N={len(df)}, Projection Attr1 vs Attr2)')
plt.xlabel('Attr 1')
plt.ylabel('Attr 2')
plt.colorbar(scatter, label='Cluster ID')
plt.grid(True)

plt.savefig('lab1_visualization.png')
print("График сохранен в 'lab1_visualization.png'")

plt.show()