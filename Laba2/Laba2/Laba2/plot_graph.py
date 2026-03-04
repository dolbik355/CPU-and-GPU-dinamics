import pandas as pd
import matplotlib.pyplot as plt
import os

# Название файла
filename = 'kmeans_results.csv'

# Если файл не найден рядом, скрипт попросит перетащить его в окно
if not os.path.exists(filename):
    print(f"Файл '{filename}' не найден в текущей папке.")
    print("Перетащите файл kmeans_results.csv в это окно и нажмите Enter:")
    user_path = input().strip('"')
    if os.path.exists(user_path):
        filename = user_path
    else:
        print("Ошибка: файл не найден.")
        input("Нажмите Enter для выхода...")
        exit()

print("Загрузка данных...")
df = pd.read_csv(filename)

print("Построение графика...")

# Настройка графика
plt.figure(figsize=(10, 7))
scatter = plt.scatter(df['Attr1'], df['Attr2'], c=df['Cluster'], cmap='viridis', s=10, alpha=0.6)

plt.title('Результат K-Means (Цвет = Кластер)')
plt.xlabel('Атрибут 1')
plt.ylabel('Атрибут 2')
plt.colorbar(scatter, label='Номер кластера')
plt.grid(True)

# Сохраняем картинку
plt.savefig('graph.png')
print("График сохранен в файл graph.png!")

# Показываем на экране
plt.show()