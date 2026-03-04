import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Название файла, который создал C++
filename = 'kmeans_results.csv'

print(f"Loading data from {filename}...")

try:
    # Читаем данные
    # У нас M=6 атрибутов. Pandas сам поймет названия из заголовка файла.
    df = pd.read_csv(filename)
    
    print(f"Loaded {len(df)} points.")
    print("Building graph...")

    # --- НАСТРОЙКА ГРАФИКА ---
    # Так как атрибутов 6 (M=6), мы не можем нарисовать 6-мерное пространство на 2D экране.
    # Поэтому мы рисуем проекцию: Attr1 vs Attr2 (или любые другие пары).
    
    # Выберем первые два атрибута для осей X и Y
    x_axis = 'Attr1'
    y_axis = 'Attr2'

    plt.figure(figsize=(12, 8))
    
    # Рисуем точки. 
    # c=df['Cluster'] - цвет точки зависит от номера кластера
    # cmap='viridis' - цветовая схема (можно менять на 'rainbow', 'plasma')
    # s=10 - размер точки
    # alpha=0.6 - прозрачность
    scatter = plt.scatter(df[x_axis], df[y_axis], c=df['Cluster'], cmap='viridis', s=10, alpha=0.6)
    
    # Рисуем центры кластеров (если мы их тоже сохранили бы, но они в h_centers_gpu)
    # Для простоты мы просто рисуем точки.
    
    # Оформление
    plt.title(f'K-Means Clustering Results (N={len(df)}, Projection: {x_axis} vs {y_axis})', fontsize=16)
    plt.xlabel(x_axis, fontsize=12)
    plt.ylabel(y_axis, fontsize=12)
    
    # Добавляем цветовую легенду
    plt.colorbar(scatter, label='Cluster ID')
    
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    # Сохраняем картинку в файл
    output_image = 'kmeans_visualization.png'
    plt.savefig(output_image, dpi=300)
    print(f"Graph saved to {output_image}")
    
    # Показываем график в окне
    plt.show()

except FileNotFoundError:
    print("Error: File 'kmeans_results.csv' not found.")
    print("Please run the C++ program first to generate the data.")
except Exception as e:
    print(f"An error occurred: {e}")