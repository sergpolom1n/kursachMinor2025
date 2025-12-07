import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify
import json
import os
import random
from scipy.optimize import minimize

# 1. Модуль генерации и подготовки данных
class HouseDataGenerator:
    def __init__(self, n_samples=1000):
        self.n_samples = n_samples
        self.features = ['area', 'floors', 'material', 'size', 'roof_type',
                         'foundation_type', 'windows_area', 'interior_finish', 'exterior_finish']
        
    def generate_synthetic_data(self):
        """
        Генерация синтетических данных о деревянных домах с новыми параметрами
        """
        np.random.seed(42)
        
        # Основные параметры
        area = np.random.uniform(50, 300, self.n_samples)  # площадь дома в м²
        floors = np.random.choice([1, 2], self.n_samples, p=[0.6, 0.4])  # количество этажей
        
        # Материалы (1-Брус, 2-Профилированный брус, 3-Бревно, 4-Оцилиндрованное бревно)
        material = np.random.choice([1, 2, 3, 4], self.n_samples, p=[0.3, 0.3, 0.2, 0.2])
        
        # Размер бруса/бревна (зависит от материала)
        size = np.zeros(self.n_samples, dtype=int)
        for i in range(self.n_samples):
            if material[i] == 1:  # Брус
                size[i] = np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])  # 150*150, 150*200, 200*200
            elif material[i] == 2:  # Профилированный брус
                size[i] = np.random.choice([1, 2, 3], p=[0.3, 0.5, 0.2])  # 145*145, 145*195, 195*195
            else:  # Бревно и Оцилиндрованное бревно
                size[i] = np.random.choice([1, 2, 3], p=[0.2, 0.5, 0.3])  # 200мм, 220мм, 240мм
        
        # Типы крыши (1-Односкатная, 2-Двускатная, 3-Трехскатная, 4-Ломаная)
        roof_type = np.random.choice([1, 2, 3, 4], self.n_samples, p=[0.1, 0.5, 0.2, 0.2])
        
        # Типы фундамента (1-Свайный, 2-Ленточный, 3-Плитный)
        foundation_type = np.random.choice([1, 2, 3], self.n_samples, p=[0.3, 0.5, 0.2])
        
        # Площадь окон
        windows_area = area * 0.15 * np.random.uniform(0.8, 1.2, self.n_samples)
        
        # Внутренняя отделка (1-Без отделки, 2-Черновая, 3-Стандартная, 4-Премиум, 5-Элитная)
        interior_finish = np.random.choice([1, 2, 3, 4, 5], self.n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1])
        
        # Внешняя отделка (1-Без отделки, 2-Обшивка вагонкой, 3-Блок-хаус, 4-Имитация бруса, 5-Фасадные панели, 6-Окраска)
        exterior_finish = np.random.choice([1, 2, 3, 4, 5, 6], self.n_samples, p=[0.2, 0.3, 0.2, 0.1, 0.1, 0.1])
        
        # Расчет стоимости по эмпирическим формулам
        base_price_per_m2 = 25000  # базовая стоимость за м² для минимальной комплектации
        
        # Коэффициенты для разных материалов
        material_coeff = np.array([1.0, 1.2, 1.1, 1.3])[material-1]  # Брус, Проф. брус, Бревно, Оцил. бревно
        
        # Коэффициенты для размеров материалов
        size_coeff = np.zeros(self.n_samples)
        for i in range(self.n_samples):
            if material[i] in [1, 2]:  # Брус и профилированный брус
                size_coeff[i] = np.array([1.0, 1.2, 1.5])[size[i]-1]  # 150*150/145*145, 150*200/145*195, 200*200/195*195
            else:  # Бревно и оцилиндрованное бревно
                size_coeff[i] = np.array([1.0, 1.2, 1.4])[size[i]-1]  # 200мм, 220мм, 240мм
        
        # Коэффициенты для типа крыши
        roof_coeff = np.array([0.8, 1.0, 1.3, 1.5])[roof_type-1]  # Односкатная, Двускатная, Трехскатная, Ломаная
        
        # Коэффициенты для фундамента
        foundation_coeff = np.array([0.8, 1.0, 1.4])[foundation_type-1]  # Свайный, Ленточный, Плитный
        
        # Коэффициенты для отделки
        interior_coeff = np.array([0.8, 1.0, 1.3, 1.7, 2.2])[interior_finish-1]  # Без отделки, Черновая, Стандартная, Премиум, Элитная
        exterior_coeff = np.array([0.8, 1.0, 1.2, 1.3, 1.5, 1.1])[exterior_finish-1]  # Без отделки, Вагонка, Блок-хаус, Имитация бруса, Панели, Окраска
        
        # Расчет стоимости по компонентам
        structure_cost = area * base_price_per_m2 * material_coeff * size_coeff
        roof_cost = area * 6000 * roof_coeff
        foundation_cost = area * 8000 * foundation_coeff
        windows_cost = windows_area * 4500
        interior_cost = area * 4000 * interior_coeff
        exterior_cost = area * 3500 * exterior_coeff
        
        # Общая стоимость с добавлением случайной погрешности
        total_cost = structure_cost + roof_cost + foundation_cost + windows_cost + interior_cost + exterior_cost
        total_cost += np.random.normal(0, total_cost * 0.05, self.n_samples)  # добавление шума
        
        # Создание DataFrame
        data = pd.DataFrame({
            'area': area,
            'floors': floors,
            'material': material,
            'size': size,
            'roof_type': roof_type,
            'foundation_type': foundation_type,
            'windows_area': windows_area,
            'interior_finish': interior_finish,
            'exterior_finish': exterior_finish,
            'total_cost': total_cost
        })
        
        # Сохранение данных
        data.to_csv('wooden_houses_data.csv', index=False)
        return data
    
    def load_data(self):
        if os.path.exists('wooden_houses_data.csv'):
            data = pd.read_csv('wooden_houses_data.csv')
            # Убеждаемся, что у нас правильные колонки
            expected_columns = ['area', 'floors', 'material', 'size', 'roof_type',
                              'foundation_type', 'windows_area', 'interior_finish', 
                              'exterior_finish', 'total_cost']
            # Проверяем наличие всех необходимых колонок
            missing_cols = set(expected_columns) - set(data.columns)
            if missing_cols:
                print(f"Предупреждение: отсутствуют колонки {missing_cols}, пересоздаем данные")
                return self.generate_synthetic_data()
            # Убираем лишние колонки, если они есть
            data = data[expected_columns]
            return data
        else:
            return self.generate_synthetic_data()

# 2. Модуль машинного обучения для предсказания стоимости
class CostPredictionModel:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = None
        
    def prepare_data(self, data):
        """
        Подготовка данных для обучения
        """
        # Убеждаемся, что у нас есть колонка total_cost
        if 'total_cost' not in data.columns:
            raise ValueError("В данных отсутствует колонка 'total_cost'")
        
        X = data.drop('total_cost', axis=1)
        y = data['total_cost']
        
        # Проверяем количество признаков
        expected_features = 9
        if len(X.columns) != expected_features:
            raise ValueError(
                f"Неожиданное количество признаков: {len(X.columns)} вместо {expected_features}. "
                f"Колонки: {list(X.columns)}"
            )
        
        # Масштабирование признаков
        X_scaled = self.scaler.fit_transform(X)
        
        # Разделение на обучающую и тестовую выборки
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        return X_train, X_test, y_train, y_test, X.columns
    
    def train(self, data):
        """
        Обучение модели предсказания стоимости
        """
        X_train, X_test, y_train, y_test, feature_names = self.prepare_data(data)
        
        # Сохранение имен признаков для использования при предсказании
        # Преобразуем в список, если это Index объект
        self.feature_names = list(feature_names)
        print(f"Обучение модели с {len(self.feature_names)} признаками: {self.feature_names}")
        
        # Обучение модели
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Оценка качества
        y_pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Модель обучена. MSE: {mse:.2f}, R²: {r2:.4f}")
        return mse, r2, feature_names
    
    def predict_cost(self, features):
        """
        Предсказание стоимости на основе параметров дома
        """
        if not self.is_trained:
            raise Exception("Модель не обучена")
        
        # Проверка соответствия количества признаков
        if len(features) != len(self.feature_names):
            raise ValueError(
                f"Несоответствие количества признаков: передано {len(features)}, "
                f"ожидается {len(self.feature_names)}. "
                f"Признаки: {self.feature_names}"
            )
        
        # Преобразование списка в DataFrame с правильными именами признаков
        features_df = pd.DataFrame([features], columns=self.feature_names)
        features_scaled = self.scaler.transform(features_df)
        return self.model.predict(features_scaled)[0]
    
    def get_feature_importance(self, feature_names):
        """
        Получение важности признаков
        """
        if not self.is_trained:
            raise Exception("Модель не обучена")
        
        importances = self.model.feature_importances_
        return dict(zip(feature_names, importances))

# 3. Модуль оптимизации подбора вариантов по бюджету
class BudgetOptimizer:
    def __init__(self, prediction_model, data):
        self.prediction_model = prediction_model
        self.data = data
        self.feature_ranges = self._get_feature_ranges()
        
    def _get_feature_ranges(self):
        """
        Определение допустимых диапазонов для параметров дома
        """
        ranges = {
            'area': (50, 300),
            'floors': (1, 2),
            'material': (1, 4),
            'size': (1, 3),
            'roof_type': (1, 4),
            'foundation_type': (1, 3),
            'interior_finish': (1, 5),
            'exterior_finish': (1, 6)
        }
        return ranges
    
    def _calculate_utility(self, features, budget):
        """
        Функция полезности: максимизация площади при соблюдении бюджета
        """
        area = features[0]
        predicted_cost = self.prediction_model.predict_cost(features)
        cost_deviation = abs(predicted_cost - budget) / budget
        
        # Штраф за превышение бюджета
        if predicted_cost > budget:
            penalty = (predicted_cost - budget) / budget
            return -area * (1 + penalty)
        
        # Бонус за экономию бюджета
        return area * (1 - cost_deviation * 0.5)
    
    def _generate_random_house(self, budget=None):
        """
        Генерация случайного дома в допустимых диапазонах
        """
        house = {}
        for feature, (min_val, max_val) in self.feature_ranges.items():
            if feature in ['floors', 'material', 'size', 'roof_type', 'foundation_type', 
                          'interior_finish', 'exterior_finish']:
                house[feature] = random.randint(int(min_val), int(max_val))
            else:
                house[feature] = round(random.uniform(min_val, max_val), 2)
        
        # Корректировка размера в зависимости от материала
        if house['material'] in [1, 2]:  # Брус и профилированный брус
            house['size'] = random.randint(1, 3)
        else:  # Бревно и оцилиндрованное бревно
            house['size'] = random.randint(1, 3)
        
        # Расчет площади окон на основе площади дома
        house['windows_area'] = house['area'] * 0.15 * random.uniform(0.8, 1.2)
        
        # Если задан бюджет, пытаемся приблизиться к нему
        if budget:
            features = [
                house['area'], house['floors'], house['material'], house['size'],
                house['roof_type'], house['foundation_type'], house['windows_area'],
                house['interior_finish'], house['exterior_finish']
            ]
            base_cost = self.prediction_model.predict_cost(features)
            
            if base_cost > budget * 1.2:
                # Уменьшаем площадь и выбираем более дешевые материалы и отделку
                house['area'] = max(50, house['area'] * budget / base_cost)
                house['interior_finish'] = min(house['interior_finish'], 3)
                house['exterior_finish'] = min(house['exterior_finish'], 3)
                house['material'] = min(house['material'], 2)  # Предпочтение брусу
                house['roof_type'] = min(house['roof_type'], 2)  # Предпочтение двускатной крыше
            elif base_cost < budget * 0.8:
                # Увеличиваем площадь и улучшаем материалы (если это разумно)
                house['area'] = min(300, house['area'] * budget / base_cost * 1.1)
                if house['area'] > 100:
                    house['interior_finish'] = min(5, max(house['interior_finish'], 3))
                    house['exterior_finish'] = min(6, max(house['exterior_finish'], 3))
        
        return house
    
    def find_optimal_houses(self, budget, n_variants=5):
        """
        Поиск оптимальных вариантов домов в рамках бюджета
        """
        variants = []
        
        # Генерация начальных вариантов - увеличиваем количество попыток
        max_attempts = 500
        for _ in range(max_attempts):
            house = self._generate_random_house(budget)
            features = [
                house['area'], house['floors'], house['material'], house['size'],
                house['roof_type'], house['foundation_type'], house['windows_area'],
                house['interior_finish'], house['exterior_finish']
            ]
            cost = self.prediction_model.predict_cost(features)
            utility = self._calculate_utility(features, budget)
            
            # Более гибкое условие - допускаем до 20% превышения бюджета
            if cost <= budget * 1.2:
                variants.append({
                    'house': house,
                    'cost': cost,
                    'utility': utility
                })
            
            # Если нашли достаточно вариантов, можно остановиться раньше
            if len(variants) >= n_variants * 3:
                break
        
        # Если вариантов все еще мало, ослабляем условие еще больше
        if len(variants) < n_variants:
            for _ in range(max_attempts):
                house = self._generate_random_house(budget)
                features = [
                    house['area'], house['floors'], house['material'], house['size'],
                    house['roof_type'], house['foundation_type'], house['windows_area'],
                    house['interior_finish'], house['exterior_finish']
                ]
                cost = self.prediction_model.predict_cost(features)
                utility = self._calculate_utility(features, budget)
                
                # Еще более гибкое условие - до 30% превышения
                if cost <= budget * 1.3 and cost not in [v['cost'] for v in variants]:
                    variants.append({
                        'house': house,
                        'cost': cost,
                        'utility': utility
                    })
                
                if len(variants) >= n_variants * 2:
                    break
        
        # Сортировка по функции полезности и выбор лучших вариантов
        if variants:
            variants.sort(key=lambda x: x['utility'], reverse=True)
            best_variants = variants[:n_variants]
        else:
            best_variants = []
        
        # Преобразование результатов в удобный формат
        result = []
        for variant in best_variants:
            house = variant['house']
            cost = variant['cost']
            
            # Декодирование категориальных признаков
            materials = {1: 'Брус', 2: 'Профилированный брус', 3: 'Бревно', 4: 'Оцилиндрованное бревно'}
            sizes = {
                1: '150×150 мм' if house['material'] == 1 else ('145×145 мм' if house['material'] == 2 else '200 мм'),
                2: '150×200 мм' if house['material'] == 1 else ('145×195 мм' if house['material'] == 2 else '220 мм'),
                3: '200×200 мм' if house['material'] == 1 else ('195×195 мм' if house['material'] == 2 else '240 мм')
            }
            roof_types = {1: 'Односкатная', 2: 'Двускатная', 3: 'Трехскатная', 4: 'Ломаная'}
            foundation_types = {1: 'Свайный', 2: 'Ленточный', 3: 'Плитный'}
            interior_finishes = {
                1: 'Без отделки',
                2: 'Черновая отделка',
                3: 'Стандартная (вагонка)',
                4: 'Премиум (евровагонка, паркет)',
                5: 'Элитная (натуральные материалы)'
            }
            exterior_finishes = {
                1: 'Без отделки',
                2: 'Обшивка вагонкой',
                3: 'Блок-хаус',
                4: 'Имитация бруса',
                5: 'Фасадные панели',
                6: 'Окраска фасада'
            }
            
            result.append({
                'area': round(house['area'], 1),
                'floors': house['floors'],
                'material': materials[house['material']],
                'size': sizes[house['size']],
                'roof_type': roof_types[house['roof_type']],
                'foundation_type': foundation_types[house['foundation_type']],
                'interior_finish': interior_finishes[house['interior_finish']],
                'exterior_finish': exterior_finishes[house['exterior_finish']],
                'windows_area': round(house['windows_area'], 1),
                'total_cost': round(cost, 0),
                'cost_per_m2': round(cost / house['area'], 0)
            })
        
        return result

# 4. Веб-интерфейс на Flask
app = Flask(__name__)

# Инициализация системы
data_generator = HouseDataGenerator()
data = data_generator.load_data()

prediction_model = CostPredictionModel()
prediction_model.train(data)

budget_optimizer = BudgetOptimizer(prediction_model, data)

# Словари для отображения наименований
MATERIALS = {
    1: 'Брус',
    2: 'Профилированный брус',
    3: 'Бревно',
    4: 'Оцилиндрованное бревно'
}

SIZES_BRUS = {
    1: '150×150 мм',
    2: '150×200 мм',
    3: '200×200 мм'
}

SIZES_PROF_BRUS = {
    1: '145×145 мм',
    2: '145×195 мм',
    3: '195×195 мм'
}

SIZES_LOG = {
    1: '200 мм',
    2: '220 мм',
    3: '240 мм'
}

ROOF_TYPES = {
    1: 'Односкатная',
    2: 'Двускатная',
    3: 'Трехскатная',
    4: 'Ломаная'
}

FOUNDATION_TYPES = {
    1: 'Свайный',
    2: 'Ленточный',
    3: 'Плитный'
}

INTERIOR_FINISHES = {
    1: 'Без отделки',
    2: 'Черновая отделка',
    3: 'Стандартная (вагонка)',
    4: 'Премиум (евровагонка, паркет)',
    5: 'Элитная (натуральные материалы)'
}

EXTERIOR_FINISHES = {
    1: 'Без отделки',
    2: 'Обшивка вагонкой',
    3: 'Блок-хаус',
    4: 'Имитация бруса',
    5: 'Фасадные панели',
    6: 'Окраска фасада'
}

@app.route('/')
def index():
    return render_template('index.html', 
                          materials=MATERIALS,
                          sizes_brus=SIZES_BRUS,
                          sizes_prof_brus=SIZES_PROF_BRUS,
                          sizes_log=SIZES_LOG,
                          roof_types=ROOF_TYPES,
                          foundation_types=FOUNDATION_TYPES,
                          interior_finishes=INTERIOR_FINISHES,
                          exterior_finishes=EXTERIOR_FINISHES)

@app.route('/calculate', methods=['POST'])
def calculate():
    try:
        budget = float(request.form.get('budget', 0))
        if budget <= 0:
            return jsonify({'error': 'Бюджет должен быть положительным числом'})
        
        print(f"Запрос на поиск вариантов для бюджета: {budget}")
        
        # Получение оптимальных вариантов
        variants = budget_optimizer.find_optimal_houses(budget, n_variants=5)
        
        print(f"Найдено вариантов: {len(variants)}")
        
        # Если не найдено подходящих вариантов
        if not variants:
            return jsonify({'error': 'Не удалось найти подходящие варианты в указанном бюджете. Попробуйте увеличить бюджет или изменить параметры поиска.'})
        
        print(f"Возвращаем {len(variants)} вариантов")
        return jsonify({'variants': variants, 'budget': budget})
    
    except Exception as e:
        import traceback
        print(f"Ошибка в calculate: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': f'Произошла ошибка: {str(e)}'})

@app.route('/predict_cost', methods=['POST'])
def predict_cost():
    try:
        # Получение параметров дома из формы
        area = float(request.form['area'])
        floors = int(request.form['floors'])
        material = int(request.form['material'])
        
        # Определение размера в зависимости от материала
        if material == 1:  # Брус
            size = int(request.form['size_brus'])
        elif material == 2:  # Профилированный брус
            size = int(request.form['size_prof_brus'])
        else:  # Бревно или оцилиндрованное бревно
            size = int(request.form['size_log'])
        
        roof_type = int(request.form['roof_type'])
        foundation_type = int(request.form['foundation_type'])
        interior_finish = int(request.form['interior_finish'])
        exterior_finish = int(request.form['exterior_finish'])
        
        # Расчет площади окон
        windows_area = area * 0.15
        
        # Формирование признаков для модели
        features = [
            area, floors, material, size,
            roof_type, foundation_type, windows_area,
            interior_finish, exterior_finish
        ]
        
        # Предсказание стоимости
        predicted_cost = prediction_model.predict_cost(features)
        
        return jsonify({
            'predicted_cost': round(predicted_cost, 0),
            'cost_per_m2': round(predicted_cost / area, 0)
        })
    
    except Exception as e:
        return jsonify({'error': f'Произошла ошибка: {str(e)}'})

@app.route('/get_sizes', methods=['POST'])
def get_sizes():
    """Получение доступных размеров для выбранного материала"""
    material = int(request.form['material'])
    
    if material == 1:  # Брус
        sizes = SIZES_BRUS
    elif material == 2:  # Профилированный брус
        sizes = SIZES_PROF_BRUS
    else:  # Бревно или оцилиндрованное бревно
        sizes = SIZES_LOG
    
    return jsonify(sizes)

if __name__ == '__main__':
    # Запуск приложения
    print("Система инициализирована. Запуск веб-сервера...")
    print("Откройте в браузере: http://localhost:5000")
    app.run(debug=True)