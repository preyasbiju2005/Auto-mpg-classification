import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # ✅ Prevent GUI thread issues
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree 
from sklearn.naive_bayes import GaussianNB
from scipy.spatial.distance import cdist # For similarity distance

logging.basicConfig(level=logging.INFO)

class ModelTrainer:
    def __init__(self, csv_path="auto-mpg.data.csv"):
        logging.info("🔄 Initializing Model Trainer...")

        # Column names for auto-mpg dataset
        columns = [
            "mpg", "cylinders", "displacement", "horsepower",
            "weight", "acceleration", "model_year", "origin", "car_name"
        ]

        # 🛑 FIX FOR ParserError: Use delim_whitespace=True which is more robust
        # for this file's variable spacing and quoted strings.
        self.df = pd.read_csv(
            csv_path,
            delim_whitespace=True, # Use this instead of sep="\s+"
            na_values='?',
            names=columns
        )
        
        self.df.dropna(inplace=True)
        
        self.target = "mpg_class"
        self.df[self.target] = self.df["mpg"].apply(lambda x: "High_MPG" if x >= 25 else "Low_MPG")

        self.features = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin"]

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), self.features)
            ]
        )

        X = self.df[self.features]
        y = self.df[self.target]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.preprocessor.fit(self.X_train) 
        self.df_scaled_features = self.preprocessor.transform(self.df[self.features])
        
        self.dt_model = self.train_decision_tree()
        self.nb_model = self.train_naive_bayes()
        
        logging.info("✅ Model Trainer initialized and models trained.")


    def train_decision_tree(self):
        dt_pipeline = Pipeline([
            ("preprocessor", self.preprocessor),
            ("classifier", DecisionTreeClassifier(random_state=42, max_depth=5)) 
        ])
        
        dt_pipeline.named_steps['classifier'].fit(self.preprocessor.transform(self.X_train), self.y_train)

        plt.figure(figsize=(30, 20)) 
        plot_tree(dt_pipeline.named_steps["classifier"], 
                  feature_names=self.features, 
                  class_names=list(self.df[self.target].unique()), 
                  filled=True, rounded=True, fontsize=10) 
        plt.title('Decision Tree Visualization', fontsize=18)
        plt.savefig("static/tree_visual.png")
        plt.close()
        return dt_pipeline

    def train_naive_bayes(self):
        nb_pipeline = Pipeline([
            ("preprocessor", self.preprocessor),
            ("classifier", GaussianNB())
        ])
        nb_pipeline.named_steps['classifier'].fit(self.preprocessor.transform(self.X_train), self.y_train)
        return nb_pipeline

    def find_similar_vehicles(self, user_data_df):
        user_scaled = self.preprocessor.transform(user_data_df)
        distances = cdist(user_scaled, self.df_scaled_features, metric='sqeuclidean')[0]
        
        temp_df = self.df.copy()
        temp_df['Distance'] = distances
        
        similar_cars = temp_df.sort_values(by='Distance')
        similar_cars = similar_cars[similar_cars['Distance'] > 1e-6] 

        output_list = similar_cars[[
            'car_name', 'mpg', 'horsepower', 'weight', 'model_year', 'Distance'
        ]].to_dict('records')
        
        return output_list
    
    def plot_similarity_comparison(self, user_data_df, similar_vehicles_list):
        if not similar_vehicles_list:
            logging.warning("Cannot plot similarity comparison: No similar vehicles found.")
            return

        top_car_name = similar_vehicles_list[0]['car_name'].strip('"')
        
        # Ensure we find the exact match in the original dataframe
        # Use str.contains() with regex=False for accurate partial matching (car_name is unique)
        top_car_data_row = self.df[self.df['car_name'].str.contains(top_car_name, regex=False, na=False)].iloc[0]
        
        features_to_compare = ["cylinders", "displacement", "horsepower", "weight", "acceleration"]
        
        user_values = user_data_df[features_to_compare].iloc[0].tolist()
        top_car_values = top_car_data_row[features_to_compare].tolist()
        
        plot_df = pd.DataFrame({
            'Feature': features_to_compare,
            'User Input': user_values,
            top_car_name: top_car_values
        })
        plot_df = plot_df.melt(id_vars='Feature', var_name='Type', value_name='Value')

        plt.figure(figsize=(12, 6))
        sns.barplot(x='Feature', y='Value', hue='Type', data=plot_df, palette=['#007bff', '#28a745'])
        
        plt.title(f'Comparison: Your Input vs. Closest Match ({top_car_name})', fontsize=16)
        plt.ylabel('Feature Value (Raw)', fontsize=12)
        plt.xlabel('Features', fontsize=12)
        plt.xticks(rotation=15, ha='right')
        plt.legend(title='Car', loc='upper right')
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        plt.tight_layout()
        plt.savefig("static/similarity_comparison.png")
        plt.close()

    def plot_scatter(self):
        plt.figure(figsize=(10, 7))
        sns.scatterplot(x="horsepower", y="mpg", hue=self.target, data=self.df, s=80) 
        plt.title('Horsepower vs MPG by Class', fontsize=16)
        plt.xlabel('Horsepower', fontsize=12)
        plt.ylabel('MPG', fontsize=12)
        plt.legend(title='MPG Class')
        plt.savefig("static/scatter_plot.png")
        plt.close()

    def plot_feature_contrib(self, model):
        importances = model.named_steps["classifier"].feature_importances_
        plt.figure(figsize=(9, 9))
        plt.pie(importances, labels=self.features, autopct='%1.1f%%', startangle=140, textprops={'fontsize': 12})
        plt.title('Feature Importance (Contribution to Decision Tree)', fontsize=16)
        plt.savefig("static/feature_contrib.png")
        plt.close()

    def plot_comparison_graph(self, user_data_df):
        ideal_data_dict = {
            "cylinders": 4.0, "displacement": self.df["displacement"].min(), 
            "horsepower": self.df["horsepower"].min(), "weight": self.df["weight"].min(),             
            "acceleration": self.df["acceleration"].max(), "model_year": self.df["model_year"].max(),     
            "origin": 3.0                                  
        }
        ideal_data_df = pd.DataFrame([ideal_data_dict])
        
        preprocessor = self.preprocessor
        user_data_scaled = preprocessor.transform(user_data_df)
        ideal_data_scaled = preprocessor.transform(ideal_data_df)

        categories = self.features
        N = len(categories)

        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        user_values = user_data_scaled[0].tolist(); user_values += user_values[:1]
        ideal_values = ideal_data_scaled[0].tolist(); ideal_values += ideal_values[:1]

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
        plt.xticks(angles[:-1], categories, color='grey', size=12)
        
        ax.set_rlabel_position(0)
        r_labels = ["-3", "-1.5", "0", "1.5", "3"]; r_ticks = np.linspace(-3, 3, 5) 
        plt.yticks(r_ticks, r_labels, color="grey", size=10); plt.ylim(-3, 3) 
        
        ax.plot(angles, user_values, linewidth=2, linestyle='solid', label='User Condition', color='red')
        ax.fill(angles, user_values, 'red', alpha=0.2)
        ax.plot(angles, ideal_values, linewidth=2, linestyle='solid', label='Ideal Condition', color='green')
        ax.fill(angles, ideal_values, 'green', alpha=0.2)

        plt.title('Feature Comparison: User vs. Ideal Condition (Scaled)', size=16, y=1.1)
        plt.legend(loc='lower left', fontsize=12, frameon=False, bbox_to_anchor=(1.05, 0.05))
        plt.savefig("static/comparison_graph.png")
        plt.close()
        
    def train_models(self):
        self.plot_scatter()
        self.plot_feature_contrib(self.dt_model)