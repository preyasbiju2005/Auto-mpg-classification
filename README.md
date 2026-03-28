# 📊 Auto MPG Classification & Vehicle Similarity Analysis

A **data analytics and machine learning web application** that predicts a car’s fuel efficiency category (**High MPG / Low MPG**) and identifies **similar vehicles** based on user input features.

---

## 🚀 Features

### 🔍 MPG Classification

* Predicts whether a car is **High MPG** or **Low MPG**
* Uses:

  * 🌳 Decision Tree Classifier
  * 📊 Gaussian Naive Bayes
* Displays:

  * Prediction result
  * Confidence score
  * Class probabilities

### 📈 Data Visualizations

* Decision Tree visualization
* Feature importance chart
* Scatter plot (Horsepower vs MPG)
* Radar chart (User vs Ideal comparison)
* Model comparison graph

### 🚗 Vehicle Similarity Finder

* Finds similar vehicles using **Euclidean distance**
* Displays closest matching cars with:

  * MPG
  * Horsepower
  * Weight
  * Model year
* Generates comparison charts

### 🌐 Web Interface

* Built with **Flask**
* Interactive form for user inputs
* Real-time predictions and visual outputs

---

## 🧠 Machine Learning Models

### 🌳 Decision Tree Classifier

* Max depth controlled for better interpretability
* Provides prediction confidence

### 📊 Gaussian Naive Bayes

* Fast probabilistic model
* Outputs probability distribution for classes

---

## 📂 Dataset

* **Auto MPG Dataset**

* Features used:

  * Cylinders
  * Displacement
  * Horsepower
  * Weight
  * Acceleration
  * Model Year
  * Origin

* Target:

  * `High_MPG` (MPG ≥ 25)
  * `Low_MPG` (MPG < 25)

---

## ⚙️ How It Works

1. Load and clean dataset (handle missing values)
2. Scale features using StandardScaler
3. Train ML models (Decision Tree & Naive Bayes)
4. User inputs vehicle specifications
5. Application:

   * Predicts MPG class
   * Calculates probabilities
   * Finds similar vehicles
   * Generates visual insights

---

## 🛠️ Tech Stack

* **Backend:** Flask
* **Machine Learning:** Scikit-learn, SciPy
* **Data Processing:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn

---

## 📁 Project Structure

```
├── app.py                  # Flask application
├── model_trainer.py        # Model training & visualization logic
├── auto-mpg.data.csv       # Dataset
├── static/
│   ├── tree_visual.png
│   ├── scatter_plot.png
│   ├── feature_contrib.png
│   ├── comparison_graph.png
│   └── similarity_comparison.png
├── templates/
│   └── index.html
├── decision_tree.pkl
├── naive_bayes.pkl
└── README.md
```

---

## ▶️ Getting Started

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/auto-mpg-analysis.git
cd auto-mpg-analysis
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run the Application

```bash
python app.py
```

### 4️⃣ Open in Browser

```
http://127.0.0.1:5000/
```

---

## 💡 Use Cases

* Analyze factors affecting fuel efficiency
* Compare vehicles based on specifications
* Educational tool for ML concepts
* Demonstration of classification + similarity systems

---

## 📌 Future Improvements

* Add more ML models (Random Forest, XGBoost)
* Deploy using Docker / Cloud
* Improve UI/UX with modern frontend frameworks
* Add API endpoints for external usage

---

## 🤝 Contributing

Contributions are welcome! Feel free to fork this repo and submit a pull request.

---

## 📜 License

This project is open-source and available under the **MIT License**.

---

## 👨‍💻 Author

**PREYAS BIJU**

* GitHub: github.com/preyasbiju2005

---

✨ If you like this project, don’t forget to star the repo!
