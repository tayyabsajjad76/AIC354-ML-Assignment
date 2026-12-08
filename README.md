# AIC354 – Machine Learning Fundamentals · Assignment 3
**Building and testing machine learning algorithms in Python**

| | |
|---|---|
| University | COMSATS University Islamabad, Sahiwal Campus |
| Course | Machine Learning Fundamentals (AIC354) |
| Instructor | Raheela Shahzadi |
| Programme | SP24 BCS |
| Student | Tayyab Sajjad – CIIT/SP24-BCS-046/SWL |

📄 Full report: [Assignment-03.pdf](Assignment-03.pdf)

## 📌 Introduction

### Clustering
Clustering works on data that has no labels. It puts similar records together, which helps reveal patterns such as types of shoppers, areas with many complaints or groups of students.

| Algorithm | How it works | K required? | Detects noise? | Cluster shape |
|---|---|---|---|---|
| K-Means | Points join the closest centre, and each centre then moves to its group's average | Yes | No | Round |
| Hierarchical | Joins or splits groups one step at a time and draws a dendrogram | No (cut the tree) | Limited | Depends on linkage |
| DBSCAN | Expands clusters through crowded areas using ε and MinPts | No | Yes | Any |

![Clustering](Images/Clustering.png)

### Artificial Neural Networks
A neural network has an input layer, hidden layers and an output layer. Every neuron calculates `z = Σ w·x + b` and passes it through an activation such as ReLU or sigmoid. Training is a repeating cycle:

1. **Forward pass:** produce a prediction ŷ
2. **Loss:** score the mistake (binary cross-entropy)
3. **Backpropagation:** apply the chain rule to find ∂L/∂w and ∂L/∂b
4. **Update:** `w ← w − η·∂L/∂w` and `b ← b − η·∂L/∂b`

![ANN and Backpropagation](Images/ANN-Backpropagation.png)

## 🧠 What I Learned

**Clustering**
- The elbow curve and silhouette score help in picking K.
- ε sets the neighbourhood size and MinPts sets how crowded it must be.
- DBSCAN can leave lonely points out, while K-Means cannot.
- Agglomerative clustering builds upward, divisive splits downward, and linkage changes the tree.

**Neural networks**
- Inputs carry information, weights set its importance and bias shifts the activation.
- Backpropagation shows how much each weight added to the error.
- A small learning rate crawls, and a very large one becomes unstable.

## 📊 Results

| Experiment | Outcome |
|---|---|
| K-Means on customers | K = 4, silhouette 0.73 |
| DBSCAN on complaints (ε = 0.6, MinPts = 5) | 3 hotspots, 16 noise points |
| Hierarchical on students | 3 groups |
| NumPy ANN (4-5-1), rates 0.005 / 0.8 / 40 | 57% / 88% / 54% training accuracy |

## 🖼️ Figures

| K-Means and elbow curve | DBSCAN point types |
|---|---|
| ![K-Means](Images/Q1_KMeans.png) | ![DBSCAN](Images/Q2_DBSCAN.png) |
| **Single vs complete linkage** | **Learning rate comparison** |
| ![Dendrogram](Images/Q3_Dendrogram.png) | ![Learning rate](Images/Q5_Learning_Rate.png) |

## 📝 Summary
Clustering discovers groups without being told the answers. K-Means is quick, hierarchical clustering is easy to read and DBSCAN copes with noise and odd shapes. Neural networks improve by predicting, measuring the error and correcting their weights, and the learning rate strongly affects how well this goes.

## ▶️ Run the Code
```bash
pip install -r requirements.txt
python code/make_figures.py   # creates the images in Images/
```

## 📁 Repository Structure
```
AIC354-ML-Assignment/
├── README.md
├── Assignment-03.pdf
├── requirements.txt
├── code/
│   └── make_figures.py
└── Images/
```

#MachineLearning #Clustering #KMeans #DBSCAN #NeuralNetworks #Backpropagation #Python
