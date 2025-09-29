# Gomoku AI  
*A Deep Learning Agent for the Gomoku Board Game*  

## 📌 Overview  
This project implements an AI agent to play **Gomoku (Five in a Row)** using a **Convolutional Neural Network (CNN)** trained on professional Gomocup tournament data (2022–2024).  
The model predicts optimal moves directly from board states, outperforming traditional Minimax/heuristic-based approaches in both accuracy and runtime.  

✅ Achieved **97.2% win rate** against baseline Minimax AI  
✅ Optimized for **real-time inference** with fallback strategies  
✅ Data augmentation with rotations & flips for better generalization  

---

## 🛠️ Tech Stack  
- **Python 3.9+**  
- **TensorFlow / Keras** – Deep Learning framework for CNNs  
- **NumPy, SciPy** – Numerical computations  
- **scikit-learn** – Dataset splitting & evaluation  
- **tqdm** – Training progress visualization  
- **Custom Dataset Generator** – Converts `.psq` Gomoku logs to `.npz` format  

---

## 📂 Project Structure  
├── transform_data.py # Converts raw .psq game logs into training datasets
├── training_model.py # Defines and trains CNN on historical Gomocup datasets
├── submission.py # Inference pipeline for competition platform
├── gomati_ai.keras # Saved trained CNN model
├── report.pdf # Detailed technical report & results
└── README.md # Project documentation


---

## 🧠 Model Architecture  
- **5 Convolutional layers** with 7×7 filters to capture long-range board patterns  
- **Bottleneck design (64→128→64)** for expressive yet efficient representation  
- **1×1 Conv + Sigmoid** output layer for move probability distribution  
- Loss: `Categorical Crossentropy`  
- Optimizer: `Adam`  

---

## 🚀 Training  
- Trained on **Gomocup 2022–2024 datasets** (~1000+ games)  
- Data Augmentation: **12-fold (rotations + flips)**  
- Fine-tuned on **failure games** to explicitly learn from mistakes  
- Batch size: **256** (Kaggle GPU optimized)  
- Early stopping & LR scheduling  

---

## 📊 Results  
- **Win Rate:** 97.2% vs Minimax baseline  
- **Runtime:** Single forward pass for prediction  
- **Limitations:** Could not implement policy+value networks due to hardware constraints  

---

## ▶️ Usage  
```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python training_model.py

# Transform raw data into training format
python transform_data.py

# Run AI for inference (competition mode)
python submission.py

📚 References

TensorFlow: https://www.tensorflow.org/

Keras: https://keras.io

Gomocup datasets (2022–2024)


