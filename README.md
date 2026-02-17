# Face Recognition using PCA + ANN

## 📌 Project Overview
This project implements a **Face Recognition System** using:

- **PCA (Principal Component Analysis)** for dimensionality reduction and generation of eigenfaces.
- **ANN (Artificial Neural Network)** for classification of faces.

The system is trained on a face dataset and evaluates how changing the number of principal components (k value) affects recognition accuracy.

---

## 🎯 Objective
- Build a face recognition model using PCA and ANN.
- Reduce high-dimensional image data using eigenfaces.
- Train a neural network classifier for face recognition.
- Analyze classification accuracy for different values of **k**.
- Plot **Accuracy vs k** graph for comparative study.

---

## 🗂️ Dataset
Face image dataset used for training and testing.

Dataset link:  
https://github.com/robaita/introduction_to_machine_learning/blob/main/dataset.zip

---

## 🧠 Methodology

### 1️⃣ Generate Face Database
- Read images using OpenCV.
- Convert each face image into a column vector.
- Form the face database matrix.

### 2️⃣ Mean Face Calculation
- Compute mean image across all training samples.

### 3️⃣ Mean Normalization
- Subtract mean face from each image.

### 4️⃣ Covariance Matrix (Surrogate Covariance)
- Compute reduced covariance matrix to reduce computation complexity.

### 5️⃣ Eigen Decomposition
- Calculate eigenvalues and eigenvectors.
- Sort eigenvectors based on descending eigenvalues.

### 6️⃣ Feature Vector Selection
- Select top **k** eigenvectors representing maximum variance.

### 7️⃣ Generate Eigenfaces
- Project normalized faces onto feature vectors.

### 8️⃣ Generate Face Signatures
- Obtain compact representation of each face.

### 9️⃣ Train ANN
- Use extracted features to train a backpropagation neural network classifier.

---

## 🧪 Testing Process
1. Convert test image into vector form.
2. Subtract mean face.
3. Project onto eigenfaces.
4. Use trained ANN model to predict identity.

---

## 📊 Experimental Setup
- Training set: **60%**
- Testing set: **40%**
- Different k values tested for performance comparison.

---

## 📈 Result
- Accuracy is measured for different k values.
- Graph plotted between **Accuracy vs k**.

Example observation:
- Best accuracy achieved around **k = 10**.

---

## 🛠️ Libraries Used
- Python
- NumPy
- OpenCV
- SciPy
- Matplotlib

---

## 📂 Project Structure

