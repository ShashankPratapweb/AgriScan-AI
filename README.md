# 🌱 AgriScan AI – Plant Disease Detection System

AgriScan AI is an AI-powered plant disease detection web application that helps users identify plant diseases by uploading leaf images.

The system uses a trained deep learning model to analyze plant images and display predicted disease information, confidence scores, symptoms, causes, and management suggestions.

## 🚀 Features

- AI-powered plant disease detection.
- Upload plant leaf images.
- Supports Pepper Bell, Potato, and Tomato.
- Displays predicted disease and confidence score.
- Disease information and management suggestions.
- User registration and login.
- Personalized prediction history.
- Dashboard with crop health statistics.
- Responsive web interface.

## 🌿 Supported Crops

- Pepper Bell
- Potato
- Tomato

## 📸 Project Screenshots

### Dashboard
![AgriScan AI Dashboard](screenshots/dashboard.webp)

### Disease Detection Result
![Disease Detection](screenshots/detection-result.webp)

### Prediction History
![Prediction History](screenshots/prediction-history.webp)

### Sign In
![Sign In](screenshots/signin.webp)

### Sign Up
![Sign Up](screenshots/signup.webp)

## 🛠️ Technologies Used

**Frontend**
- HTML
- CSS
- JavaScript

**Backend**
- Python
- Flask
- SQLite

**Machine Learning**
- TensorFlow
- Keras
- Convolutional Neural Network (CNN)

## 🧠 Model Performance

- Model: CNN
- Number of Classes: 15
- Training Dataset: PlantVillage
- Test Accuracy: 86.87%

Note: Model accuracy is based on the held-out PlantVillage test dataset. Real-world performance may vary depending on image quality and environmental conditions.

## 📂 Project Structure

```text
AgriScan-AI/
│
├── model/
│   └── plant_disease_model.keras
│
├── templates/
│   ├── index.html
│   ├── result.html
│   ├── history.html
│   ├── signin.html
│   └── signup.html
│
├── app.py
├── database.py
├── predict.py
├── train.py
├── prepare_dataset.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ShashankPratapweb/AgriScan-AI.git
```

### 2. Open Project Folder

```bash
cd AgriScan-AI
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Install Dependencies

```bash
pip install Flask tensorflow Pillow
```

### 5. Run the Application

```bash
python app.py
```

### 6. Open in Browser

Visit:

```text
http://127.0.0.1:5000
```

## 📊 Future Improvements

- Improve model performance using more diverse plant images.
- Add more crop varieties.
- Improve real-world disease detection.
- Deploy the application online.
- Add more AI-powered plant health insights.

## ⚠️ Disclaimer

AgriScan AI is an educational and experimental project. Its predictions should not be treated as a substitute for professional agricultural diagnosis.

## 👨‍💻 Developer

**Shashank Pratap**

GitHub: https://github.com/ShashankPratapweb

Project: AgriScan AI – Plant Disease Detection System