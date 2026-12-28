import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import uuid
import sqlite3
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request, send_from_directory, redirect, session, flash
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from database import create_table, get_connection


app = Flask(__name__)
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "agriscan-development-key-change-before-deployment"
)


# ==========================================
# UPLOAD SETTINGS
# ==========================================

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize database
create_table()


# ==========================================
# LOAD TRAINED AI MODEL
# ==========================================

MODEL_PATH = "model/plant_disease_model.keras"

model = None

def get_model():
    global model

    if model is None:
        print("Loading AI Model...")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("AI Model Loaded Successfully!")

    return model


# ==========================================
# MODEL CLASS NAMES
# ==========================================

CLASS_NAMES = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot',
    'Tomato__Tomato_mosaic_virus',
    'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato_healthy'
]


# ==========================================
# DISEASE INFORMATION DATABASE
# ==========================================

DISEASE_INFO = {

    'Pepper__bell___Bacterial_spot': {
        'title': 'Pepper Bacterial Spot',
        'status': 'Disease Detected',
        'symptoms': 'Small dark, water-soaked spots may appear on leaves. In severe cases, leaves may turn yellow and fall.',
        'causes': 'Bacterial infection that can spread through infected plant material, splashing water and contaminated tools.',
        'management': 'Use healthy seeds and disease-free seedlings. Avoid overhead watering, remove heavily affected plant material and keep tools clean.'
    },

    'Pepper__bell___healthy': {
        'title': 'Healthy Pepper Plant',
        'status': 'Healthy Plant',
        'symptoms': 'No typical disease symptoms were identified by the model.',
        'causes': 'The model classified the uploaded leaf as healthy.',
        'management': 'Continue balanced watering, proper sunlight, good soil drainage and regular plant monitoring.'
    },

    'Potato___Early_blight': {
        'title': 'Potato Early Blight',
        'status': 'Disease Detected',
        'symptoms': 'Brown spots with circular ring-like patterns may appear on older leaves.',
        'causes': 'Commonly associated with the fungus Alternaria solani. Warm conditions and leaf wetness can encourage disease development.',
        'management': 'Remove affected leaves, avoid wetting foliage during watering, maintain plant spacing and use healthy planting material.'
    },

    'Potato___Late_blight': {
        'title': 'Potato Late Blight',
        'status': 'Disease Detected',
        'symptoms': 'Dark, irregular leaf lesions may develop and spread quickly. White fungal-like growth may appear under humid conditions.',
        'causes': 'Caused by the pathogen Phytophthora infestans. Cool, humid weather can favour its spread.',
        'management': 'Seek local agricultural guidance promptly. Remove infected plant material safely, avoid overhead irrigation and monitor nearby plants.'
    },

    'Potato___healthy': {
        'title': 'Healthy Potato Plant',
        'status': 'Healthy Plant',
        'symptoms': 'No typical disease symptoms were identified by the model.',
        'causes': 'The model classified the uploaded leaf as healthy.',
        'management': 'Maintain proper irrigation, soil drainage, balanced nutrition and regular crop inspection.'
    },

    'Tomato_Bacterial_spot': {
        'title': 'Tomato Bacterial Spot',
        'status': 'Disease Detected',
        'symptoms': 'Small dark spots may appear on leaves, stems and fruits. Severe infections can cause leaf yellowing.',
        'causes': 'Bacterial infection that may spread through infected seeds, seedlings and splashing water.',
        'management': 'Use disease-free seeds, avoid overhead watering, remove infected plant debris and disinfect gardening tools.'
    },

    'Tomato_Early_blight': {
        'title': 'Tomato Early Blight',
        'status': 'Disease Detected',
        'symptoms': 'Brown circular spots with target-like rings often appear on older leaves.',
        'causes': 'Usually caused by Alternaria solani. Moist foliage and warm conditions may encourage infection.',
        'management': 'Remove affected leaves, provide adequate spacing, water near the soil and avoid leaving infected plant debris.'
    },

    'Tomato_Late_blight': {
        'title': 'Tomato Late Blight',
        'status': 'Disease Detected',
        'symptoms': 'Large dark or water-soaked patches may develop on leaves and stems. The disease can spread rapidly.',
        'causes': 'Caused by Phytophthora infestans, especially under favourable cool and humid conditions.',
        'management': 'Get prompt advice from a local agricultural expert. Remove infected plant material safely and avoid overhead watering.'
    },

    'Tomato_Leaf_Mold': {
        'title': 'Tomato Leaf Mold',
        'status': 'Disease Detected',
        'symptoms': 'Yellow patches may appear on the upper leaf surface, with olive-green or grey growth underneath.',
        'causes': 'Fungal disease associated with high humidity and poor air circulation.',
        'management': 'Improve ventilation, provide proper plant spacing, avoid wetting leaves and remove affected foliage.'
    },

    'Tomato_Septoria_leaf_spot': {
        'title': 'Tomato Septoria Leaf Spot',
        'status': 'Disease Detected',
        'symptoms': 'Numerous small circular spots with pale centres and dark borders may appear on leaves.',
        'causes': 'Caused by the fungus Septoria lycopersici. Rain splash and wet foliage can spread it.',
        'management': 'Remove affected lower leaves, keep foliage dry, maintain spacing and clear infected plant debris.'
    },

    'Tomato_Spider_mites_Two_spotted_spider_mite': {
        'title': 'Tomato Spider Mites',
        'status': 'Pest Detected',
        'symptoms': 'Leaves may develop tiny pale speckles, yellowing and fine webbing in severe infestations.',
        'causes': 'Feeding damage caused by two-spotted spider mites, often encouraged by hot and dry conditions.',
        'management': 'Inspect the undersides of leaves, remove badly affected foliage and encourage beneficial predatory insects. Seek local pest-management advice if infestation continues.'
    },

    'Tomato__Target_Spot': {
        'title': 'Tomato Target Spot',
        'status': 'Disease Detected',
        'symptoms': 'Brown circular lesions with concentric rings may appear on leaves and sometimes on fruits.',
        'causes': 'A fungal disease associated with warm, humid conditions and prolonged leaf wetness.',
        'management': 'Improve air circulation, avoid overhead watering, remove affected leaves and maintain field sanitation.'
    },

    'Tomato__Tomato_mosaic_virus': {
        'title': 'Tomato Mosaic Virus',
        'status': 'Disease Detected',
        'symptoms': 'Leaves may show light and dark green mosaic patterns, distortion and uneven growth.',
        'causes': 'A viral infection that can spread through contaminated hands, tools and infected plant material.',
        'management': 'Remove suspected infected plants, clean tools and hands, use healthy seedlings and avoid handling healthy plants after infected ones.'
    },

    'Tomato__Tomato_YellowLeaf__Curl_Virus': {
        'title': 'Tomato Yellow Leaf Curl Virus',
        'status': 'Disease Detected',
        'symptoms': 'Leaves may curl upward, become yellow and remain small. Plant growth may become stunted.',
        'causes': 'A viral disease commonly transmitted by whiteflies.',
        'management': 'Monitor whitefly activity, remove suspected infected plants, use healthy seedlings and follow local integrated pest-management guidance.'
    },

    'Tomato_healthy': {
        'title': 'Healthy Tomato Plant',
        'status': 'Healthy Plant',
        'symptoms': 'No typical disease symptoms were identified by the model.',
        'causes': 'The model classified the uploaded leaf as healthy.',
        'management': 'Continue proper watering, balanced nutrition, adequate sunlight and regular inspection.'
    }
}


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ==========================================
# USER SIGN UP
# ==========================================

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not full_name or not email or not password:
            flash("Please fill all required fields.")
            return redirect("/signup")

        if len(password) < 8:
            flash("Password must be at least 8 characters.")
            return redirect("/signup")

        if password != confirm_password:
            flash("Passwords do not match.")
            return redirect("/signup")

        connection = get_connection()

        try:
            cursor = connection.cursor()

            cursor.execute("""
                INSERT INTO users (full_name, email, password_hash)
                VALUES (?, ?, ?)
            """, (
                full_name,
                email,
                generate_password_hash(password)
            ))

            connection.commit()

        except sqlite3.IntegrityError:
            flash("This email is already registered.")
            return redirect("/signup")

        finally:
            connection.close()

        flash("Account created successfully! Please sign in.")
        return redirect("/signin")

    return render_template("signup.html")


# ==========================================
# USER SIGN IN
# ==========================================

@app.route("/signin", methods=["GET", "POST"])
def signin():

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        connection = get_connection()

        try:
            cursor = connection.cursor()

            cursor.execute("""
                SELECT id, full_name, email, password_hash
                FROM users
                WHERE email = ?
            """, (email,))

            user = cursor.fetchone()

        finally:
            connection.close()

        if user and check_password_hash(user[3], password):

            session["user_id"] = user[0]
            session["user_name"] = user[1]

            if session.get("pending_image"):
                return redirect("/continue-prediction")

            return redirect("/")

        flash("Invalid email or password.")
        return redirect("/signin")

    return render_template("signin.html")

@app.route("/continue-prediction")
def continue_prediction():

    if "user_id" not in session:
        return redirect("/signin")

    filename = session.get("pending_image")

    if not filename:
        return redirect("/")

    return redirect("/predict_saved/" + filename)

# ==========================================
# PREDICT SAVED IMAGE AFTER LOGIN
# ==========================================

@app.route("/predict_saved/<filename>")
def predict_saved(filename):

    if "user_id" not in session:
        return redirect("/signin")

    pending_image = session.get("pending_image")

    if not pending_image or filename != pending_image:
        return redirect("/")

    image_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    if not os.path.isfile(image_path):
        session.pop("pending_image", None)
        return redirect("/")

    try:

        image = tf.keras.utils.load_img(
            image_path,
            target_size=(128, 128)
        )

        image_array = tf.keras.utils.img_to_array(image)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = get_model().predict(image_array, verbose=0)

        predicted_index = int(np.argmax(predictions[0]))
        disease_name = CLASS_NAMES[predicted_index]

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        connection = get_connection()

        try:
            cursor = connection.cursor()

            cursor.execute("""
                INSERT INTO predictions
                (image_name, disease_name, confidence, user_id)
                VALUES (?, ?, ?, ?)
            """, (
                filename,
                disease_name,
                round(confidence, 2),
                session["user_id"]
            ))

            connection.commit()

        finally:
            connection.close()

        session.pop("pending_image", None)

        disease_info = DISEASE_INFO.get(
            disease_name,
            {
                "title": "Unknown Result",
                "status": "Needs Review",
                "symptoms": "Information is not available.",
                "causes": "Information is not available.",
                "management": "Consult a local agricultural expert."
            }
        )

        return render_template(
            "result.html",
            disease_name=disease_name,
            disease_title=disease_info["title"],
            disease_status=disease_info["status"],
            symptoms=disease_info["symptoms"],
            causes=disease_info["causes"],
            management=disease_info["management"],
            confidence=round(confidence, 2),
            image_url="/uploads/" + unique_filename 
        )

    except Exception as error:
        import traceback
        print("Saved Prediction Error:", error)
        traceback.print_exc()
        return "Image analysis failed. Please check the terminal.", 500

    
# ==========================================
# USER LOGOUT
# ==========================================

@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out successfully.")

    return redirect("/signin")


# ==========================================
# HOME PAGE
# ==========================================
@app.route("/")
def home():

    connection = get_connection()

    try:
        cursor = connection.cursor()

        if "user_id" in session:

            # Total predictions
            cursor.execute("""
                SELECT COUNT(*) FROM predictions
                WHERE user_id = ?
            """, (session["user_id"],))

            total_predictions = cursor.fetchone()[0]

            # Healthy plants
            cursor.execute("""
                SELECT COUNT(*) FROM predictions
                WHERE disease_name LIKE '%healthy%'
                AND user_id = ?
            """, (session["user_id"],))

            healthy_plants = cursor.fetchone()[0]

        else:
            # Guest visitor
            total_predictions = 0
            healthy_plants = 0

        # Diseased plants
        diseased_plants = total_predictions - healthy_plants

    finally:
         connection.close()

    # Crop Health Percentage
    if total_predictions > 0:
        healthy_percentage = round(
            (healthy_plants / total_predictions) * 100, 2
        )

        diseased_percentage = round(
            (diseased_plants / total_predictions) * 100, 2
        )
    else:
        healthy_percentage = 0
        diseased_percentage = 0

    # Disease Library data
    disease_library = {}

    for class_name, info in DISEASE_INFO.items():

        if "Tomato" in class_name:
            crop = "Tomato"

        elif "Potato" in class_name:
            crop = "Potato"

        elif "Pepper" in class_name:
            crop = "Bell Pepper"

        else:
            crop = "Other"

        disease_library.setdefault(crop, []).append({
            "name": info["title"],
            "status": info["status"],
            "symptoms": info["symptoms"],
            "causes": info["causes"],
            "management": info["management"]
        })

    return render_template(
        "index.html",
        total_predictions=total_predictions,
        healthy_plants=healthy_plants,
        diseased_plants=diseased_plants,
        healthy_percentage=healthy_percentage,
        diseased_percentage=diseased_percentage,
        disease_library=disease_library,
        user_name=session.get("user_name")
    )

# ==========================================
# PREDICTION HISTORY
# ==========================================
@app.route("/history")
def history():

    if "user_id" not in session:
        return redirect("/signin")

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT id, image_name, disease_name, confidence, created_at
            FROM predictions
            WHERE user_id = ?
            ORDER BY created_at DESC
        """, (session["user_id"],))

        predictions = cursor.fetchall()

    finally:
        connection.close()

    return render_template(
        "history.html",
        predictions=predictions
    )
# ==========================================
# DELETE SINGLE PREDICTION
# ==========================================
@app.route("/delete_prediction/<int:prediction_id>", methods=["POST"])
def delete_prediction(prediction_id):

    if "user_id" not in session:
        return redirect("/signin")

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            DELETE FROM predictions
            WHERE id = ? AND user_id = ?
            """,
            (prediction_id, session["user_id"])
        )

        connection.commit()

    finally:
        connection.close()

    return redirect("/history")
# ==========================================
# AI PREDICTION ROUTE
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No image uploaded!", 400

    file = request.files["image"]

    if file.filename == "":
        return "Please select an image!", 400

    if not allowed_file(file.filename):
        return "Please upload JPG, JPEG or PNG image!", 400

    filename = secure_filename(file.filename)

    unique_filename = str(uuid.uuid4()) + "_" + filename
    image_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        unique_filename
    )

    if "user_id" not in session:

        file.save(image_path)

        session["pending_image"] = unique_filename

        return redirect("/signin")
    try:

        # Save uploaded image
        file.save(image_path)

        # Load and prepare image
        image = tf.keras.utils.load_img(
            image_path,
            target_size=(128, 128)
        )

        image_array = tf.keras.utils.img_to_array(image)

        image_array = np.expand_dims(image_array, axis=0)

        # AI prediction
        predictions = get_model().predict(image_array, verbose=0)

        predicted_index = int(np.argmax(predictions[0]))

        disease_name = CLASS_NAMES[predicted_index]

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        # ==========================================
        # SAVE PREDICTION IN DATABASE
        # ==========================================

        connection = get_connection()

        try:

            cursor = connection.cursor()

            cursor.execute("""
                INSERT INTO predictions
                (image_name, disease_name, confidence, user_id)
                VALUES (?, ?, ?, ?)
            """, (
                unique_filename,
                disease_name,
                round(confidence, 2),
                session["user_id"]
            ))

            connection.commit()

        finally:
            connection.close()

        disease_info = DISEASE_INFO.get(
            disease_name,
            {
                "title": "Unknown Result",
                "status": "Needs Review",
                "symptoms": "Information is not available.",
                "causes": "Information is not available.",
                "management": "Consult a local agricultural expert."
            }
        )

        image_url = "/uploads/" + unique_filename

        return render_template(
            "result.html",
            disease_name=disease_name,
            disease_title=disease_info["title"],
            disease_status=disease_info["status"],
            symptoms=disease_info["symptoms"],
            causes=disease_info["causes"],
            management=disease_info["management"],
            confidence=round(confidence, 2),
            image_url=image_url
        ) 
    except Exception as error:
        print("Prediction Error:", error)

        if os.path.exists(image_path):
            os.remove(image_path)

        return "An error occurred during image analysis. Please check the terminal.", 500
        # ==========================================
        # GET DISEASE INFORMATION
        # ==========================================

        disease_info = DISEASE_INFO.get(
            disease_name,
            {
                'title': 'Unknown Result',
                'status': 'Needs Review',
                'symptoms': 'Information is not available.',
                'causes': 'Information is not available.',
                'management': 'Consult a local agricultural expert.'
            }
        )

        image_url = "/uploads/" + unique_filename

        return render_template(
            "result.html",
            disease_name=disease_name,
            disease_title=disease_info["title"],
            disease_status=disease_info["status"],
            symptoms=disease_info["symptoms"],
            causes=disease_info["causes"],
            management=disease_info["management"],
            confidence=round(confidence, 2),
            image_url=image_url
        )

    except Exception as error:

        print("Prediction Error:", error)

        if os.path.exists(image_path):
            os.remove(image_path)

        return "An error occurred during image analysis. Please check the terminal.", 500


# ==========================================
# DISPLAY UPLOADED IMAGES
# ==========================================

@app.route("/uploads/<filename>")
def uploaded_file(filename):

    return send_from_directory(
        UPLOAD_FOLDER,
        filename
    )


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)