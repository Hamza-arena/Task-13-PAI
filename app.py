import os
import joblib
import numpy as np
from flask import Flask, render_template, request
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

model = joblib.load("model.pkl")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
client = Groq(
    api_key=GROQ_API_KEY,
)

ACTIVITY_LABELS = {
    1: "Sedentary (little or no exercise)",
    2: "Lightly Active (light exercise 1–3 days/week)",
    3: "Moderately Active (moderate exercise 3–5 days/week)",
    4: "Very Active (hard exercise 6–7 days/week)",
}

GENDER_LABELS = {0: "Female", 1: "Male"}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/get_plan", methods=["POST"])
def get_plan():
    try:
        age            = int(request.form["Age"])
        weight_kg      = float(request.form["Weight"])
        height_cm      = float(request.form["Height"])
        gender         = int(request.form["Gender"])
        activity_level = int(request.form["Activity_Level"])
        fitness_goal   = request.form["Fitness_Goal"].strip()

        features = np.array([[age, weight_kg, height_cm, gender, activity_level]])
        predicted_calories = int(round(model.predict(features)[0]))

        gender_label   = GENDER_LABELS.get(gender, "Unknown")
        activity_label = ACTIVITY_LABELS.get(activity_level, str(activity_level))

        height_m = height_cm / 100
        bmi = round(weight_kg / (height_m ** 2), 1)

        system_prompt = (
            "You are FitGenius AI, an elite certified personal trainer and nutritionist "
            "with 15+ years of experience. Your role is to create highly personalized, "
            "science-backed fitness and nutrition plans. Format your response with clear "
            "markdown headings (##), bold key terms, and bullet points. Be motivating, "
            "specific, and actionable. Do NOT use generic advice."
        )

        user_message = f"""
Create a detailed, personalized fitness and nutrition plan for the following client:

**Client Profile:**
- **Age:** {age} years
- **Gender:** {gender_label}
- **Weight:** {weight_kg} kg
- **Height:** {height_cm} cm
- **BMI:** {bmi}
- **Activity Level:** {activity_label}
- **Primary Fitness Goal:** {fitness_goal}

**ML-Predicted Daily Calorie Requirement:** {predicted_calories} kcal/day

Please provide a comprehensive plan that includes:
1. A brief assessment of the client's current stats (BMI category, calorie context)
2. A tailored weekly workout schedule (specific exercises, sets, reps, duration)
3. A daily nutrition plan broken down by meals (breakfast, lunch, dinner, snacks) hitting ~{predicted_calories} kcal
4. Macro breakdown (Protein / Carbs / Fats in grams)
5. Top 3 supplement recommendations (if appropriate)
6. Key lifestyle tips for achieving the goal
7. A motivational closing statement

Be specific, use numbers, and make it feel like a premium coaching session.
"""

        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            max_tokens=2000,
            temperature=0.75,
        )

        ai_response = completion.choices[0].message.content

        user_profile = {
            "age"          : age,
            "weight"       : weight_kg,
            "height"       : height_cm,
            "gender"       : gender_label,
            "activity"     : activity_label,
            "bmi"          : bmi,
            "fitness_goal" : fitness_goal,
        }

        return render_template(
            "result.html",
            predicted_calories = predicted_calories,
            ai_response        = ai_response,
            user_profile       = user_profile,
        )

    except Exception as e:
        return render_template(
            "result.html",
            predicted_calories = None,
            ai_response        = f"⚠️ **Error generating plan:** {str(e)}\n\nPlease check your API key and try again.",
            user_profile       = {},
        )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
